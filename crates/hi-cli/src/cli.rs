//! Shared deterministic CLI flag parser, execution context, `--help`,
//! `--version`, `--json`, `--quiet`, `--verbose`, and tool registry for all 54
//! HILANG tools.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::path::PathBuf;

use hi_base::{Diagnostic, Severity};
use hi_compiler::VERSION;
use serde_json::{Value, json};

use crate::diag::{
    EXIT_ERROR, EXIT_INTERNAL, EXIT_OK, emit_diagnostics, error_diag, info_diag, warn_diag,
};

/// Distinguishes boolean, single-value, and repeatable list flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagKind {
    Bool,
    Value,
    List,
}

/// Specification of one CLI flag (name without leading dashes).
#[derive(Debug, Clone)]
pub struct OptionSpec {
    pub name: &'static str,
    pub short: Option<char>,
    pub kind: FlagKind,
    pub default: &'static str,
    pub help: String,
}

impl OptionSpec {
    #[must_use]
    pub fn flag(name: &'static str, help: impl Into<String>) -> Self {
        Self {
            name,
            short: None,
            kind: FlagKind::Bool,
            default: "",
            help: help.into(),
        }
    }

    #[must_use]
    pub fn flag_default(name: &'static str, default: &'static str, help: impl Into<String>) -> Self {
        Self {
            name,
            short: None,
            kind: FlagKind::Bool,
            default,
            help: help.into(),
        }
    }

    #[must_use]
    pub fn flag_short(name: &'static str, short: char, help: impl Into<String>) -> Self {
        Self {
            name,
            short: Some(short),
            kind: FlagKind::Bool,
            default: "",
            help: help.into(),
        }
    }

    #[must_use]
    pub fn value(name: &'static str, default: &'static str, help: impl Into<String>) -> Self {
        Self {
            name,
            short: None,
            kind: FlagKind::Value,
            default,
            help: help.into(),
        }
    }

    #[must_use]
    pub fn value_short(
        name: &'static str,
        short: char,
        default: &'static str,
        help: impl Into<String>,
    ) -> Self {
        Self {
            name,
            short: Some(short),
            kind: FlagKind::Value,
            default,
            help: help.into(),
        }
    }

    #[must_use]
    pub fn list(name: &'static str, help: impl Into<String>) -> Self {
        Self {
            name,
            short: None,
            kind: FlagKind::List,
            default: "",
            help: help.into(),
        }
    }
}

/// Parsed command-line options and positional arguments.
#[derive(Debug, Clone)]
pub struct Flags {
    vals: BTreeMap<String, String>,
    lists: BTreeMap<String, Vec<String>>,
    bools: BTreeMap<String, bool>,
    used: BTreeSet<String>,
    args: Vec<String>,
}

impl Flags {
    /// Parses `args` according to `spec`. Supports `--name=value`, `--name value`,
    /// `-s value`, `-s=value`, `--bool`, `--bool=true|false`, repeatable lists,
    /// and `--` end-of-flags separator. Rejects unknown flags with an error.
    pub fn parse(spec: &[OptionSpec], args: &[String]) -> Result<Self, String> {
        let mut by_name: BTreeMap<&str, &OptionSpec> = BTreeMap::new();
        let mut by_short: BTreeMap<char, &OptionSpec> = BTreeMap::new();
        let mut vals = BTreeMap::new();
        let mut lists: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut bools = BTreeMap::new();

        for opt in spec {
            by_name.insert(opt.name, opt);
            if let Some(ch) = opt.short {
                by_short.insert(ch, opt);
            }
            match opt.kind {
                FlagKind::Bool => {
                    bools.insert(opt.name.to_owned(), opt.default == "true");
                }
                FlagKind::List => {
                    let mut v = Vec::new();
                    if !opt.default.is_empty() {
                        v.push(opt.default.to_owned());
                    }
                    lists.insert(opt.name.to_owned(), v);
                }
                FlagKind::Value => {
                    vals.insert(opt.name.to_owned(), opt.default.to_owned());
                }
            }
        }

        let mut used = BTreeSet::new();
        let mut pos = Vec::new();
        let mut i = 0usize;
        while i < args.len() {
            let arg = &args[i];
            if arg == "--" {
                pos.extend(args[i + 1..].iter().cloned());
                break;
            }
            let (opt, inline): (&OptionSpec, Option<&str>) = if let Some(rest) = arg.strip_prefix("--") {
                let (name, inline) = match rest.split_once('=') {
                    Some((k, v)) => (k, Some(v)),
                    None => (rest, None),
                };
                let Some(&o) = by_name.get(name) else {
                    return Err(format!("unknown flag: --{name}"));
                };
                (o, inline)
            } else if let Some(rest) = arg.strip_prefix('-')
                && !rest.is_empty()
            {
                let (name, inline) = match rest.split_once('=') {
                    Some((k, v)) => (k, Some(v)),
                    None => (rest, None),
                };
                let mut chars = name.chars();
                let opt = match (chars.next(), chars.next()) {
                    (Some(ch), None) => by_short.get(&ch).copied(),
                    _ => None,
                };
                let Some(o) = opt else {
                    return Err(format!("unknown flag: -{name}"));
                };
                (o, inline)
            } else {
                pos.push(arg.clone());
                i += 1;
                continue;
            };

            used.insert(opt.name.to_owned());
            match opt.kind {
                FlagKind::Bool => {
                    let val = match inline {
                        Some(raw) => parse_bool(raw)
                            .ok_or_else(|| format!("invalid boolean for --{}: {raw}", opt.name))?,
                        None => true,
                    };
                    bools.insert(opt.name.to_owned(), val);
                }
                FlagKind::List => {
                    let val = match inline {
                        Some(v) => v.to_owned(),
                        None => {
                            if i + 1 >= args.len()
                                || (args[i + 1].starts_with('-') && args[i + 1].len() > 1)
                            {
                                return Err(format!("missing value for --{}", opt.name));
                            }
                            i += 1;
                            args[i].clone()
                        }
                    };
                    lists.entry(opt.name.to_owned()).or_default().push(val);
                }
                FlagKind::Value => {
                    let val = match inline {
                        Some(v) => v.to_owned(),
                        None => {
                            if i + 1 >= args.len()
                                || (args[i + 1].starts_with('-') && args[i + 1].len() > 1)
                            {
                                return Err(format!("missing value for --{}", opt.name));
                            }
                            i += 1;
                            args[i].clone()
                        }
                    };
                    vals.insert(opt.name.to_owned(), val);
                }
            }
            i += 1;
        }

        Ok(Self {
            vals,
            lists,
            bools,
            used,
            args: pos,
        })
    }

    #[must_use]
    pub fn string(&self, name: &str) -> &str {
        self.vals.get(name).map_or("", String::as_str)
    }

    #[must_use]
    pub fn bool(&self, name: &str) -> bool {
        self.bools.get(name).copied().unwrap_or(false)
    }

    #[must_use]
    pub fn int(&self, name: &str) -> i64 {
        self.string(name).parse::<i64>().unwrap_or(0)
    }

    pub fn parse_i64(&self, name: &str) -> Result<i64, String> {
        let s = self.string(name);
        s.parse::<i64>()
            .map_err(|_| format!("invalid integer for --{name}: {s}"))
    }

    #[must_use]
    pub fn strings(&self, name: &str) -> Vec<String> {
        self.lists.get(name).cloned().unwrap_or_default()
    }

    #[must_use]
    pub fn used(&self, name: &str) -> bool {
        self.used.contains(name)
    }

    #[must_use]
    pub fn args(&self) -> &[String] {
        &self.args
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.to_ascii_lowercase().as_str() {
        "1" | "t" | "true" | "yes" | "on" => Some(true),
        "0" | "f" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Common flags supported by every one of the 54 HILANG tools.
#[must_use]
pub fn common_options() -> Vec<OptionSpec> {
    vec![
        OptionSpec::flag_short("help", 'h', "print usage"),
        OptionSpec::flag("version", "print toolchain version"),
        OptionSpec::flag("json", "emit a structured JSON report on stdout"),
        OptionSpec::flag(
            "quiet",
            "suppress human-readable output and info and warning diagnostics (errors are still printed)",
        ),
        OptionSpec::flag("verbose", "include detailed facts in diagnostics"),
    ]
}

/// Execution context passed to every tool handler.
pub struct Context<'a> {
    pub tool: &'static str,
    pub flags: Flags,
    pub stdin: &'a mut dyn Read,
    pub stdout: &'a mut dyn Write,
    pub stderr: &'a mut dyn Write,
    pub dir: PathBuf,
    pub diagnostics: Vec<Diagnostic>,
}

impl<'a> Context<'a> {
    pub fn diag(&mut self, d: Diagnostic) {
        self.diagnostics.push(d);
    }

    pub fn error(&mut self, code: impl Into<String>, message: impl Into<String>) {
        self.diagnostics.push(error_diag(code, message));
    }

    pub fn warn(&mut self, code: impl Into<String>, message: impl Into<String>) {
        self.diagnostics.push(warn_diag(code, message));
    }

    pub fn info(&mut self, code: impl Into<String>, message: impl Into<String>) {
        self.diagnostics.push(info_diag(code, message));
    }
}

/// Structured outcome returned by a tool handler.
#[derive(Debug, Default)]
pub struct ToolResult {
    pub code: i32,
    pub text: String,
    pub data: Option<Value>,
    pub diagnostics: Vec<Diagnostic>,
}

impl ToolResult {
    #[must_use]
    pub fn ok() -> Self {
        Self {
            code: EXIT_OK,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_code(code: i32) -> Self {
        Self {
            code,
            ..Self::default()
        }
    }
}

/// Tool handler function signature.
pub type ToolFn = fn(&mut Context<'_>) -> ToolResult;

/// Specification of one registered HILANG CLI tool.
pub struct CommandSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub options: fn() -> Vec<OptionSpec>,
    pub run: ToolFn,
}

/// Formats `--help` usage text for `cmd`.
#[must_use]
pub fn format_usage(cmd: &CommandSpec) -> String {
    let operands = match cmd.name {
        "hic" => "<source.hi> [...]",
        "himanifest" => "verify|show <artifact>",
        "hitest" | "hifmt" | "hilint" | "hidoc" | "hils" | "hidap" | "hirepl" | "hibuild" => {
            "[<path>]"
        }
        _ => "[<path> ...]",
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Usage: {} [options] {}\n\n{}\n\nOptions:",
        cmd.name, operands, cmd.summary
    );
    let mut all = common_options();
    all.extend((cmd.options)());
    for opt in all {
        let mut label = format!("--{}", opt.name);
        if let Some(ch) = opt.short {
            let _ = write!(label, ", -{ch}");
        }
        match opt.kind {
            FlagKind::Bool => {}
            FlagKind::Value | FlagKind::List => label.push_str("=<value>"),
        }
        let _ = write!(out, "  {label:<32} {}", opt.help);
        if !opt.default.is_empty() {
            let _ = write!(out, " (default: {})", opt.default);
        }
        out.push('\n');
    }
    out
}

/// Formats a bulleted human-readable text report.
#[must_use]
pub fn text_report(title: &str, lines: &[String]) -> String {
    let mut out = String::with_capacity(title.len() + lines.len() * 48 + 4);
    out.push_str(title);
    out.push('\n');
    for line in lines {
        out.push_str("  ");
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Executes a registered tool using real process stdio (`stdin`/`stdout`/`stderr`).
pub fn run_tool_stdio(cmd: &CommandSpec, args: &[String]) -> i32 {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    run_tool_with_io(cmd, args, &mut stdin, &mut stdout, &mut stderr, dir)
}

/// Executes a registered tool with caller-supplied I/O streams (ideal for unit tests).
pub fn run_tool_with_io(
    cmd: &CommandSpec,
    args: &[String],
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    dir: PathBuf,
) -> i32 {
    let mut spec = common_options();
    spec.extend((cmd.options)());

    let flags = match Flags::parse(&spec, args) {
        Ok(f) => f,
        Err(err) => {
            let d = error_diag("E.CLI.FLAGS", err);
            emit_diagnostics(stderr, &[d]);
            return EXIT_ERROR;
        }
    };

    if flags.bool("help") {
        let _ = write!(stdout, "{}", format_usage(cmd));
        return EXIT_OK;
    }
    if flags.bool("version") {
        let _ = writeln!(stdout, "{VERSION}");
        return EXIT_OK;
    }

    let quiet = flags.bool("quiet");
    let json_mode = flags.bool("json");

    let mut ctx = Context {
        tool: cmd.name,
        flags,
        stdin,
        stdout,
        stderr,
        dir,
        diagnostics: Vec::new(),
    };

    let res = (cmd.run)(&mut ctx);
    let mut code = res.code;
    ctx.diagnostics.extend(res.diagnostics);

    if !res.text.is_empty() && !quiet && !json_mode {
        let _ = write!(ctx.stdout, "{}", res.text);
    }

    if json_mode {
        let mut canonical_diags = ctx.diagnostics.clone();
        for d in &mut canonical_diags {
            d.canonicalize();
        }
        let mut report = json!({
            "tool": ctx.tool,
            "status": code == EXIT_OK,
            "exitCode": code,
            "diagnostics": canonical_diags,
        });
        if let Some(data) = res.data
            && let Some(obj) = report.as_object_mut()
        {
            obj.insert("data".to_owned(), data);
        }
        match serde_json::to_string(&report) {
            Ok(encoded) => {
                if let Err(e) = writeln!(ctx.stdout, "{encoded}") {
                    ctx.diagnostics
                        .push(error_diag("E.INTERNAL", format!("write json output: {e}")));
                    if code == EXIT_OK {
                        code = EXIT_INTERNAL;
                    }
                }
            }
            Err(e) => {
                ctx.diagnostics
                    .push(error_diag("E.INTERNAL", format!("encode json output: {e}")));
                if code == EXIT_OK {
                    code = EXIT_INTERNAL;
                }
            }
        }
    }

    let shown: Vec<Diagnostic> = if quiet {
        ctx.diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .cloned()
            .collect()
    } else {
        ctx.diagnostics
    };
    emit_diagnostics(ctx.stderr, &shown);
    code
}
