//! MIR reference interpreter debug backend (`hi_mir::interpret_with_hook`).
//!
//! Runs programs for non-host targets (Wasm, freestanding, foreign ISAs) or
//! when `ptrace` is restricted on the host. Parks inside the MIR interpreter's
//! per-call hook at source function calls so breakpoints, stepping (`stepIn`,
//! `next`, `stepOut`, `continue`), `stackTrace`, `scopes` (including HILANG
//! virtual scopes), `variables`, `evaluate`, and live `setVariable` work
//! identically to native debugging.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use hi_base::Mult;
use hi_compiler::{Options as CompilerOptions, Program, lower};
use hi_hash::Hash;
use hi_mir::MirError;
use hi_syntax::{Binder, BinderKind, Decl, GradeExpr, GradeKind};
use parking_lot::Mutex;

use crate::eval::{DVal, ScopeResolver, eval_string};
use crate::protocol::{
    Breakpoint, DataBreakpointAccessType, DataBreakpointInfo, ScopeGroup, Source, StackFrame,
    ThreadInfo, Variable,
};
use crate::scopes::{HiModule, same_path};
use crate::session::{
    DataBreakpointSpec, DebugSession, ExitState, OutputEvent, StepMode, StopState,
};

/// Interpreter step fuel limit for one debugged run.
const INTERP_FUEL: usize = 200_000_000;

/// Sentinel error returned from the MIR call hook when the debug session detaches.
const DETACH_MSG: &str = "debug session ended";

#[derive(Debug, Clone)]
struct ParamMeta {
    name: String,
    ty: String,
    explicit: bool,
    erased: bool,
}

#[derive(Debug, Clone)]
struct DeclMeta {
    name: String,
    span_lo: u32,
    span_hi: u32,
    params: Vec<ParamMeta>,
    cst: Option<Decl>,
}

impl DeclMeta {
    fn from_cst(d: Decl) -> Self {
        let params = d
            .binders
            .iter()
            .map(|b| ParamMeta {
                name: b.name.clone(),
                ty: binder_type(b),
                explicit: b.kind == BinderKind::Explicit,
                erased: b.mult == Mult::Erased,
            })
            .collect();
        Self {
            name: d.name.clone(),
            span_lo: d.span.lo,
            span_hi: d.span.hi,
            params,
            cst: Some(d),
        }
    }

    fn from_core(d: &hi_kernel::ast::Decl) -> Self {
        let params = d
            .params
            .iter()
            .map(|b| ParamMeta {
                name: b.name.clone(),
                ty: b.ty.as_deref().map_or_else(String::new, ToString::to_string),
                explicit: true,
                erased: b.mult == Mult::Erased,
            })
            .collect();
        Self {
            name: d.name.clone(),
            span_lo: d.span.lo,
            span_hi: d.span.hi,
            params,
            cst: None,
        }
    }

    fn runtime_param_arg_idx(&self, param_name: &str) -> Option<usize> {
        let mut arg_i = 0usize;
        for p in &self.params {
            if !p.explicit || p.erased {
                continue;
            }
            if p.name == param_name {
                return Some(arg_i);
            }
            arg_i += 1;
        }
        None
    }
}

#[derive(Debug, Clone)]
struct DataWatch {
    id: i64,
    fn_name: String,
    param_name: String,
    arg_idx: usize,
    access: DataBreakpointAccessType,
    last_val: Option<u64>,
}

#[derive(Debug, Clone)]
struct CallFrame {
    #[allow(dead_code)]
    fn_name: String,
    decl: Option<DeclMeta>,
    #[allow(dead_code)]
    depth: usize,
    args: Vec<u64>,
}

enum ResumeCmd {
    Step(StepMode),
    Detach,
}

struct SharedState {
    line_bps: BTreeMap<String, i64>,
    func_bps: BTreeMap<String, i64>,
    data_bps: Vec<DataWatch>,
    next_id: i64,
    stack: Vec<CallFrame>,
    mode: StepMode,
    mode_depth: usize,
    started: bool,
    detached: bool,
    finished: Option<ExitState>,
    /// Live argument words of the call the interpreter is currently parked at.
    live_args: Option<Vec<u64>>,
    resume_tx: Option<Sender<ResumeCmd>>,
    stop_rx: Option<Receiver<StopState>>,
}

/// MIR-interpreter-backed debug session.
pub struct InterpSession {
    path: PathBuf,
    src: Vec<u8>,
    decls: BTreeMap<String, DeclMeta>,
    hi: Option<HiModule>,
    mir_module: Arc<hi_mir::Module>,
    args: Vec<u64>,
    stop_on_entry: bool,
    state: Arc<Mutex<SharedState>>,
}

impl InterpSession {
    /// Parses, elaborates, lowers to MIR, and prepares an interpreter session.
    pub fn new(
        path: PathBuf,
        src: Vec<u8>,
        target: &str,
        module_path: &[String],
        cli_args: &[String],
        stop_on_entry: bool,
        opt: Option<u8>,
    ) -> Result<Self, String> {
        Self::new_with_hi(
            path,
            src,
            None,
            target,
            module_path,
            cli_args,
            stop_on_entry,
            opt,
        )
    }

    /// Parses, elaborates, lowers to MIR, and prepares an interpreter session,
    /// optionally preserving an externally extracted [`HiModule`] (e.g. from a
    /// `.wasm` `hilang.manifest` custom section).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_hi(
        path: PathBuf,
        src: Vec<u8>,
        manifest_hi: Option<HiModule>,
        target: &str,
        module_path: &[String],
        cli_args: &[String],
        stop_on_entry: bool,
        opt: Option<u8>,
    ) -> Result<Self, String> {
        let source_hash = Hash::bytes(&src);
        let parsed = hi_syntax::parse(&src, source_hash).map_err(|errs| {
            if let Some(first) = errs.0.first() {
                let (line, col) = hi_compiler::line_col(&src, first.span.lo as usize);
                format!("launch: {}:{line}:{col}: {}", path.display(), first.message)
            } else {
                format!("launch: {}: syntax error", path.display())
            }
        })?;

        let mut decls = BTreeMap::new();
        for d in parsed.decls {
            if d.body.is_some() && !d.name.is_empty() {
                decls.insert(d.name.clone(), DeclMeta::from_cst(d));
            }
        }

        let arg_words = parse_cli_int_args(cli_args)?;

        // Front-end + mid-end + MIR build matching `hi_compiler::interpret`.
        let mut copts = CompilerOptions {
            target: target.to_owned(),
            emit: "elf".to_owned(),
            module_paths: module_path.iter().map(PathBuf::from).collect(),
            source_path: Some(path.clone()),
            ..CompilerOptions::default()
        };
        if let Some(o) = opt {
            copts.opt = o;
        }

        let (prog, _rep) =
            Program::frontend(&src, &copts).map_err(|e| format!("launch: {e}"))?;
        let core_for_scopes = prog.core_data().clone();
        let hi = match manifest_hi {
            Some(mut m) => {
                if m.src.is_none() {
                    m.src = Some(src.clone());
                }
                if m.src_path.is_none() {
                    m.src_path = Some(path.clone());
                }
                Some(m)
            }
            None => Some(HiModule::from_core(
                core_for_scopes,
                target,
                src.clone(),
                Some(path.clone()),
            )),
        };

        let mir_module = build_mir_module(prog.core_data().clone(), target, copts.opt)?;

        Ok(Self::finish_init(
            path,
            src,
            decls,
            hi,
            mir_module,
            arg_words,
            stop_on_entry,
        ))
    }

    /// Prepares an interpreter session directly from an unpacked CORE
    /// [`hi_kernel::ast::ModuleData`] and [`HiModule`] (used when launching a
    /// `.wasm` artifact with embedded `hilang.manifest` without its `.hi` source on disk).
    pub fn from_core_module(
        path: PathBuf,
        core_data: hi_kernel::ast::ModuleData,
        hi: HiModule,
        target: &str,
        cli_args: &[String],
        stop_on_entry: bool,
        opt: Option<u8>,
    ) -> Result<Self, String> {
        let arg_words = parse_cli_int_args(cli_args)?;
        let mut decls = BTreeMap::new();
        for d in &core_data.decls {
            if d.body.is_some() && !d.name.is_empty() {
                decls.insert(d.name.clone(), DeclMeta::from_core(d));
            }
        }
        let mir_module = build_mir_module(core_data, target, opt.unwrap_or(0))?;
        let src = hi.src.clone().unwrap_or_default();
        Ok(Self::finish_init(
            path,
            src,
            decls,
            Some(hi),
            mir_module,
            arg_words,
            stop_on_entry,
        ))
    }

    fn finish_init(
        path: PathBuf,
        src: Vec<u8>,
        decls: BTreeMap<String, DeclMeta>,
        hi: Option<HiModule>,
        mir_module: hi_mir::Module,
        args: Vec<u64>,
        stop_on_entry: bool,
    ) -> Self {
        Self {
            path,
            src,
            decls,
            hi,
            mir_module: Arc::new(mir_module),
            args,
            stop_on_entry,
            state: Arc::new(Mutex::new(SharedState {
                line_bps: BTreeMap::new(),
                func_bps: BTreeMap::new(),
                data_bps: Vec::new(),
                next_id: 0,
                stack: Vec::new(),
                mode: StepMode::Start,
                mode_depth: 0,
                started: false,
                detached: false,
                finished: None,
                live_args: None,
                resume_tx: None,
                stop_rx: None,
            })),
        }
    }

    fn line_of(&self, off: u32) -> (usize, usize) {
        if self.src.is_empty() {
            return (1, 1);
        }
        let (l, c) = hi_compiler::line_col(&self.src, off as usize);
        (l as usize, c as usize)
    }

    fn source_frames(stack: &[CallFrame]) -> Vec<(usize, &CallFrame)> {
        let mut out = Vec::new();
        for i in (0..stack.len()).rev() {
            if stack[i].decl.is_some() {
                out.push((i + 1, &stack[i]));
            }
        }
        out
    }

    fn resolve_frame_id(stack: &[CallFrame], id: i64) -> Result<usize, String> {
        if id == 0 {
            let frames = Self::source_frames(stack);
            frames
                .first()
                .map(|&(fid, _)| fid)
                .ok_or_else(|| "the program is not stopped in a function".to_owned())
        } else {
            let idx = usize::try_from(id).map_err(|_| format!("unknown frame {id}"))?;
            if idx < 1 || idx > stack.len() || stack[idx - 1].decl.is_none() {
                return Err(format!("unknown frame {id}"));
            }
            Ok(idx)
        }
    }
}

fn parse_cli_int_args(cli_args: &[String]) -> Result<Vec<u64>, String> {
    let mut arg_words = Vec::with_capacity(cli_args.len());
    for a in cli_args {
        let v = a.parse::<i64>().map_err(|_| {
            format!("launch: argument {a:?}: the interpreter takes integer arguments")
        })?;
        arg_words.push(v as u64);
    }
    Ok(arg_words)
}

fn build_mir_module(
    core: hi_kernel::ast::ModuleData,
    target: &str,
    opt: u8,
) -> Result<hi_mir::Module, String> {
    let md = if opt == 0 {
        core
    } else {
        let (m, _mid_rep) = hi_core::midend(core).map_err(|e| format!("launch: mid-end: {e}"))?;
        m
    };
    let md = hi_core::erase_capabilities(md);
    let md = lower::lower_effects_for(&md).map_err(|e| format!("launch: effects: {e}"))?;
    lower::check_entry(&md).map_err(|e| format!("launch: entry: {e}"))?;

    let (resolved_target, cpu) =
        hi_compiler::resolve_target(target, "", false).map_err(|e| format!("launch: {e}"))?;
    let target_arch = hi_mir::parse_target(&resolved_target).map_err(|e| format!("launch: {e}"))?;
    let constants = BTreeMap::new();
    hi_mir::build(md, target_arch, cpu, &constants).map_err(|e| format!("launch: MIR build: {e}"))
}

fn decl_of<'a>(decls: &'a BTreeMap<String, DeclMeta>, fn_name: &str) -> Option<&'a DeclMeta> {
    let (name, _rest) = fn_name.split_once('$')?;
    decls.get(name)
}

fn runtime_param_indices(f: &CallFrame) -> Vec<Option<usize>> {
    let Some(decl) = f.decl.as_ref() else {
        return Vec::new();
    };
    let mut out = vec![None; decl.params.len()];
    let mut arg_i = 0usize;
    for (k, p) in decl.params.iter().enumerate() {
        if !p.explicit || p.erased || arg_i >= f.args.len() {
            continue;
        }
        out[k] = Some(arg_i);
        arg_i += 1;
    }
    out
}

fn binder_type(b: &Binder) -> String {
    b.ty.as_ref().map_or_else(String::new, |t| t.name.clone())
}

fn frame_locals(f: &CallFrame) -> Vec<Variable> {
    let Some(decl) = f.decl.as_ref() else {
        return Vec::new();
    };
    let indices = runtime_param_indices(f);
    let mut vars = Vec::new();
    for (k, slot) in indices.iter().enumerate() {
        let p = &decl.params[k];
        if let Some(arg_i) = *slot {
            let raw = f.args[arg_i];
            let val_str = DVal::from_word(raw, &p.ty, None)
                .map_or_else(|_| format!("{raw:#x}"), |v| v.to_string());
            vars.push(Variable::new(p.name.clone(), val_str, p.ty.clone()));
        } else if p.erased {
            vars.push(Variable::new(
                p.name.clone(),
                "erased (multiplicity 0)",
                p.ty.clone(),
            ));
        }
    }
    vars
}

fn lookup_in_frame(f: &CallFrame, name: &str) -> Result<Option<DVal>, String> {
    let Some(decl) = f.decl.as_ref() else {
        return Ok(None);
    };
    let indices = runtime_param_indices(f);
    for (k, p) in decl.params.iter().enumerate() {
        if p.name != name {
            continue;
        }
        let Some(arg_i) = indices[k] else {
            return Err("erased: it has no run-time value".to_owned());
        };
        return DVal::from_word(f.args[arg_i], &p.ty, None).map(Some);
    }
    Ok(None)
}

fn parse_interp_data_id(data_id: &str) -> Option<(&str, &str)> {
    if let Some(rest) = data_id.strip_prefix("var:") {
        rest.split_once(':')
    } else {
        data_id.split_once('.')
    }
}

fn stop_reason_for(
    st: &mut SharedState,
    decl: &DeclMeta,
    depth: usize,
    call_args: &[u64],
    stop_on_entry: bool,
) -> Option<StopState> {
    // Evaluate software data watchpoints first (updating observed values).
    let mut watch_hits = Vec::new();
    let mut watch_desc = String::new();
    for wp in &mut st.data_bps {
        if wp.fn_name != decl.name {
            continue;
        }
        let cur = call_args.get(wp.arg_idx).copied();
        let triggered = match wp.access {
            DataBreakpointAccessType::Read | DataBreakpointAccessType::ReadWrite => cur.is_some(),
            DataBreakpointAccessType::Write => cur.is_some() && wp.last_val != cur,
        };
        wp.last_val = cur;
        if triggered {
            watch_hits.push(wp.id);
            if watch_desc.is_empty() {
                watch_desc = format!("data breakpoint on {}.{}", wp.fn_name, wp.param_name);
            }
        }
    }

    if st.mode == StepMode::Start && stop_on_entry {
        return Some(StopState::stopped("entry", 1));
    }
    if !watch_hits.is_empty() {
        let mut s = StopState::stopped("data breakpoint", 1);
        s.description = watch_desc;
        s.hits = watch_hits;
        return Some(s);
    }
    match st.mode {
        StepMode::StepIn => return Some(StopState::stopped("step", 1)),
        StepMode::Next if depth <= st.mode_depth => return Some(StopState::stopped("step", 1)),
        StepMode::StepOut if depth < st.mode_depth => return Some(StopState::stopped("step", 1)),
        _ => {}
    }
    if let Some(&id) = st.func_bps.get(&decl.name) {
        let mut s = StopState::stopped("function breakpoint", 1);
        s.hits.push(id);
        return Some(s);
    }
    if let Some(&id) = st.line_bps.get(&decl.name) {
        let mut s = StopState::stopped("breakpoint", 1);
        s.hits.push(id);
        return Some(s);
    }
    None
}

fn format_grade_expr(g: &GradeExpr) -> String {
    match g.kind {
        GradeKind::Int => g.value.to_string(),
        GradeKind::Var | GradeKind::Inf => g.name.clone(),
        _ => {
            let args: Vec<String> = g.args.iter().map(format_grade_expr).collect();
            format!("{}({})", g.name, args.join(","))
        }
    }
}

impl DebugSession for InterpSession {
    fn set_breakpoints(&self, path: &str, lines: &[usize]) -> Vec<Breakpoint> {
        let same = same_path(std::path::Path::new(path), &self.path);
        let mut st = self.state.lock();
        st.line_bps.clear();
        let mut out = Vec::with_capacity(lines.len());

        for &line in lines {
            st.next_id += 1;
            let id = st.next_id;
            let mut bp = Breakpoint {
                id,
                verified: false,
                line: line as i64,
                message: None,
                source: Some(Source::path_only(path)),
            };
            if !same {
                bp.message = Some("not the launched program".to_owned());
                out.push(bp);
                continue;
            }
            let mut best: Option<&DeclMeta> = None;
            for d in self.decls.values() {
                let (first, _) = self.line_of(d.span_lo);
                let (last, _) = self.line_of(d.span_hi);
                if line >= first
                    && line <= last
                    && best.is_none_or(|b| d.span_lo > b.span_lo)
                {
                    best = Some(d);
                }
            }
            match best {
                None => bp.message = Some("no function at this line".to_owned()),
                Some(d) => {
                    st.line_bps.insert(d.name.clone(), id);
                    bp.verified = true;
                    bp.line = self.line_of(d.span_lo).0 as i64;
                    bp.message = Some(format!(
                        "bound to the entry of {} (the interpreter stops at function calls)",
                        d.name
                    ));
                }
            }
            out.push(bp);
        }
        out
    }

    fn set_function_breakpoints(&self, names: &[String]) -> Vec<Breakpoint> {
        let mut st = self.state.lock();
        st.func_bps.clear();
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            st.next_id += 1;
            let id = st.next_id;
            let mut bp = Breakpoint {
                id,
                verified: false,
                line: 0,
                message: None,
                source: None,
            };
            if let Some(d) = self.decls.get(name) {
                st.func_bps.insert(name.clone(), id);
                bp.verified = true;
                bp.line = self.line_of(d.span_lo).0 as i64;
                bp.source = Some(Source::path_only(self.path.to_string_lossy()));
            } else {
                bp.message = Some(format!("no function {name}"));
            }
            out.push(bp);
        }
        out
    }

    fn data_breakpoint_info(&self, frame: i64, name: &str) -> Result<DataBreakpointInfo, String> {
        if let Some((fn_name, param_name)) = parse_interp_data_id(name) {
            if let Some(decl) = self.decls.get(fn_name)
                && decl.runtime_param_arg_idx(param_name).is_some()
            {
                return Ok(DataBreakpointInfo {
                    data_id: Some(format!("var:{fn_name}:{param_name}")),
                    description: format!("{fn_name}.{param_name}"),
                    access_types: Some(vec![
                        DataBreakpointAccessType::Write,
                        DataBreakpointAccessType::ReadWrite,
                        DataBreakpointAccessType::Read,
                    ]),
                    can_persist: Some(true),
                });
            }
            return Ok(DataBreakpointInfo {
                data_id: None,
                description: format!("{name} is not a runtime parameter"),
                access_types: None,
                can_persist: Some(false),
            });
        }

        let st = self.state.lock();
        let fid = Self::resolve_frame_id(&st.stack, frame)?;
        let decl = st.stack[fid - 1]
            .decl
            .as_ref()
            .ok_or_else(|| format!("unknown frame {frame}"))?;
        if decl.runtime_param_arg_idx(name).is_some() {
            Ok(DataBreakpointInfo {
                data_id: Some(format!("var:{}:{name}", decl.name)),
                description: format!("{}.{name}", decl.name),
                access_types: Some(vec![
                    DataBreakpointAccessType::Write,
                    DataBreakpointAccessType::ReadWrite,
                    DataBreakpointAccessType::Read,
                ]),
                can_persist: Some(true),
            })
        } else if decl.params.iter().any(|p| p.name == name && p.erased) {
            Ok(DataBreakpointInfo {
                data_id: None,
                description: format!("{name} is erased (multiplicity 0)"),
                access_types: None,
                can_persist: Some(false),
            })
        } else {
            Ok(DataBreakpointInfo {
                data_id: None,
                description: format!("{name} is not a runtime parameter of {}", decl.name),
                access_types: None,
                can_persist: Some(false),
            })
        }
    }

    fn set_data_breakpoints(&self, specs: &[DataBreakpointSpec]) -> Vec<Breakpoint> {
        let mut st = self.state.lock();
        st.data_bps.clear();
        let mut out = Vec::with_capacity(specs.len());
        for spec in specs {
            st.next_id += 1;
            let id = st.next_id;
            let mut bp = Breakpoint {
                id,
                verified: false,
                line: 0,
                message: None,
                source: None,
            };
            let Some((fn_name, param_name)) = parse_interp_data_id(&spec.data_id) else {
                bp.message = Some(format!("invalid data breakpoint id {:?}", spec.data_id));
                out.push(bp);
                continue;
            };
            let Some(decl) = self.decls.get(fn_name) else {
                bp.message = Some(format!("no function {fn_name}"));
                out.push(bp);
                continue;
            };
            let Some(arg_idx) = decl.runtime_param_arg_idx(param_name) else {
                bp.message = Some(format!(
                    "{param_name} is not a runtime parameter of {fn_name}"
                ));
                out.push(bp);
                continue;
            };
            let last_val = st
                .stack
                .iter()
                .rev()
                .find(|f| f.decl.as_ref().is_some_and(|d| d.name == fn_name))
                .and_then(|f| f.args.get(arg_idx).copied());
            st.data_bps.push(DataWatch {
                id,
                fn_name: fn_name.to_owned(),
                param_name: param_name.to_owned(),
                arg_idx,
                access: spec.access_type,
                last_val,
            });
            bp.verified = true;
            bp.line = self.line_of(decl.span_lo).0 as i64;
            bp.source = Some(Source::path_only(self.path.to_string_lossy()));
            out.push(bp);
        }
        out
    }

    fn resume(&self, mode: StepMode, _thread: i64) -> StopState {
        {
            let mut st = self.state.lock();
            if let Some(done) = st.finished.clone() {
                return StopState::exited(done);
            }
            if st.detached {
                return StopState::exited(ExitState {
                    output: Vec::new(),
                    code: -1,
                });
            }
            if !st.started {
                st.started = true;
                st.mode = mode;
                st.mode_depth = 0;
                let (resume_tx, resume_rx) = mpsc::channel::<ResumeCmd>();
                let (stop_tx, stop_rx) = mpsc::channel::<StopState>();
                st.resume_tx = Some(resume_tx);
                st.stop_rx = Some(stop_rx);

                let state = Arc::clone(&self.state);
                let mir = Arc::clone(&self.mir_module);
                let args = self.args.clone();
                let decls = self.decls.clone();
                let stop_on_entry = self.stop_on_entry;

                thread::spawn(move || {
                    let hook_state = Arc::clone(&state);
                    let hook_stop_tx = stop_tx.clone();
                    let res = hi_mir::interpret_with_hook(
                        &mir,
                        &args,
                        INTERP_FUEL,
                        move |fn_name, depth, call_args| {
                            let decl = decl_of(&decls, fn_name).cloned();
                            let stop_opt = {
                                let mut s = hook_state.lock();
                                if s.detached {
                                    return Err(MirError::msg(DETACH_MSG));
                                }
                                let keep = depth.min(s.stack.len());
                                s.stack.truncate(keep);
                                s.stack.push(CallFrame {
                                    fn_name: fn_name.to_owned(),
                                    decl: decl.clone(),
                                    depth,
                                    args: call_args.to_vec(),
                                });
                                decl.as_ref()
                                    .and_then(|d| stop_reason_for(&mut s, d, depth, call_args, stop_on_entry))
                            };

                            let Some(stop_state) = stop_opt else {
                                return Ok(());
                            };

                            {
                                let mut s = hook_state.lock();
                                s.live_args = Some(call_args.to_vec());
                            }
                            if hook_stop_tx.send(stop_state).is_err() {
                                return Err(MirError::msg(DETACH_MSG));
                            }
                            match resume_rx.recv() {
                                Ok(ResumeCmd::Step(next_mode)) => {
                                    let mut s = hook_state.lock();
                                    if let Some(updated) = s.live_args.take() {
                                        for (dst, src) in call_args.iter_mut().zip(updated) {
                                            *dst = src;
                                        }
                                    }
                                    s.mode = next_mode;
                                    s.mode_depth = depth;
                                    Ok(())
                                }
                                Ok(ResumeCmd::Detach) | Err(_) => Err(MirError::msg(DETACH_MSG)),
                            }
                        },
                    );

                    let exit = match res {
                        Ok(interp) => {
                            let mut output = Vec::new();
                            if interp.trapped {
                                output.push(OutputEvent {
                                    category: "stderr".to_owned(),
                                    text: "the program trapped\n".to_owned(),
                                });
                            }
                            if !interp.stdout.is_empty() {
                                output.push(OutputEvent {
                                    category: "stdout".to_owned(),
                                    text: String::from_utf8_lossy(&interp.stdout).into_owned(),
                                });
                            }
                            ExitState {
                                output,
                                code: if interp.trapped {
                                    -1
                                } else {
                                    (interp.exit & 0xff) as i64
                                },
                            }
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            let output = if msg.contains(DETACH_MSG) {
                                Vec::new()
                            } else {
                                vec![OutputEvent {
                                    category: "stderr".to_owned(),
                                    text: format!("{msg}\n"),
                                }]
                            };
                            ExitState { output, code: -1 }
                        }
                    };
                    let _ = stop_tx.send(StopState::exited(exit));
                });
            } else {
                let tx = st.resume_tx.clone();
                if let Some(tx) = tx
                    && tx.send(ResumeCmd::Step(mode)).is_err()
                {
                    return StopState::exited(ExitState {
                        output: Vec::new(),
                        code: -1,
                    });
                }
            }
        }

        // Take receiver out briefly to wait without holding the mutex.
        let rx = {
            let mut st = self.state.lock();
            st.stop_rx.take()
        };
        let Some(rx) = rx else {
            return StopState::exited(ExitState {
                output: Vec::new(),
                code: -1,
            });
        };

        let result = rx.recv().unwrap_or_else(|_| {
            StopState::exited(ExitState {
                output: Vec::new(),
                code: -1,
            })
        });

        let mut st = self.state.lock();
        if let Some(done) = result.done.clone() {
            st.finished = Some(done);
            st.stack.clear();
            st.live_args = None;
        } else {
            st.stop_rx = Some(rx);
        }
        result
    }

    fn pause(&self) -> Result<(), String> {
        Err("the reference interpreter stops only at source function calls; it cannot pause"
            .to_owned())
    }

    fn threads(&self) -> Vec<ThreadInfo> {
        vec![ThreadInfo {
            id: 1,
            name: "main".to_owned(),
        }]
    }

    fn stack_trace(&self, _thread: i64) -> Result<Vec<StackFrame>, String> {
        let st = self.state.lock();
        let frames = Self::source_frames(&st.stack);
        let mut out = Vec::with_capacity(frames.len());
        for (fid, f) in frames {
            if let Some(decl) = f.decl.as_ref() {
                let (line, col) = self.line_of(decl.span_lo);
                out.push(StackFrame {
                    id: fid as i64,
                    name: decl.name.clone(),
                    source: Some(Source::from_path(self.path.to_string_lossy())),
                    line: line as i64,
                    column: col as i64,
                    presentation_hint: None,
                });
            }
        }
        Ok(out)
    }

    fn scopes(&self, frame: i64) -> Result<Vec<ScopeGroup>, String> {
        let st = self.state.lock();
        let fid = Self::resolve_frame_id(&st.stack, frame)?;
        let f = &st.stack[fid - 1];
        let decl = f
            .decl
            .as_ref()
            .ok_or_else(|| format!("unknown frame {frame}"))?;

        let mut groups = vec![ScopeGroup {
            name: "Locals".to_owned(),
            hint: "locals".to_owned(),
            vars: frame_locals(f),
        }];

        // Prefer rich CORE/manifest virtual scopes when available, falling back to CST metadata.
        if let Some(hi) = &self.hi
            && hi.decl(&decl.name).is_some()
        {
            let (line, col) = self.line_of(decl.span_lo);
            groups.extend(hi.virtual_scopes(&decl.name, line, col));
            return Ok(groups);
        }

        let mut proof = Vec::new();
        let mut effects = Vec::new();
        let mut grade = Vec::new();
        if let Some(cst) = decl.cst.as_ref() {
            proof.extend(cst.contracts.iter().enumerate().map(|(i, c)| {
                let text = c
                    .pred
                    .as_ref()
                    .map_or_else(|| c.text.clone(), ToString::to_string);
                Variable::new(format!("{}#{i}", c.kind), text, "Contract")
            }));
            if let Some(row) = &cst.effect {
                for item in &row.items {
                    effects.push(Variable::new(item.name.clone(), "declared", "Effect"));
                }
                if !row.tail.is_empty() {
                    effects.push(Variable::new(row.tail.clone(), "row tail", "EffectRow"));
                }
            }
            if let Some(g) = &cst.grade {
                grade.push(Variable::new("grade", format_grade_expr(g), "Grade"));
            }
        }

        groups.push(ScopeGroup {
            name: "Proof".to_owned(),
            hint: "virtual".to_owned(),
            vars: proof,
        });
        groups.push(ScopeGroup {
            name: "EffectRow".to_owned(),
            hint: "virtual".to_owned(),
            vars: effects,
        });
        groups.push(ScopeGroup {
            name: "Grade".to_owned(),
            hint: "virtual".to_owned(),
            vars: grade,
        });
        groups.push(ScopeGroup {
            name: "Region".to_owned(),
            hint: "virtual".to_owned(),
            vars: Vec::new(),
        });

        Ok(groups)
    }

    fn eval_in(
        &self,
        frame: i64,
        f: &mut dyn FnMut(ScopeResolver<'_>) -> Result<(), String>,
    ) -> Result<(), String> {
        let st = self.state.lock();
        let fid = Self::resolve_frame_id(&st.stack, frame)?;
        let fr = &st.stack[fid - 1];
        let resolver = |name: &str| lookup_in_frame(fr, name);
        f(&resolver)
    }

    fn set_variable(&self, frame: i64, name: &str, value: &str) -> Result<Variable, String> {
        let mut st = self.state.lock();
        let fid = Self::resolve_frame_id(&st.stack, frame)?;
        if fid != st.stack.len() || st.live_args.is_none() {
            let fname = st.stack[fid - 1]
                .decl
                .as_ref()
                .map_or("frame", |d| d.name.as_str());
            return Err(format!(
                "{fname} has started: only the parameters of the call the program is stopped at can be set"
            ));
        }

        let fr_clone = st.stack[fid - 1].clone();
        let decl = fr_clone
            .decl
            .as_ref()
            .ok_or_else(|| format!("unknown frame {frame}"))?;
        let indices = runtime_param_indices(&fr_clone);

        for (k, p) in decl.params.iter().enumerate() {
            if p.name != name {
                continue;
            }
            let Some(arg_i) = indices[k] else {
                continue;
            };
            let resolver = |n: &str| lookup_in_frame(&fr_clone, n);
            let evaluated = eval_string(value, &resolver)?;
            let word = evaluated.to_word(&p.ty)?;

            if let Some(live) = st.live_args.as_mut()
                && arg_i < live.len()
            {
                live[arg_i] = word;
            }
            if arg_i < st.stack[fid - 1].args.len() {
                st.stack[fid - 1].args[arg_i] = word;
            }
            for wp in &mut st.data_bps {
                if wp.fn_name == decl.name && wp.param_name == name {
                    wp.last_val = Some(word);
                }
            }
            let shown = DVal::from_word(word, &p.ty, None)
                .map_or_else(|_| format!("{word:#x}"), |v| v.to_string());
            return Ok(Variable::new(name, shown, p.ty.clone()));
        }

        Err(format!(
            "{name} is not a runtime parameter of {}",
            decl.name
        ))
    }

    fn stop(&self) {
        let mut st = self.state.lock();
        st.detached = true;
        if let Some(tx) = st.resume_tx.take() {
            let _ = tx.send(ResumeCmd::Detach);
        }
    }
}
