//! Stateful Debug Adapter Protocol (DAP) server (`Adapter`), transports
//! (`serve_stdio`, `serve_tcp`, `serve_io`), and in-memory `DapSession` driver.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpListener, ToSocketAddrs};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use hashbrown::HashMap;
use hi_syntax::Expr;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::eval::{DVal, HitCondition, LogTemplate, eval_bool, eval_string, parse_expr};
use crate::protocol::{
    AttachArgs, Breakpoint, Capabilities, DapError, DataBreakpoint, DataBreakpointAccessType,
    DataBreakpointInfo, Event, LaunchArgs, ProtocolMessage, Response, Scope, Source, Variable,
    WireMessage, read_message, write_frame,
};
use crate::session::{
    DataBreakpointSpec, DebugSession, OutputSink, StepMode, StopState, attach, launch,
};

/// Transport configuration for a standalone DAP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub stdio: bool,
    pub port: u16,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            stdio: true,
            port: 0,
        }
    }
}

/// Rule attached to a conditional, hit-conditional, or logpoint breakpoint.
struct BpRule {
    cond: Option<Expr>,
    hit: Option<HitCondition>,
    log: Option<LogTemplate>,
    hits: usize,
}

impl BpRule {
    fn parse(cond: &str, hit: &str, log_message: &str) -> Result<Option<Self>, String> {
        if cond.trim().is_empty() && hit.trim().is_empty() && log_message.is_empty() {
            return Ok(None);
        }
        let cond_expr = if cond.trim().is_empty() {
            None
        } else {
            Some(parse_expr(cond).map_err(|e| format!("condition {e}"))?)
        };
        let hit_cond = HitCondition::parse(hit)?;
        let log_tmpl = if log_message.is_empty() {
            None
        } else {
            Some(LogTemplate::parse(log_message)?)
        };
        Ok(Some(Self {
            cond: cond_expr,
            hit: hit_cond,
            log: log_tmpl,
            hits: 0,
        }))
    }
}

enum OutTarget {
    Writer(Box<dyn Write + Send>),
    Channel(Sender<WireMessage>),
}

struct OutState {
    target: OutTarget,
    seq: i64,
    err: Option<String>,
}

impl OutState {
    fn send_response(&mut self, mut resp: Response) -> Result<(), DapError> {
        if let Some(e) = &self.err {
            return Err(DapError::msg(e.clone()));
        }
        self.seq += 1;
        resp.seq = self.seq;
        match &mut self.target {
            OutTarget::Writer(w) => {
                if let Err(e) = write_frame(w, &resp) {
                    self.err = Some(e.to_string());
                    return Err(e);
                }
            }
            OutTarget::Channel(tx) => {
                let wire = WireMessage {
                    seq: resp.seq,
                    msg_type: resp.msg_type,
                    command: Some(resp.command),
                    event: None,
                    request_seq: Some(resp.request_seq),
                    success: Some(resp.success),
                    message: resp.message,
                    body: resp.body,
                };
                if tx.send(wire).is_err() {
                    self.err = Some("channel closed".to_owned());
                    return Err(DapError::msg("channel closed"));
                }
            }
        }
        Ok(())
    }

    fn send_event(&mut self, mut ev: Event) -> Result<(), DapError> {
        if let Some(e) = &self.err {
            return Err(DapError::msg(e.clone()));
        }
        self.seq += 1;
        ev.seq = self.seq;
        match &mut self.target {
            OutTarget::Writer(w) => {
                if let Err(e) = write_frame(w, &ev) {
                    self.err = Some(e.to_string());
                    return Err(e);
                }
            }
            OutTarget::Channel(tx) => {
                let wire = WireMessage {
                    seq: ev.seq,
                    msg_type: ev.msg_type,
                    command: None,
                    event: Some(ev.event),
                    request_seq: None,
                    success: None,
                    message: None,
                    body: ev.body,
                };
                if tx.send(wire).is_err() {
                    self.err = Some("channel closed".to_owned());
                    return Err(DapError::msg("channel closed"));
                }
            }
        }
        Ok(())
    }
}

struct AdapterState {
    sess: Option<Arc<dyn DebugSession>>,
    running: bool,
    refs: HashMap<i64, Vec<Variable>>,
    next_ref: i64,
    locals: HashMap<i64, i64>,
    rules: HashMap<i64, BpRule>,
    line_rules: HashMap<String, Vec<i64>>,
    func_rules: Vec<i64>,
    func_bps: BTreeSet<i64>,
    data_rules: Vec<i64>,
    data_bps: BTreeSet<i64>,
}

impl AdapterState {
    fn new() -> Self {
        Self {
            sess: None,
            running: false,
            refs: HashMap::new(),
            next_ref: 1,
            locals: HashMap::new(),
            rules: HashMap::new(),
            line_rules: HashMap::new(),
            func_rules: Vec::new(),
            func_bps: BTreeSet::new(),
            data_rules: Vec::new(),
            data_bps: BTreeSet::new(),
        }
    }

    fn clear_session_state(&mut self) -> (Option<Arc<dyn DebugSession>>, bool) {
        let sess = self.sess.take();
        let running = self.running;
        self.refs.clear();
        self.locals.clear();
        self.next_ref = 1;
        self.rules.clear();
        self.line_rules.clear();
        self.func_rules.clear();
        self.func_bps.clear();
        self.data_rules.clear();
        self.data_bps.clear();
        (sess, running)
    }
}

/// Core stateful DAP adapter shared by stdio, TCP, and in-memory `DapSession`.
pub struct Adapter {
    out: Arc<Mutex<OutState>>,
    state: Arc<Mutex<AdapterState>>,
    resumes: Mutex<Vec<JoinHandle<()>>>,
}

impl Adapter {
    fn with_target(target: OutTarget) -> Self {
        Self {
            out: Arc::new(Mutex::new(OutState {
                target,
                seq: 0,
                err: None,
            })),
            state: Arc::new(Mutex::new(AdapterState::new())),
            resumes: Mutex::new(Vec::new()),
        }
    }

    /// Creates an adapter writing `Content-Length`-framed messages to `writer`.
    pub fn new<W: Write + Send + 'static>(writer: W) -> Self {
        Self::with_target(OutTarget::Writer(Box::new(writer)))
    }

    fn output_sink(&self) -> OutputSink {
        let out = Arc::clone(&self.out);
        Arc::new(move |category: &str, text: &str| {
            let _ = out.lock().send_event(Event::new(
                0,
                "output",
                Some(json!({ "category": category, "output": text })),
            ));
        })
    }

    fn respond(
        &self,
        msg: &ProtocolMessage,
        body: Option<Value>,
        err: Option<String>,
    ) -> Result<(), DapError> {
        let cmd = msg.command.as_deref().unwrap_or("");
        let resp = match err {
            None => Response::ok(0, msg.seq, cmd, body),
            Some(e) => Response::err(0, msg.seq, cmd, e),
        };
        self.out.lock().send_response(resp)
    }

    fn emit(&self, name: &str, body: Option<Value>) -> Result<(), DapError> {
        self.out.lock().send_event(Event::new(0, name, body))
    }

    fn write_err(&self) -> Option<String> {
        self.out.lock().err.clone()
    }

    /// Detaches or stops any active session and waits for in-flight resume threads to finish.
    /// Returns `true` if a resume run was in flight.
    pub fn reset(&self) -> bool {
        self.reset_with(true)
    }

    fn reset_with(&self, detach_only: bool) -> bool {
        let (sess, running) = self.state.lock().clear_session_state();
        if let Some(s) = sess {
            if detach_only {
                s.detach();
            } else {
                s.stop();
            }
        }
        let handles = std::mem::take(&mut *self.resumes.lock());
        for h in handles {
            let _ = h.join();
        }
        self.state.lock().running = false;
        running
    }

    fn stopped_session(&self) -> Result<Arc<dyn DebugSession>, String> {
        let st = self.state.lock();
        let Some(s) = &st.sess else {
            return Err("no program is running".to_owned());
        };
        if st.running {
            return Err("the program is running".to_owned());
        }
        Ok(Arc::clone(s))
    }

    /// Handles one incoming DAP request. Returns `Ok(true)` on `disconnect`.
    pub fn handle(&self, msg: &ProtocolMessage) -> Result<bool, DapError> {
        let cmd = msg.command.as_deref().unwrap_or("");
        match cmd {
            "initialize" => {
                let caps = serde_json::to_value(Capabilities::default())?;
                self.respond(msg, Some(caps), None)?;
                self.emit("initialized", None)?;
                Ok(false)
            }
            "launch" => {
                let args: LaunchArgs = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                self.reset();
                let (sess, info) = match launch(&args, self.output_sink()) {
                    Ok(pair) => pair,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess_arc: Arc<dyn DebugSession> = Arc::from(sess);
                self.state.lock().sess = Some(sess_arc);
                let desc = info.describe();
                let body = serde_json::to_value(&info)?;
                self.respond(msg, Some(body), None)?;
                self.emit(
                    "output",
                    Some(json!({ "category": "console", "output": desc })),
                )?;
                Ok(false)
            }
            "attach" => {
                let args: AttachArgs = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                self.reset();
                let (sess, info) = match attach(&args, self.output_sink()) {
                    Ok(pair) => pair,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess_arc: Arc<dyn DebugSession> = Arc::from(sess);
                self.state.lock().sess = Some(sess_arc);
                let desc = info.describe();
                let body = serde_json::to_value(&info)?;
                self.respond(msg, Some(body), None)?;
                self.emit(
                    "output",
                    Some(json!({ "category": "console", "output": desc })),
                )?;
                Ok(false)
            }
            "setBreakpoints" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct SourceArg {
                    #[serde(default)]
                    path: String,
                }
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct BpArg {
                    #[serde(default)]
                    line: usize,
                    #[serde(default)]
                    condition: String,
                    #[serde(default)]
                    hit_condition: String,
                    #[serde(default)]
                    log_message: String,
                }
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    source: SourceArg,
                    #[serde(default)]
                    breakpoints: Vec<BpArg>,
                }

                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };

                let mut out = vec![Breakpoint::default(); args.breakpoints.len()];
                let mut lines = Vec::new();
                let mut sent = Vec::new();
                let mut rules = Vec::new();
                for (i, bp) in args.breakpoints.iter().enumerate() {
                    match BpRule::parse(&bp.condition, &bp.hit_condition, &bp.log_message) {
                        Ok(rule) => {
                            lines.push(bp.line);
                            sent.push(i);
                            rules.push(rule);
                        }
                        Err(e) => {
                            out[i] = Breakpoint {
                                id: 0,
                                verified: false,
                                line: bp.line as i64,
                                message: Some(e),
                                source: Some(Source::path_only(args.source.path.clone())),
                            };
                        }
                    }
                }

                let set = sess.set_breakpoints(&args.source.path, &lines);
                {
                    let mut st = self.state.lock();
                    if let Some(old) = st.line_rules.remove(&args.source.path) {
                        for id in old {
                            st.rules.remove(&id);
                        }
                    }
                    let mut new_rule_ids = Vec::new();
                    for ((bp, orig_idx), rule_opt) in
                        set.into_iter().zip(sent).zip(rules)
                    {
                        let id = bp.id;
                        out[orig_idx] = bp;
                        if let Some(rule) = rule_opt
                            && id != 0
                        {
                            st.rules.insert(id, rule);
                            new_rule_ids.push(id);
                        }
                    }
                    st.line_rules.insert(args.source.path, new_rule_ids);
                }

                self.respond(msg, Some(json!({ "breakpoints": out })), None)?;
                Ok(false)
            }
            "setFunctionBreakpoints" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct FuncBpArg {
                    #[serde(default)]
                    name: String,
                    #[serde(default)]
                    condition: String,
                    #[serde(default)]
                    hit_condition: String,
                }
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    breakpoints: Vec<FuncBpArg>,
                }

                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };

                let mut out = vec![Breakpoint::default(); args.breakpoints.len()];
                let mut names = Vec::new();
                let mut sent = Vec::new();
                let mut rules = Vec::new();
                for (i, bp) in args.breakpoints.iter().enumerate() {
                    match BpRule::parse(&bp.condition, &bp.hit_condition, "") {
                        Ok(rule) => {
                            names.push(bp.name.clone());
                            sent.push(i);
                            rules.push(rule);
                        }
                        Err(e) => {
                            out[i] = Breakpoint {
                                id: 0,
                                verified: false,
                                line: 0,
                                message: Some(e),
                                source: None,
                            };
                        }
                    }
                }

                let set = sess.set_function_breakpoints(&names);
                {
                    let mut st = self.state.lock();
                    let old_rules = std::mem::take(&mut st.func_rules);
                    for id in old_rules {
                        st.rules.remove(&id);
                    }
                    st.func_bps.clear();
                    for ((bp, orig_idx), rule_opt) in
                        set.into_iter().zip(sent).zip(rules)
                    {
                        let id = bp.id;
                        out[orig_idx] = bp;
                        if id != 0 {
                            st.func_bps.insert(id);
                            if let Some(rule) = rule_opt {
                                st.rules.insert(id, rule);
                                st.func_rules.push(id);
                            }
                        }
                    }
                }

                self.respond(msg, Some(json!({ "breakpoints": out })), None)?;
                Ok(false)
            }
            "dataBreakpointInfo" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    variables_reference: i64,
                    #[serde(default)]
                    name: String,
                    #[serde(default)]
                    frame_id: i64,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };
                let frame_id = if args.variables_reference != 0 {
                    match self.state.lock().locals.get(&args.variables_reference).copied() {
                        Some(fid) => fid,
                        None => {
                            let info = DataBreakpointInfo {
                                data_id: None,
                                description: "only Locals variables can be watched".to_owned(),
                                access_types: None,
                                can_persist: Some(false),
                            };
                            self.respond(msg, Some(serde_json::to_value(&info)?), None)?;
                            return Ok(false);
                        }
                    }
                } else {
                    args.frame_id
                };
                match sess.data_breakpoint_info(frame_id, &args.name) {
                    Ok(info) => {
                        self.respond(msg, Some(serde_json::to_value(&info)?), None)?;
                    }
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                    }
                }
                Ok(false)
            }
            "setDataBreakpoints" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    breakpoints: Vec<DataBreakpoint>,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };

                let mut out = vec![Breakpoint::default(); args.breakpoints.len()];
                let mut specs = Vec::new();
                let mut sent = Vec::new();
                let mut rules = Vec::new();
                for (i, bp) in args.breakpoints.iter().enumerate() {
                    match BpRule::parse(&bp.condition, &bp.hit_condition, "") {
                        Ok(rule) => {
                            specs.push(DataBreakpointSpec {
                                data_id: bp.data_id.clone(),
                                access_type: bp.access_type.unwrap_or(DataBreakpointAccessType::Write),
                            });
                            sent.push(i);
                            rules.push(rule);
                        }
                        Err(e) => {
                            out[i] = Breakpoint {
                                id: 0,
                                verified: false,
                                line: 0,
                                message: Some(e),
                                source: None,
                            };
                        }
                    }
                }

                let set = sess.set_data_breakpoints(&specs);
                {
                    let mut st = self.state.lock();
                    let old_rules = std::mem::take(&mut st.data_rules);
                    for id in old_rules {
                        st.rules.remove(&id);
                    }
                    st.data_bps.clear();
                    for ((bp, orig_idx), rule_opt) in set.into_iter().zip(sent).zip(rules) {
                        let id = bp.id;
                        out[orig_idx] = bp;
                        if id != 0 {
                            st.data_bps.insert(id);
                            if let Some(rule) = rule_opt {
                                st.rules.insert(id, rule);
                                st.data_rules.push(id);
                            }
                        }
                    }
                }

                self.respond(msg, Some(json!({ "breakpoints": out })), None)?;
                Ok(false)
            }
            "setExceptionBreakpoints" => {
                self.respond(msg, Some(json!({ "breakpoints": [] })), None)?;
                Ok(false)
            }
            "configurationDone" => {
                self.start_resume(msg, StepMode::Start, 0)?;
                Ok(false)
            }
            "threads" => {
                let sess = self.state.lock().sess.clone();
                let threads = sess.map_or_else(Vec::new, |s| s.threads());
                self.respond(msg, Some(json!({ "threads": threads })), None)?;
                Ok(false)
            }
            "stackTrace" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    thread_id: i64,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };
                match sess.stack_trace(args.thread_id) {
                    Ok(frames) => {
                        let total = frames.len();
                        self.respond(
                            msg,
                            Some(json!({ "stackFrames": frames, "totalFrames": total })),
                            None,
                        )?;
                    }
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                    }
                }
                Ok(false)
            }
            "scopes" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    frame_id: i64,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };
                let groups = match sess.scopes(args.frame_id) {
                    Ok(g) => g,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let scopes: Vec<Scope> = {
                    let mut st = self.state.lock();
                    groups
                        .into_iter()
                        .map(|g| {
                            let r = st.next_ref;
                            st.next_ref += 1;
                            if g.name == "Locals" {
                                st.locals.insert(r, args.frame_id);
                            }
                            st.refs.insert(r, g.vars);
                            Scope {
                                name: g.name,
                                presentation_hint: g.hint,
                                variables_reference: r,
                                expensive: false,
                            }
                        })
                        .collect()
                };
                self.respond(msg, Some(json!({ "scopes": scopes })), None)?;
                Ok(false)
            }
            "variables" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    variables_reference: i64,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let vars = self.state.lock().refs.get(&args.variables_reference).cloned();
                match vars {
                    Some(v) => {
                        self.respond(msg, Some(json!({ "variables": v })), None)?;
                    }
                    None => {
                        self.respond(
                            msg,
                            None,
                            Some(format!(
                                "unknown variables reference {}",
                                args.variables_reference
                            )),
                        )?;
                    }
                }
                Ok(false)
            }
            "continue" | "next" | "stepIn" | "stepOut" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    thread_id: i64,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let mode = match cmd {
                    "continue" => StepMode::Continue,
                    "next" => StepMode::Next,
                    "stepIn" => StepMode::StepIn,
                    "stepOut" => StepMode::StepOut,
                    _ => unreachable!(),
                };
                self.start_resume(msg, mode, args.thread_id)?;
                Ok(false)
            }
            "pause" => {
                let (sess, running) = {
                    let st = self.state.lock();
                    (st.sess.clone(), st.running)
                };
                match (sess, running) {
                    (None, _) => {
                        self.respond(msg, None, Some("no program is running".to_owned()))?;
                    }
                    (Some(_), false) => {
                        self.respond(msg, None, Some("the program is not running".to_owned()))?;
                    }
                    (Some(s), true) => match s.pause() {
                        Ok(()) => self.respond(msg, None, None)?,
                        Err(e) => self.respond(msg, None, Some(e))?,
                    },
                }
                Ok(false)
            }
            "evaluate" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    expression: String,
                    #[serde(default)]
                    frame_id: i64,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };
                let mut result: Option<DVal> = None;
                let expr = args.expression.trim().to_owned();
                let res = sess.eval_in(args.frame_id, &mut |sc| {
                    result = Some(eval_string(&expr, sc)?);
                    Ok(())
                });
                match (res, result) {
                    (Ok(()), Some(v)) => {
                        self.respond(
                            msg,
                            Some(json!({
                                "result": v.to_string(),
                                "type": v.type_name(),
                                "variablesReference": 0,
                            })),
                            None,
                        )?;
                    }
                    (Err(e), _) => {
                        self.respond(msg, None, Some(e))?;
                    }
                    (Ok(()), None) => {
                        self.respond(msg, None, Some("evaluation produced no value".to_owned()))?;
                    }
                }
                Ok(false)
            }
            "setVariable" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Args {
                    #[serde(default)]
                    variables_reference: i64,
                    #[serde(default)]
                    name: String,
                    #[serde(default)]
                    value: String,
                }
                let args: Args = match parse_args(msg) {
                    Ok(a) => a,
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                        return Ok(false);
                    }
                };
                let sess = match self.stopped_session() {
                    Ok(s) => s,
                    Err(why) => {
                        self.respond(msg, None, Some(why))?;
                        return Ok(false);
                    }
                };
                let frame = self
                    .state
                    .lock()
                    .locals
                    .get(&args.variables_reference)
                    .copied();
                let Some(frame_id) = frame else {
                    self.respond(
                        msg,
                        None,
                        Some("only the variables of a Locals scope can be set".to_owned()),
                    )?;
                    return Ok(false);
                };
                match sess.set_variable(frame_id, &args.name, &args.value) {
                    Ok(v) => {
                        if let Some(vars) = self.state.lock().refs.get_mut(&args.variables_reference)
                        {
                            for slot in vars.iter_mut() {
                                if slot.name == v.name {
                                    *slot = v.clone();
                                }
                            }
                        }
                        self.respond(
                            msg,
                            Some(json!({
                                "value": v.value,
                                "type": v.r#type.unwrap_or_default(),
                                "variablesReference": 0,
                            })),
                            None,
                        )?;
                    }
                    Err(e) => {
                        self.respond(msg, None, Some(e))?;
                    }
                }
                Ok(false)
            }
            "disconnect" => {
                self.reset_with(true);
                self.respond(msg, None, None)?;
                Ok(true)
            }
            "terminate" => {
                let reported = self.reset_with(false);
                self.respond(msg, None, None)?;
                if !reported {
                    self.emit("terminated", None)?;
                }
                Ok(false)
            }
            other => {
                self.respond(msg, None, Some(format!("unsupported command: {other}")))?;
                Ok(false)
            }
        }
    }

    fn start_resume(&self, msg: &ProtocolMessage, mode: StepMode, thread: i64) -> Result<(), DapError> {
        let sess = match self.stopped_session() {
            Ok(s) => s,
            Err(why) => {
                self.respond(msg, None, Some(why))?;
                return Ok(());
            }
        };
        {
            let mut st = self.state.lock();
            st.running = true;
            st.refs.clear();
            st.locals.clear();
            st.next_ref = 1;
        }
        let body = if mode == StepMode::Start {
            None
        } else {
            Some(json!({ "allThreadsContinued": true }))
        };
        if let Err(e) = self.respond(msg, body, None) {
            self.state.lock().running = false;
            return Err(e);
        }

        let state = Arc::clone(&self.state);
        let out = Arc::clone(&self.out);
        let handle = thread::spawn(move || {
            let mut st = sess.resume(mode, thread);
            while st.done.is_none() && !st.hits.is_empty() {
                let stopping = evaluate_stop_rules(&state, &out, sess.as_ref(), &st.hits);
                if !stopping.is_empty() {
                    let reason = stop_reason_for_ids(&state, &stopping);
                    st.hits = stopping;
                    st.reason = reason;
                    break;
                }
                if !matches!(mode, StepMode::Start | StepMode::Continue) {
                    st.reason = "step".to_owned();
                    st.hits.clear();
                    break;
                }
                st = sess.resume(StepMode::Continue, st.thread);
            }
            state.lock().running = false;
            report_stop(&out, st);
        });
        let mut finished = Vec::new();
        {
            let mut guard = self.resumes.lock();
            let mut i = 0;
            while i < guard.len() {
                if guard[i].is_finished() {
                    finished.push(guard.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            guard.push(handle);
        }
        for h in finished {
            let _ = h.join();
        }
        Ok(())
    }

    /// Runs the framed DAP message loop over `reader` until EOF or `disconnect`.
    pub fn serve_reader<R: BufRead>(&self, mut reader: R) -> Result<(), DapError> {
        let result = loop {
            let msg = match read_message(&mut reader) {
                Ok(m) => m,
                Err(DapError::Eof) => break Ok(()),
                Err(e) => break Err(e),
            };
            if msg.msg_type != "request" {
                continue;
            }
            let stop = match self.handle(&msg) {
                Ok(s) => s,
                Err(e) => break Err(e),
            };
            if let Some(werr) = self.write_err() {
                break Err(DapError::msg(werr));
            }
            if stop {
                break Ok(());
            }
        };
        self.reset();
        result
    }
}

fn evaluate_stop_rules(
    state: &Arc<Mutex<AdapterState>>,
    out: &Arc<Mutex<OutState>>,
    sess: &dyn DebugSession,
    hits: &[i64],
) -> Vec<i64> {
    let mut stopping = Vec::new();
    for &id in hits {
        let (has_rule, cond_expr, hit_cond, log_tmpl) = {
            let st = state.lock();
            match st.rules.get(&id) {
                None => (false, None, None, None),
                Some(r) => (true, r.cond.clone(), r.hit.clone(), r.log.clone()),
            }
        };
        if !has_rule {
            stopping.push(id);
            continue;
        }
        if let Some(cond) = cond_expr {
            let mut holds = false;
            let eval_res = sess.eval_in(0, &mut |sc| {
                holds = eval_bool(&cond, sc)?;
                Ok(())
            });
            if let Err(e) = eval_res {
                emit_output(out, "console", &format!("breakpoint {id}: condition: {e}\n"));
                stopping.push(id);
                continue;
            }
            if !holds {
                continue;
            }
        }
        let hit_count = {
            let mut st = state.lock();
            if let Some(r) = st.rules.get_mut(&id) {
                r.hits += 1;
                r.hits
            } else {
                1
            }
        };
        if let Some(hc) = hit_cond
            && !hc.holds(hit_count)
        {
            continue;
        }
        if let Some(tmpl) = log_tmpl {
            let mut rendered = String::new();
            if let Err(e) = sess.eval_in(0, &mut |sc| {
                rendered = tmpl.render(sc);
                Ok(())
            }) {
                rendered = format!("<{e}>");
            }
            emit_output(out, "console", &format!("{rendered}\n"));
            continue;
        }
        stopping.push(id);
    }
    stopping
}

fn stop_reason_for_ids(state: &Arc<Mutex<AdapterState>>, ids: &[i64]) -> String {
    let st = state.lock();
    if ids.iter().any(|id| st.data_bps.contains(id)) {
        return "data breakpoint".to_owned();
    }
    for &id in ids {
        if !st.func_bps.contains(&id) {
            return "breakpoint".to_owned();
        }
    }
    "function breakpoint".to_owned()
}

fn emit_output(out: &Arc<Mutex<OutState>>, category: &str, text: &str) {
    let _ = out.lock().send_event(Event::new(
        0,
        "output",
        Some(json!({ "category": category, "output": text })),
    ));
}

fn report_stop(out: &Arc<Mutex<OutState>>, st: StopState) {
    if let Some(done) = st.done {
        for o in done.output {
            emit_output(out, &o.category, &o.text);
        }
        if done.code >= 0 {
            let _ = out.lock().send_event(Event::new(
                0,
                "exited",
                Some(json!({ "exitCode": done.code })),
            ));
        }
        let _ = out.lock().send_event(Event::new(0, "terminated", None));
        return;
    }
    let mut body = json!({
        "reason": st.reason,
        "threadId": st.thread,
        "allThreadsStopped": true,
    });
    if !st.description.is_empty() {
        body["description"] = json!(st.description);
        body["text"] = json!(st.description);
    }
    if !st.hits.is_empty() {
        body["hitBreakpointIds"] = json!(st.hits);
    }
    let _ = out.lock().send_event(Event::new(0, "stopped", Some(body)));
}

fn parse_args<T: Default + for<'de> Deserialize<'de>>(msg: &ProtocolMessage) -> Result<T, String> {
    let Some(val) = &msg.arguments else {
        return Ok(T::default());
    };
    if val.is_null() {
        return Ok(T::default());
    }
    serde_json::from_value(val.clone()).map_err(|e| {
        format!(
            "{} arguments: {e}",
            msg.command.as_deref().unwrap_or("request")
        )
    })
}

/// Serves DAP over `stdin` and `stdout` with `Content-Length` framing.
pub fn serve_stdio() -> Result<(), DapError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_io(BufReader::new(stdin.lock()), stdout)
}

/// Serves DAP over an arbitrary buffered reader and writer with `Content-Length` framing.
pub fn serve_io<R: BufRead, W: Write + Send + 'static>(reader: R, writer: W) -> Result<(), DapError> {
    let adapter = Adapter::new(writer);
    adapter.serve_reader(reader)
}

/// Listens on `addr` (e.g. `"127.0.0.1:4711"`) and serves DAP over each accepted TCP connection
/// concurrently on a dedicated thread per client, isolating client errors.
pub fn serve_tcp<A: ToSocketAddrs>(addr: A) -> Result<(), DapError> {
    let listener = TcpListener::bind(addr)?;
    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("hidap: TCP accept error: {e}");
                continue;
            }
        };
        let reader_stream = match stream.try_clone() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("hidap: TCP stream clone error: {e}");
                continue;
            }
        };
        thread::spawn(move || {
            let adapter = Adapter::new(stream);
            if let Err(e) = adapter.serve_reader(BufReader::new(reader_stream))
                && !matches!(e, DapError::Eof)
            {
                eprintln!("hidap: client session error: {e}");
            }
        });
    }
    Ok(())
}

/// Serves a single TCP connection on `listener` (useful for tests and single-client tools).
pub fn serve_tcp_once(listener: &TcpListener) -> Result<(), DapError> {
    let (stream, _) = listener.accept()?;
    let reader_stream = stream.try_clone()?;
    let adapter = Adapter::new(stream);
    adapter.serve_reader(BufReader::new(reader_stream))
}

// ---------------------------------------------------------------------------
// In-memory `DapSession` for direct programmatic use and testing
// ---------------------------------------------------------------------------

/// Ergonomic in-memory DAP session that drives [`Adapter`] directly without sockets or stdio.
pub struct DapSession {
    adapter: Adapter,
    rx: Receiver<WireMessage>,
    seq: i64,
    transcript: Vec<WireMessage>,
}

impl Default for DapSession {
    fn default() -> Self {
        Self::new()
    }
}

impl DapSession {
    /// Creates a new in-memory DAP session.
    #[must_use]
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            adapter: Adapter::with_target(OutTarget::Channel(tx)),
            rx,
            seq: 0,
            transcript: Vec::new(),
        }
    }

    /// Sends a DAP request and waits for its matching response, returning `(response, events_seen)`.
    pub fn request(
        &mut self,
        command: &str,
        arguments: Option<Value>,
    ) -> Result<(WireMessage, Vec<WireMessage>), DapError> {
        self.seq += 1;
        let req_seq = self.seq;
        let msg = ProtocolMessage {
            seq: req_seq,
            msg_type: "request".to_owned(),
            command: Some(command.to_owned()),
            event: None,
            arguments,
        };
        let _ = self.adapter.handle(&msg)?;
        let mut events = Vec::new();
        loop {
            let w = self.recv_timeout(Duration::from_secs(60))?;
            if w.msg_type == "response" && w.request_seq == Some(req_seq) {
                return Ok((w, events));
            }
            events.push(w);
        }
    }

    /// Waits for the next event named `event_name`, returning `(event, earlier_messages)`.
    pub fn wait_event(
        &mut self,
        event_name: &str,
    ) -> Result<(WireMessage, Vec<WireMessage>), DapError> {
        let mut before = Vec::new();
        loop {
            let w = self.recv_timeout(Duration::from_secs(60))?;
            if w.msg_type == "event" && w.event.as_deref() == Some(event_name) {
                return Ok((w, before));
            }
            before.push(w);
        }
    }

    /// Receives the next wire message with a timeout.
    pub fn recv_timeout(&mut self, timeout: Duration) -> Result<WireMessage, DapError> {
        let msg = self
            .rx
            .recv_timeout(timeout)
            .map_err(|e| DapError::msg(format!("timed out waiting for DAP message: {e}")))?;
        self.transcript.push(msg.clone());
        Ok(msg)
    }

    /// Collects all output emitted so far for `category` (`"stdout"`, `"stderr"`, `"console"`).
    #[must_use]
    pub fn output_text(&self, category: &str) -> String {
        let mut out = String::new();
        for m in &self.transcript {
            if m.msg_type == "event"
                && m.event.as_deref() == Some("output")
                && let Some(body) = &m.body
                && body.get("category").and_then(Value::as_str) == Some(category)
                && let Some(text) = body.get("output").and_then(Value::as_str)
            {
                out.push_str(text);
            }
        }
        out
    }

    /// Convenience helper: fetches all scopes and their variables for `frame_id`.
    pub fn scopes_map(
        &mut self,
        frame_id: i64,
    ) -> Result<BTreeMap<String, BTreeMap<String, String>>, DapError> {
        let (resp, _) = self.request("scopes", Some(json!({ "frameId": frame_id })))?;
        if resp.success != Some(true) {
            return Err(DapError::msg(
                resp.message.unwrap_or_else(|| "scopes failed".to_owned()),
            ));
        }
        let scopes: Vec<Scope> = serde_json::from_value(
            resp.body
                .as_ref()
                .and_then(|b| b.get("scopes"))
                .cloned()
                .unwrap_or_else(|| json!([])),
        )?;
        let mut map = BTreeMap::new();
        for sc in scopes {
            let (vresp, _) = self.request(
                "variables",
                Some(json!({ "variablesReference": sc.variables_reference })),
            )?;
            let vars: Vec<Variable> = serde_json::from_value(
                vresp
                    .body
                    .as_ref()
                    .and_then(|b| b.get("variables"))
                    .cloned()
                    .unwrap_or_else(|| json!([])),
            )?;
            let mut vmap = BTreeMap::new();
            for v in vars {
                vmap.insert(v.name, v.value);
            }
            map.insert(sc.name, vmap);
        }
        Ok(map)
    }

    /// Returns all messages recorded in this session's transcript.
    #[must_use]
    pub fn transcript(&self) -> &[WireMessage] {
        &self.transcript
    }
}

impl Drop for DapSession {
    fn drop(&mut self) {
        self.adapter.reset();
    }
}
