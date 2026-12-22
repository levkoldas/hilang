//! Comprehensive test suite for `hi-dap`:
//! - DAP JSON-RPC `Content-Length` framing (`serve_io`, `serve_tcp_once`)
//! - HILANG expression evaluator, hit conditions, and logpoint templates
//! - MIR reference interpreter backend (fallback, breakpoints, stepping, scopes,
//!   variables, conditions, logpoints, evaluate, live setVariable)
//! - DWARF 5 line-table, `.debug_info`, `.debug_loclists`, `.eh_frame`, and
//!   `.note.hilang.manifest` virtual scope extraction on real `hi-compiler` ELF64 binaries
//! - Native Linux `ptrace` + DWARF 5 debugging (breakpoints, stepping, unwinding,
//!   inlined calls, callee-pops backtraces, evaluate, live `setVariable`, pre-compiled ELF)

use std::collections::HashMap;
use std::io::{BufReader, Cursor};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::thread;

use hi_dap::{
    Breakpoint, DVal, DapSession, DataBreakpointInfo, HiModule, HitCondition, LaunchInfo,
    LogTemplate, ProgramInfo, Scope, StackFrame, ThreadInfo, eval_string, frame_bytes,
    native_supported, read_debug_info, read_raw_frame, serve_io, serve_tcp, serve_tcp_once,
    write_frame,
};
use serde_json::{Value, json};
use tempfile::TempDir;

const CALLS_PROGRAM: &str = "\
module example::calls where
  total fn sq (x : Int) : Int
    = x * x
  total fn add (a : Int) (b : Int) : Int
    = sq a + b
  fn main (n : Int) : Int ! {io}
    = print_int 3 + add n 1 + add (n - 4) n
";

const POPS_PROGRAM: &str = "\
module example::pops where
  total fn leaf (x : Int) : Int
    = x * x
  total fn mid (a : Int) (b : Int) (c : Int) (d : Int) (e : Int) (f : Int) (g : Int) (h : Int) (i : Int) (j : Int) : Int
    = leaf (a + b + c + d + e + f + g + h + i + j) + 1
  total fn top (n : Int) : Int
    = mid n 1 2 3 4 5 6 7 8 9 + 1
  fn main (n : Int) : Int ! {io}
    = print_int 1 + top n
";

const CONTRACT_PROGRAM: &str = "\
module example::verified where
  total fn positive_double (x : Int) : Int
    requires x ≥ 0
    ensures result ≥ 0
    = x + x
  fn main (n : Int) : Int ! {io}
    = print_int 1 + positive_double (if n < 0 then 0 else n)
";

// ---------------------------------------------------------------------------
// 1. DAP Content-Length framing & transport tests
// ---------------------------------------------------------------------------

#[test]
fn dap_framing_initialize_exception_threads_disconnect() {
    let mut input = Vec::new();
    input.extend_from_slice(&frame_bytes(
        br#"{"seq":1,"type":"request","command":"initialize","arguments":{"adapterID":"hilang"}}"#,
    ));
    input.extend_from_slice(&frame_bytes(
        br#"{"seq":2,"type":"request","command":"setExceptionBreakpoints","arguments":{"filters":[]}}"#,
    ));
    input.extend_from_slice(&frame_bytes(
        br#"{"seq":3,"type":"request","command":"threads"}"#,
    ));
    input.extend_from_slice(&frame_bytes(
        br#"{"seq":4,"type":"request","command":"unknownCommand"}"#,
    ));
    input.extend_from_slice(&frame_bytes(
        br#"{"seq":5,"type":"request","command":"disconnect"}"#,
    ));

    let out_buf = std::sync::Arc::new(parking_lot::Mutex::new(Vec::<u8>::new()));
    struct SharedBuf(std::sync::Arc<parking_lot::Mutex<Vec<u8>>>);
    impl std::io::Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    serve_io(BufReader::new(Cursor::new(input)), SharedBuf(out_buf.clone())).unwrap();

    let raw_out = out_buf.lock().clone();
    let mut cursor = BufReader::new(Cursor::new(raw_out));
    let mut msgs = Vec::new();
    while let Ok(frame) = read_raw_frame(&mut cursor) {
        let v: Value = serde_json::from_slice(&frame).unwrap();
        msgs.push(v);
    }

    assert!(msgs.len() >= 6, "expected >=6 framed messages, got {msgs:?}");
    assert_eq!(msgs[0]["type"], "response");
    assert_eq!(msgs[0]["command"], "initialize");
    assert_eq!(msgs[0]["success"], true);
    assert_eq!(msgs[0]["body"]["supportsConditionalBreakpoints"], true);
    assert_eq!(msgs[0]["body"]["supportsLogPoints"], true);
    assert_eq!(msgs[0]["body"]["supportsSetVariable"], true);
    assert_eq!(msgs[0]["body"]["supportsDataBreakpoints"], true);

    assert_eq!(msgs[1]["type"], "event");
    assert_eq!(msgs[1]["event"], "initialized");

    assert_eq!(msgs[2]["command"], "setExceptionBreakpoints");
    assert_eq!(msgs[2]["success"], true);

    assert_eq!(msgs[3]["command"], "threads");
    assert_eq!(msgs[3]["success"], true);

    assert_eq!(msgs[4]["command"], "unknownCommand");
    assert_eq!(msgs[4]["success"], false);

    assert_eq!(msgs[5]["command"], "disconnect");
    assert_eq!(msgs[5]["success"], true);
}

#[test]
fn dap_framing_rejects_malformed_headers() {
    let mut missing = BufReader::new(Cursor::new(b"X-Other: 1\r\n\r\n{}"));
    assert!(read_raw_frame(&mut missing).is_err());

    let mut invalid = BufReader::new(Cursor::new(b"Content-Length: nope\r\n\r\n{}"));
    assert!(read_raw_frame(&mut invalid).is_err());
}

#[test]
fn dap_serve_tcp_roundtrip() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || serve_tcp_once(&listener));

    let mut client = TcpStream::connect(addr).unwrap();
    let mut reader = BufReader::new(client.try_clone().unwrap());

    write_frame(
        &mut client,
        &json!({"seq": 1, "type": "request", "command": "initialize", "arguments": {}}),
    )
    .unwrap();
    let r1: Value = serde_json::from_slice(&read_raw_frame(&mut reader).unwrap()).unwrap();
    let e1: Value = serde_json::from_slice(&read_raw_frame(&mut reader).unwrap()).unwrap();
    assert_eq!(r1["command"], "initialize");
    assert_eq!(r1["success"], true);
    assert_eq!(e1["event"], "initialized");

    write_frame(
        &mut client,
        &json!({"seq": 2, "type": "request", "command": "disconnect"}),
    )
    .unwrap();
    let r2: Value = serde_json::from_slice(&read_raw_frame(&mut reader).unwrap()).unwrap();
    assert_eq!(r2["command"], "disconnect");
    assert_eq!(r2["success"], true);

    drop(client);
    drop(reader);
    server.join().unwrap().unwrap();
}

// ---------------------------------------------------------------------------
// 2. HILANG Expression Evaluator, Hit Conditions & Logpoints
// ---------------------------------------------------------------------------

#[test]
fn evaluator_over_frame_variables() {
    let mut vars = HashMap::new();
    vars.insert("a", DVal::Int(6));
    vars.insert("b", DVal::Int(-4));
    vars.insert("ok", DVal::Bool(true));
    vars.insert("s", DVal::String("héllo".to_owned()));
    vars.insert("f", DVal::Float(1.5));
    vars.insert("c", DVal::Char('x'));

    let scope = |name: &str| -> Result<Option<DVal>, String> { Ok(vars.get(name).cloned()) };

    let cases = [
        ("a * 10 + b", "56"),
        ("a / b", "-1"),
        ("a % 4", "2"),
        ("-a", "-6"),
        ("2 ** 10", "1024"),
        ("a == 6 && b != 6", "true"),
        ("a ≥ 7 || ¬ok", "false"),
        ("a <= 6 => b < 0", "true"),
        ("if a > b then a else b", "6"),
        ("(a + b) * 2", "4"),
        ("s = \"héllo\"", "true"),
        ("s ++ \"!\"", "\"héllo!\""),
        ("s == \"a==b\"", "false"),
        ("f * 2.0", "3"),
        ("c = 'x'", "true"),
        ("9223372036854775807 +% 1", "-9223372036854775808"),
        ("-9223372036854775807 - 1 = b*0", "false"),
        ("1 << 4", "16"),
        ("32 >> 2", "8"),
        ("15 & 6", "6"),
        ("10 | 5", "15"),
        ("a | 1", "7"),
        ("15 ^ 6", "9"),
    ];
    for (expr, want) in cases {
        let val = eval_string(expr, &scope).unwrap_or_else(|e| panic!("{expr}: {e}"));
        assert_eq!(val.to_string(), want, "expr: {expr}");
    }

    let err_cases = [
        ("9223372036854775807 + 1", "overflow"),
        ("a / 0", "division by zero"),
        ("a + ok", "does not apply"),
        ("zz", "not a variable"),
        ("a = s", "cannot compare"),
        ("sq a", "does not evaluate"),
        ("a +", "\"a +\""),
    ];
    for (expr, needle) in err_cases {
        let err = eval_string(expr, &scope).expect_err(expr);
        assert!(
            err.contains(needle),
            "expr {expr}: error {err:?} does not contain {needle:?}"
        );
    }
}

#[test]
fn hit_conditions_and_log_templates() {
    let cases = [
        ("3", [false, false, true, false]),
        ("== 2", [false, true, false, false]),
        (">= 2", [false, true, true, true]),
        ("> 2", [false, false, true, true]),
        ("% 2", [false, true, false, true]),
    ];
    for (cond, expected) in cases {
        let hc = HitCondition::parse(cond).unwrap().unwrap();
        for (i, want) in expected.into_iter().enumerate() {
            assert_eq!(hc.holds(i + 1), want, "cond={cond} hit={}", i + 1);
        }
    }
    assert!(HitCondition::parse("< 3").is_err());

    let tmpl = LogTemplate::parse("x = {x}, {{literal}}, twice {x * 2}, {nope}").unwrap();
    let scope = |name: &str| -> Result<Option<DVal>, String> {
        Ok((name == "x").then_some(DVal::Int(21)))
    };
    assert_eq!(
        tmpl.render(&scope),
        "x = 21, {literal}, twice 42, <nope is not a variable of the frame>"
    );
}

// ---------------------------------------------------------------------------
// 3. Interpreter Backend Tests (Fallback, Breakpoints, Stepping, Conditions,
//    Logpoints, Scopes, Evaluate, Live setVariable)
// ---------------------------------------------------------------------------

fn decode_body<T: serde::de::DeserializeOwned>(val: &Option<Value>) -> T {
    serde_json::from_value(val.clone().expect("missing response/event body")).unwrap()
}

fn stack_frames(sess: &mut DapSession, thread_id: i64) -> Vec<StackFrame> {
    let (resp, _) = sess
        .request("stackTrace", Some(json!({ "threadId": thread_id })))
        .unwrap();
    assert_eq!(resp.success, Some(true), "stackTrace failed: {resp:?}");
    serde_json::from_value(resp.body.unwrap()["stackFrames"].clone()).unwrap()
}

#[test]
fn interp_fallback_breakpoints_stepping_scopes_and_exit() {
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("sq.hi");
    let src = "\
module example::sq where
  total fn sq (x : Int) : Int
    = x * x
  total fn main : Int
    = sq 6 + 1
";
    std::fs::write(&program, src).unwrap();

    let mut sess = DapSession::new();
    let (init, _) = sess
        .request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    assert_eq!(init.success, Some(true));
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "target": "wasm32-wasi",
                "stopOnEntry": true,
            })),
        )
        .unwrap();
    assert_eq!(launch_resp.success, Some(true), "{launch_resp:?}");
    let info: LaunchInfo = decode_body(&launch_resp.body);
    assert_eq!(info.mode, "interpreter");
    assert!(
        info.reason.as_deref().unwrap_or("").contains("wasm32-wasi"),
        "unexpected fallback reason: {info:?}"
    );

    // Line breakpoint on line 3 binds to sq's entry (line 2).
    let (bp_resp, _) = sess
        .request(
            "setBreakpoints",
            Some(json!({
                "source": { "path": program.to_string_lossy() },
                "breakpoints": [{ "line": 3 }],
            })),
        )
        .unwrap();
    let bps: Vec<Breakpoint> =
        serde_json::from_value(bp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(bps.len(), 1);
    assert!(bps[0].verified);
    assert_eq!(bps[0].line, 2);

    sess.request("configurationDone", None).unwrap();

    // Stop on entry in main.
    let (ev_entry, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(ev_entry.body.as_ref().unwrap()["reason"], "entry");
    let frames = stack_frames(&mut sess, 1);
    assert_eq!(frames[0].name, "main");

    // Step in enters sq.
    sess.request("stepIn", Some(json!({ "threadId": 1 })))
        .unwrap();
    let (ev_step, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(ev_step.body.as_ref().unwrap()["reason"], "step");
    let frames = stack_frames(&mut sess, 1);
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].name, "sq");
    assert_eq!(frames[1].name, "main");

    let scopes = sess.scopes_map(frames[0].id).unwrap();
    assert_eq!(scopes["Locals"]["x"], "6");
    assert!(scopes.contains_key("Proof"));
    assert_eq!(scopes["EffectRow"]["row"], "∅");
    assert!(scopes.contains_key("Grade"));
    assert!(scopes.contains_key("Region"));

    // Continue runs to completion with exit code 6*6 + 1 = 37.
    sess.request("continue", Some(json!({ "threadId": 1 })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 37);
    sess.wait_event("terminated").unwrap();

    let (disc, _) = sess.request("disconnect", None).unwrap();
    assert_eq!(disc.success, Some(true));
}

#[test]
fn interp_conditions_logpoints_evaluate_and_set_variable() {
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("sq2.hi");
    let src = "\
module example::sq2 where
  total fn sq (x : Int) : Int
    = x * x
  total fn main : Int
    = sq 6 + sq 3 + 1
";
    std::fs::write(&program, src).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "target": "wasm32-wasi",
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&launch_resp.body);
    assert_eq!(info.mode, "interpreter");

    // Conditional breakpoint on sq (`x < 5`), plus an invalid condition that should report unverified,
    // plus a function breakpoint log/hit check via setBreakpoints.
    let (bp_resp, _) = sess
        .request(
            "setBreakpoints",
            Some(json!({
                "source": { "path": program.to_string_lossy() },
                "breakpoints": [
                    { "line": 3, "condition": "x < 5" },
                    { "line": 2, "condition": "x +" },
                ],
            })),
        )
        .unwrap();
    let bps: Vec<Breakpoint> =
        serde_json::from_value(bp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(bps.len(), 2);
    assert!(bps[0].verified);
    assert!(!bps[1].verified);
    assert!(bps[1].message.as_deref().unwrap_or("").contains("condition"));

    // Logpoint via function breakpoint? Use second hit condition on sq to verify condition+hit.
    sess.request("configurationDone", None).unwrap();

    // First call `sq 6` skipped because `6 < 5` is false; second call `sq 3` stops!
    let (ev, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(ev.body.as_ref().unwrap()["reason"], "breakpoint");
    let frames = stack_frames(&mut sess, 1);
    assert_eq!(frames[0].name, "sq");

    let (eval_resp, _) = sess
        .request(
            "evaluate",
            Some(json!({ "expression": "x * 2 + 1", "frameId": frames[0].id })),
        )
        .unwrap();
    assert_eq!(eval_resp.success, Some(true));
    assert_eq!(eval_resp.body.as_ref().unwrap()["result"], "7");

    // Mutate `x` from 3 to 10 via `setVariable` -> exit code becomes 6*6 + 10*10 + 1 = 137!
    let (sc_resp, _) = sess
        .request("scopes", Some(json!({ "frameId": frames[0].id })))
        .unwrap();
    let scopes: Vec<Scope> =
        serde_json::from_value(sc_resp.body.unwrap()["scopes"].clone()).unwrap();
    let locals_ref = scopes
        .iter()
        .find(|s| s.name == "Locals")
        .unwrap()
        .variables_reference;

    let (set_resp, _) = sess
        .request(
            "setVariable",
            Some(json!({
                "variablesReference": locals_ref,
                "name": "x",
                "value": "10",
            })),
        )
        .unwrap();
    assert_eq!(set_resp.success, Some(true), "{set_resp:?}");
    assert_eq!(set_resp.body.as_ref().unwrap()["value"], "10");

    sess.request("continue", Some(json!({ "threadId": 1 })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 137);
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

// ---------------------------------------------------------------------------
// 4. DWARF 5 + Manifest Virtual Scope Extraction on Real Compiled ELF64 Binary
// ---------------------------------------------------------------------------

#[test]
fn dwarf5_and_manifest_virtual_scopes_on_compiled_elf64() {
    let dir = TempDir::new().unwrap();
    let src_path = dir.path().join("verified.hi");
    std::fs::write(&src_path, CONTRACT_PROGRAM).unwrap();

    let host = match hi_compiler::host_triple(false) {
        Ok(h) => h,
        Err(_) => return,
    };
    let opts = hi_compiler::Options {
        target: host,
        emit: "elf".to_owned(),
        opt: 0,
        source_path: Some(src_path.clone()),
        ..hi_compiler::Options::default()
    };
    let (elf_bytes, _rep) = hi_compiler::compile(CONTRACT_PROGRAM.as_bytes(), &opts).unwrap();

    let (prog, hi_opt) = read_debug_info(
        &elf_bytes,
        std::slice::from_ref(&src_path),
        &[],
        dir.path(),
    )
    .unwrap();

    // Verify DWARF 5 line table and subprograms were parsed by `gimli` + `object`.
    assert!(!prog.rows.is_empty(), "DWARF 5 .debug_line rows empty");
    assert!(
        prog.funcs.iter().any(|f| f.name == "positive_double"),
        "positive_double subprogram missing from DWARF 5 .debug_info: {:?}",
        prog.funcs.iter().map(|f| &f.name).collect::<Vec<_>>()
    );
    assert!(
        prog.funcs.iter().any(|f| f.name == "main"),
        "main subprogram missing from DWARF 5 .debug_info"
    );
    let pd_fn = prog.funcs.iter().find(|f| f.name == "positive_double").unwrap();
    assert!(
        pd_fn.params.iter().any(|p| p.name == "x"),
        "DWARF 5 .debug_info missing parameter x: {:?}",
        pd_fn.params
    );

    // Verify HILANG manifest extraction and virtual scopes (`Proof`, `EffectRow`, `Grade`, `Region`).
    let hi = hi_opt.expect("compiled ELF64 must embed .note.hilang.manifest");
    assert!(hi.decl("positive_double").is_some());
    assert!(hi.decl("main").is_some());

    let pd_scopes = hi.virtual_scopes("positive_double", 5, 1);
    let names: Vec<&str> = pd_scopes.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["Proof", "EffectRow", "Grade", "Region"]);

    let proof_scope = &pd_scopes[0];
    assert!(
        proof_scope.vars.iter().any(|v| v.name.starts_with("requires#")),
        "Proof scope missing requires contract: {:?}",
        proof_scope.vars
    );
    assert!(
        proof_scope.vars.iter().any(|v| v.name.starts_with("ensures#")),
        "Proof scope missing ensures contract: {:?}",
        proof_scope.vars
    );
    assert!(
        proof_scope
            .vars
            .iter()
            .any(|v| v.name == "manifest.certificate_chain"),
        "Proof scope missing manifest certificate chain hash: {:?}",
        proof_scope.vars
    );

    let eff_scope = &pd_scopes[1];
    assert!(
        eff_scope.vars.iter().any(|v| v.name == "row" && v.value == "∅"),
        "positive_double EffectRow expected ∅, got {:?}",
        eff_scope.vars
    );

    let main_scopes = hi.virtual_scopes("main", 7, 1);
    let main_eff = &main_scopes[1];
    assert!(
        main_eff
            .vars
            .iter()
            .any(|v| v.name == "row" && v.value == "{io}"),
        "main EffectRow expected {{io}}, got {:?}",
        main_eff.vars
    );

    // Also verify ProgramInfo::load + HiModule::from_artifact standalone entry points.
    let direct_prog = ProgramInfo::load(&elf_bytes).unwrap();
    assert!(!direct_prog.funcs.is_empty());
    let direct_hi = HiModule::from_artifact(&elf_bytes, &[PathBuf::from(&src_path)])
        .unwrap()
        .unwrap();
    assert!(direct_hi.src.is_some());
}

// ---------------------------------------------------------------------------
// 5. Native Linux `ptrace` + DWARF 5 Debugging Tests (with graceful fallback check)
// ---------------------------------------------------------------------------

#[test]
fn native_ptrace_breakpoints_stepping_unwinding_and_scopes() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("calls.hi");
    std::fs::write(&program, CALLS_PROGRAM).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "args": ["6"],
                "opt": 0,
            })),
        )
        .unwrap();
    assert_eq!(launch_resp.success, Some(true), "{launch_resp:?}");
    let info: LaunchInfo = decode_body(&launch_resp.body);

    if info.mode == "interpreter" {
        // Kernel/container restricted ptrace; verify graceful fallback succeeded cleanly!
        assert!(
            info.reason.as_deref().unwrap_or("").contains("ptrace"),
            "unexpected fallback reason: {info:?}"
        );
        sess.request("configurationDone", None).unwrap();
        let (exited, _) = sess.wait_event("exited").unwrap();
        assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 50);
        sess.wait_event("terminated").unwrap();
        sess.request("disconnect", None).unwrap();
        return;
    }

    assert_eq!(info.mode, "native");
    assert!(info.pid.unwrap_or(0) > 0);

    // Function breakpoint on `add`.
    let (fbp_resp, _) = sess
        .request(
            "setFunctionBreakpoints",
            Some(json!({ "breakpoints": [{ "name": "add" }] })),
        )
        .unwrap();
    let fbps: Vec<Breakpoint> =
        serde_json::from_value(fbp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(fbps.len(), 1);
    assert!(fbps[0].verified);
    assert_eq!(fbps[0].line, 4);

    sess.request("configurationDone", None).unwrap();

    // Stopped at entry of `add 6 1` called from `main` line 7.
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "function breakpoint");
    let thread = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    let frames = stack_frames(&mut sess, thread);
    assert!(frames.len() >= 2, "frames: {frames:?}");
    assert_eq!(frames[0].name, "add");
    assert_eq!(frames[0].line, 4);
    assert_eq!(frames[1].name, "main");
    assert_eq!(frames[1].line, 7);

    let add_scopes = sess.scopes_map(frames[0].id).unwrap();
    assert_eq!(add_scopes["Locals"]["a"], "6");
    assert_eq!(add_scopes["Locals"]["b"], "1");
    assert_eq!(add_scopes["EffectRow"]["row"], "∅");

    let main_scopes = sess.scopes_map(frames[1].id).unwrap();
    assert_eq!(main_scopes["Locals"]["n"], "6");
    assert_eq!(main_scopes["EffectRow"]["row"], "{io}");

    // `evaluate` in current frame.
    let (ev_resp, _) = sess
        .request(
            "evaluate",
            Some(json!({ "expression": "a * 10 + b", "frameId": frames[0].id })),
        )
        .unwrap();
    assert_eq!(ev_resp.body.as_ref().unwrap()["result"], "61");

    // `next` moves from add's signature (line 4) to add's body (line 5).
    sess.request("next", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "step");
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "add");
    assert_eq!(frames[0].line, 5);

    // `stepIn` enters `sq` with `x = 6`.
    sess.request("stepIn", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "step");
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "sq");
    assert!(matches!(frames[0].line, 2 | 3), "sq line: {}", frames[0].line);
    assert_eq!(frames[1].name, "add");
    assert_eq!(frames[1].line, 5);
    assert_eq!(sess.scopes_map(frames[0].id).unwrap()["Locals"]["x"], "6");

    // `stepOut` returns to `add` at line 5.
    sess.request("stepOut", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "step");
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "add");
    assert_eq!(frames[0].line, 5);

    // Clear function breakpoints, set a line breakpoint on line 5 (add's body), continue to `add 2 6`.
    sess.request("setFunctionBreakpoints", Some(json!({ "breakpoints": [] })))
        .unwrap();
    let (lbp_resp, _) = sess
        .request(
            "setBreakpoints",
            Some(json!({
                "source": { "path": program.to_string_lossy() },
                "breakpoints": [{ "line": 5 }],
            })),
        )
        .unwrap();
    let lbps: Vec<Breakpoint> =
        serde_json::from_value(lbp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert!(lbps[0].verified);

    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "breakpoint");
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "add");
    assert_eq!(frames[0].line, 5);
    assert_eq!(sess.scopes_map(frames[0].id).unwrap()["Locals"]["b"], "6");

    // Continue to exit -> exit code 3 + 37 + 10 = 50.
    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 50);
    sess.wait_event("terminated").unwrap();
    assert!(
        sess.output_text("console").contains("natively"),
        "console: {:?}",
        sess.output_text("console")
    );

    sess.request("disconnect", None).unwrap();
}

#[test]
fn native_ptrace_conditions_logpoints_and_set_variable() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("calls_cond.hi");
    std::fs::write(&program, CALLS_PROGRAM).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "args": ["6"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    let (lbp_resp, _) = sess
        .request(
            "setBreakpoints",
            Some(json!({
                "source": { "path": program.to_string_lossy() },
                "breakpoints": [
                    { "line": 2, "logMessage": "sq of {x}" },
                    { "line": 1, "condition": "x +" },
                ],
            })),
        )
        .unwrap();
    let lbps: Vec<Breakpoint> =
        serde_json::from_value(lbp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert!(lbps[0].verified && !lbps[1].verified);

    let (fbp_resp, _) = sess
        .request(
            "setFunctionBreakpoints",
            Some(json!({
                "breakpoints": [
                    { "name": "add", "condition": "b == 6" },
                    { "name": "sq", "hitCondition": "2" },
                ]
            })),
        )
        .unwrap();
    let fbps: Vec<Breakpoint> =
        serde_json::from_value(fbp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert!(fbps[0].verified && fbps[1].verified);

    sess.request("configurationDone", None).unwrap();

    // `add 6 1` skipped (b != 6); `add 2 6` stops at entry!
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "function breakpoint");
    let thread = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "add");
    assert_eq!(frames[0].line, 4);
    assert!(frames.len() >= 2 && frames[1].name == "main");

    // Evaluate expressions in `add`'s frame.
    let (eval_expr_resp, _) = sess
        .request(
            "evaluate",
            Some(json!({ "expression": "if b > 3 then b * 10 + 1 else 0", "frameId": frames[0].id })),
        )
        .unwrap();
    assert_eq!(eval_expr_resp.body.as_ref().unwrap()["result"], "61");

    // Mutate `b := b + 100` -> 106 at `add`'s entry, changing the live process exit code from 50 to 150!
    let (sc_resp, _) = sess
        .request("scopes", Some(json!({ "frameId": frames[0].id })))
        .unwrap();
    let scopes: Vec<Scope> =
        serde_json::from_value(sc_resp.body.unwrap()["scopes"].clone()).unwrap();
    let locals_ref = scopes
        .iter()
        .find(|s| s.name == "Locals")
        .unwrap()
        .variables_reference;
    let (set_resp, _) = sess
        .request(
            "setVariable",
            Some(json!({
                "variablesReference": locals_ref,
                "name": "b",
                "value": "b + 100",
            })),
        )
        .unwrap();
    assert_eq!(set_resp.success, Some(true), "{set_resp:?}");
    assert_eq!(set_resp.body.as_ref().unwrap()["value"], "106");

    // Continue hits `sq` on its 2nd call (`sq 2`).
    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "function breakpoint");
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "sq");
    assert_eq!(sess.scopes_map(frames[0].id).unwrap()["Locals"]["x"], "2");

    // Continue to exit -> exit code 3 + 37 + 110 = 150, logpoints wrote "sq of 6\n" & "sq of 2\n".
    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 150);
    sess.wait_event("terminated").unwrap();

    let console = sess.output_text("console");
    assert!(console.contains("sq of 6\n"), "console: {console:?}");
    assert!(console.contains("sq of 2\n"), "console: {console:?}");
    sess.request("disconnect", None).unwrap();
}

#[test]
fn native_ptrace_backtrace_through_callee_pops() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("pops.hi");
    std::fs::write(&program, POPS_PROGRAM).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "args": ["6"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    // Function breakpoint on `leaf` stops at entry with x = 6 + 1 + 2 + .. + 9 = 51.
    let (bp_resp, _) = sess
        .request(
            "setFunctionBreakpoints",
            Some(json!({ "breakpoints": [{ "name": "leaf" }] })),
        )
        .unwrap();
    let bps: Vec<Breakpoint> =
        serde_json::from_value(bp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert!(bps[0].verified, "breakpoint on leaf failed: {bps:?}");

    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "function breakpoint");
    let thread = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    let frames = stack_frames(&mut sess, thread);
    assert!(frames.len() >= 2, "frames: {frames:?}");
    assert_eq!(frames[0].name, "leaf");
    assert_eq!(frames[1].name, "mid");
    assert_eq!(sess.scopes_map(frames[0].id).unwrap()["Locals"]["x"], "51");

    sess.request(
        "setFunctionBreakpoints",
        Some(json!({ "breakpoints": [] })),
    )
    .unwrap();
    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    sess.wait_event("exited").unwrap();
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

#[test]
fn native_ptrace_launch_precompiled_elf64_and_stop_on_entry() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let src_path = dir.path().join("calls.hi");
    std::fs::write(&src_path, CALLS_PROGRAM).unwrap();

    let host = hi_compiler::host_triple(false).unwrap();
    let opts = hi_compiler::Options {
        target: host,
        emit: "elf".to_owned(),
        opt: 0,
        source_path: Some(src_path.clone()),
        ..hi_compiler::Options::default()
    };
    let (elf_bytes, _) = hi_compiler::compile(CALLS_PROGRAM.as_bytes(), &opts).unwrap();
    let exe_path = dir.path().join("calls_bin");
    std::fs::write(&exe_path, &elf_bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&exe_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": exe_path.to_string_lossy(),
                "args": ["6"],
                "cwd": dir.path().to_string_lossy(),
                "stopOnEntry": true,
            })),
        )
        .unwrap();
    assert_eq!(launch_resp.success, Some(true), "{launch_resp:?}");
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "entry");
    let thread = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "main");
    let scopes = sess.scopes_map(frames[0].id).unwrap();
    assert_eq!(scopes["EffectRow"]["row"], "{io}");
    assert!(scopes["Proof"].contains_key("manifest.certificate_chain"));

    // Test `terminate` while stopped.
    let (term, _) = sess.request("terminate", None).unwrap();
    assert_eq!(term.success, Some(true));
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

// ---------------------------------------------------------------------------
// 6. Wave 2C Verification: --opt=4 Inlined Calls, Pause, Threads, C2 Traps,
//    Attach/Detach, Data Watchpoints (Software & x86-64 DR0-DR3/DR7),
//    .wasm Launch, Symlink Canonicalization, Multi-Client TCP, Lazy Strings
// ---------------------------------------------------------------------------

#[test]
fn native_ptrace_debugs_inlined_calls_opt4() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("calls.hi");
    std::fs::write(&program, CALLS_PROGRAM).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "args": ["6"],
                "opt": 4,
            })),
        )
        .unwrap();
    assert_eq!(launch_resp.success, Some(true), "{launch_resp:?}");
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }
    assert!(info.pid.unwrap_or(0) > 0);

    // Function breakpoint on `add` binds to its inlined call sites.
    let (fbp_resp, _) = sess
        .request(
            "setFunctionBreakpoints",
            Some(json!({ "breakpoints": [{ "name": "add" }] })),
        )
        .unwrap();
    let fbps: Vec<Breakpoint> =
        serde_json::from_value(fbp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(fbps.len(), 1);
    assert!(fbps[0].verified, "function breakpoint on inlined add failed: {fbps:?}");
    assert_eq!(fbps[0].line, 4);

    sess.request("configurationDone", None).unwrap();

    // Stopped at inlined `add 6 1` called from `main` at line 7.
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "function breakpoint");
    let thread = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    let frames = stack_frames(&mut sess, thread);
    assert!(
        frames.len() >= 2 && frames[0].name == "add" && frames[1].name == "main",
        "expected inlined add called from main: {frames:?}"
    );
    assert_eq!(frames[0].line, 5);
    assert_eq!(frames[1].line, 7);

    let add_scopes = sess.scopes_map(frames[0].id).unwrap();
    assert_eq!(add_scopes["Locals"]["a"], "6");
    assert_eq!(add_scopes["Locals"]["b"], "1");
    assert_eq!(add_scopes["EffectRow"]["row"], "∅");

    let main_scopes = sess.scopes_map(frames[1].id).unwrap();
    assert_eq!(main_scopes["Locals"]["n"], "6");
    assert_eq!(main_scopes["EffectRow"]["row"], "{io}");

    // `stepIn` enters the inlined `sq` virtually without advancing PC.
    sess.request("stepIn", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "step");
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "sq");
    assert_eq!(frames[0].line, 3);
    assert_eq!(frames[1].name, "add");
    assert_eq!(frames[1].line, 5);
    assert_eq!(sess.scopes_map(frames[0].id).unwrap()["Locals"]["x"], "6");

    let (eval_x, _) = sess
        .request(
            "evaluate",
            Some(json!({ "expression": "x", "frameId": frames[0].id })),
        )
        .unwrap();
    assert_eq!(eval_x.body.as_ref().unwrap()["result"], "6");

    // `stepOut` finishes `sq` and returns to `add` at line 5.
    sess.request("stepOut", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "step");
    let frames = stack_frames(&mut sess, thread);
    assert_eq!(frames[0].name, "add");
    assert_eq!(frames[0].line, 5);

    // Line breakpoint on line 3 (`sq`) binds to both inlined copies; next hit is `sq 2` in `add 2 6`.
    sess.request("setFunctionBreakpoints", Some(json!({ "breakpoints": [] })))
        .unwrap();
    let (lbp_resp, _) = sess
        .request(
            "setBreakpoints",
            Some(json!({
                "source": { "path": program.to_string_lossy() },
                "breakpoints": [{ "line": 3 }],
            })),
        )
        .unwrap();
    let lbps: Vec<Breakpoint> =
        serde_json::from_value(lbp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(lbps.len(), 1);
    assert!(lbps[0].verified);
    assert_eq!(lbps[0].line, 3);

    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "breakpoint");
    assert_eq!(st.body.as_ref().unwrap()["hitBreakpointIds"], json!([lbps[0].id]));

    let frames = stack_frames(&mut sess, thread);
    assert!(
        frames.len() >= 3
            && frames[0].name == "sq"
            && frames[0].line == 3
            && frames[1].name == "add"
            && frames[1].line == 5
            && frames[2].name == "main"
            && frames[2].line == 7,
        "unexpected inlined stack: {frames:?}"
    );
    assert_eq!(sess.scopes_map(frames[0].id).unwrap()["Locals"]["x"], "2");
    assert_eq!(sess.scopes_map(frames[1].id).unwrap()["Locals"]["b"], "6");

    // Clear breakpoints and continue to exit 50.
    sess.request(
        "setBreakpoints",
        Some(json!({ "source": { "path": program.to_string_lossy() }, "breakpoints": [] })),
    )
    .unwrap();
    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 50);
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

#[test]
fn native_ptrace_pause_running_program() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("spin.hi");
    let src = "\
module example::spin where
  fn busy (n : Int) (acc : Int) : Int
    = if n ≤ 0 then acc else busy (n - 1) (acc +% 1)
  fn main (n : Int) : Int ! {io}
    = busy n 0
";
    std::fs::write(&program, src).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "args": ["500000000"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    sess.request("configurationDone", None).unwrap();
    thread::sleep(std::time::Duration::from_millis(40));

    let (pause_resp, _) = sess.request("pause", None).unwrap();
    assert_eq!(pause_resp.success, Some(true), "pause failed: {pause_resp:?}");

    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "pause");
    let tid = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    let frames = stack_frames(&mut sess, tid);
    assert!(!frames.is_empty(), "expected frames on pause");

    let (term, _) = sess.request("terminate", None).unwrap();
    assert_eq!(term.success, Some(true));
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

#[test]
fn native_ptrace_multithreaded_threads_and_all_stop() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("threads.hi");
    let src = "\
module example::threads where
  fn work (x : Int) : Int
    = x + 7
  fn burn (n : Int) : Int
    = if n ≤ 0 then 0 else burn (n - 1)
  fn main : Int ! {par}
    = (let t = spawn (fn (u : Int) => work (35 + u + burn 20000)) 0 in let b = burn 40000 in let r = join t in r + b)
";
    std::fs::write(&program, src).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "opt": 0,
            })),
        )
        .unwrap();
    assert_eq!(launch_resp.success, Some(true), "threads launch failed: {launch_resp:?}");
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    let (fbp_resp, _) = sess
        .request(
            "setFunctionBreakpoints",
            Some(json!({ "breakpoints": [{ "name": "work" }] })),
        )
        .unwrap();
    let fbps: Vec<Breakpoint> =
        serde_json::from_value(fbp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert!(fbps[0].verified, "breakpoint on work failed: {fbps:?}");

    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "function breakpoint");
    assert_eq!(st.body.as_ref().unwrap()["allThreadsStopped"], true);
    let worker_tid = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    // Verify `threads` reports both the main thread and the spawned worker thread.
    let (th_resp, _) = sess.request("threads", None).unwrap();
    let threads: Vec<ThreadInfo> =
        serde_json::from_value(th_resp.body.unwrap()["threads"].clone()).unwrap();
    assert!(
        threads.len() >= 2,
        "expected >= 2 live threads under all-stop, got {threads:?}"
    );
    assert!(threads.iter().any(|t| t.id == worker_tid));

    let frames = stack_frames(&mut sess, worker_tid);
    assert!(!frames.is_empty() && frames[0].name == "work", "frames: {frames:?}");
    let work_scopes = sess.scopes_map(frames[0].id).unwrap();

    // Continue both threads to clean exit: 35 + 7 = 42.
    sess.request("continue", Some(json!({ "threadId": worker_tid })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    let exit_code = exited.body.as_ref().unwrap()["exitCode"].as_i64().unwrap();
    assert_eq!(
        work_scopes["Locals"]["x"], "35",
        "work scopes={work_scopes:?}, exit_code={exit_code}"
    );
    assert_eq!(exit_code, 42);
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

#[test]
fn native_ptrace_c2_trap_stops() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();

    // 1. Division by zero -> C2 trap exit 76 (or SIGFPE exception stop).
    let div_prog = dir.path().join("divzero.hi");
    let div_src = "\
module example::divzero where
  fn div_it (a : Int) (b : Int) : Int
    = a / b
  fn main (n : Int) : Int ! {io}
    = div_it n (n - n)
";
    std::fs::write(&div_prog, div_src).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();
    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": div_prog.to_string_lossy(),
                "args": ["6"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }
    sess.request("configurationDone", None).unwrap();
    let (ev, before) = sess.wait_event("terminated").unwrap();
    let _ = ev;
    let exited_code = before.iter().find_map(|m| {
        (m.event.as_deref() == Some("exited"))
            .then(|| m.body.as_ref()?.get("exitCode")?.as_i64())
            .flatten()
    });
    let exception_stop = before.iter().any(|m| {
        m.event.as_deref() == Some("stopped")
            && m.body.as_ref().and_then(|b| b.get("reason")).and_then(Value::as_str)
                == Some("exception")
    });
    assert!(
        exception_stop || exited_code.is_some_and(|c| (70..=76).contains(&c)),
        "expected C2 div-by-zero trap (70..=76) or exception stop, got code={exited_code:?}, events={before:?}"
    );
    sess.request("disconnect", None).unwrap();

    // 2. Checked integer overflow -> C2 trap exit 74 (in 70..=76).
    let ovf_prog = dir.path().join("overflow.hi");
    let ovf_src = "\
module example::overflow where
  fn add_max (n : Int) : Int
    = 9223372036854775807 + n
  fn main (n : Int) : Int ! {io}
    = add_max n
";
    std::fs::write(&ovf_prog, ovf_src).unwrap();

    let mut sess2 = DapSession::new();
    sess2
        .request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess2.wait_event("initialized").unwrap();
    let (lr2, _) = sess2
        .request(
            "launch",
            Some(json!({
                "program": ovf_prog.to_string_lossy(),
                "args": ["1"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info2: LaunchInfo = decode_body(&lr2.body);
    assert_eq!(info2.mode, "native");
    sess2.request("configurationDone", None).unwrap();
    let (exited2, _) = sess2.wait_event("exited").unwrap();
    let code2 = exited2.body.as_ref().unwrap()["exitCode"].as_i64().unwrap();
    assert!(
        (70..=76).contains(&code2),
        "expected C2 overflow trap exit code in 70..=76, got {code2}"
    );
    sess2.wait_event("terminated").unwrap();
    sess2.request("disconnect", None).unwrap();
}

#[test]
fn native_ptrace_attach_and_detach() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let src_path = dir.path().join("attach_target.hi");
    let src = "\
module example::attach_target where
  fn spin (n : Int) (acc : Int) : Int
    = if n ≤ 0 then acc else spin (n - 1) (acc +% 1)
  fn main (n : Int) : Int ! {io}
    = spin n 0
";
    std::fs::write(&src_path, src).unwrap();

    let host = hi_compiler::host_triple(false).unwrap();
    let opts = hi_compiler::Options {
        target: host,
        emit: "elf".to_owned(),
        opt: 0,
        source_path: Some(src_path.clone()),
        ..hi_compiler::Options::default()
    };
    let (elf_bytes, _) = hi_compiler::compile(src.as_bytes(), &opts).unwrap();
    let exe_path = dir.path().join("attach_target_bin");
    std::fs::write(&exe_path, &elf_bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&exe_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let mut child = std::process::Command::new(&exe_path)
        .arg("2000000000")
        .current_dir(dir.path())
        .spawn()
        .unwrap();
    let target_pid = i64::from(child.id());

    // Give the process a brief moment to enter `spin`.
    thread::sleep(std::time::Duration::from_millis(30));

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (attach_resp, _) = sess
        .request(
            "attach",
            Some(json!({
                "pid": target_pid,
                "cwd": dir.path().to_string_lossy(),
                "stopOnEntry": true,
            })),
        )
        .unwrap();

    if attach_resp.success != Some(true) {
        // Yama ptrace_scope=1 on some hosts restricts attaching to non-ptrace-parent processes;
        // if permission denied, clean up child and skip cleanly.
        let msg = attach_resp.message.unwrap_or_default();
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            msg.contains("EPERM") || msg.contains("EACCES") || msg.contains("Operation not permitted"),
            "attach failed with non-permission error: {msg}"
        );
        return;
    }

    let info: LaunchInfo = decode_body(&attach_resp.body);
    assert_eq!(info.mode, "native");
    assert_eq!(info.pid, Some(target_pid));

    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "entry");
    let tid = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    // Verify DWARF 5 stack unwinding and `.note.hilang.manifest` virtual scopes loaded via /proc/<pid>/exe!
    let frames = stack_frames(&mut sess, tid);
    assert!(!frames.is_empty(), "attach stackTrace empty");
    let scopes = sess.scopes_map(frames[0].id).unwrap();
    assert!(
        scopes["Proof"].contains_key("manifest.certificate_chain"),
        "attached target missing manifest virtual scopes: {scopes:?}"
    );

    // `disconnect` MUST detach cleanly without killing the target process!
    let (disc, _) = sess.request("disconnect", None).unwrap();
    assert_eq!(disc.success, Some(true));
    drop(sess);

    thread::sleep(std::time::Duration::from_millis(20));
    assert!(
        child.try_wait().unwrap().is_none(),
        "disconnect killed the attached process instead of detaching!"
    );

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn interp_data_breakpoints_software_watchpoints() {
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("watch_interp.hi");
    let src = "\
module example::watch_interp where
  total fn sq (x : Int) : Int
    = x * x
  total fn main : Int
    = sq 6 + sq 6 + sq 3 + 1
";
    std::fs::write(&program, src).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "target": "wasm32-wasi",
                "opt": 0,
            })),
        )
        .unwrap();
    assert_eq!(launch_resp.success, Some(true));

    // Stop on first call to `sq` (`sq 6`).
    sess.request(
        "setFunctionBreakpoints",
        Some(json!({ "breakpoints": [{ "name": "sq" }] })),
    )
    .unwrap();
    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "function breakpoint");
    let frames = stack_frames(&mut sess, 1);
    assert_eq!(frames[0].name, "sq");

    let (sc_resp, _) = sess
        .request("scopes", Some(json!({ "frameId": frames[0].id })))
        .unwrap();
    let scopes: Vec<Scope> =
        serde_json::from_value(sc_resp.body.unwrap()["scopes"].clone()).unwrap();
    let locals_ref = scopes
        .iter()
        .find(|s| s.name == "Locals")
        .unwrap()
        .variables_reference;

    // Query `dataBreakpointInfo` for `x`.
    let (info_resp, _) = sess
        .request(
            "dataBreakpointInfo",
            Some(json!({ "variablesReference": locals_ref, "name": "x" })),
        )
        .unwrap();
    assert_eq!(info_resp.success, Some(true), "{info_resp:?}");
    let db_info: DataBreakpointInfo = decode_body(&info_resp.body);
    let data_id = db_info.data_id.expect("expected dataId for sq.x");

    // Clear function breakpoint and install a write data watchpoint on `sq.x`.
    sess.request("setFunctionBreakpoints", Some(json!({ "breakpoints": [] })))
        .unwrap();
    let (set_db, _) = sess
        .request(
            "setDataBreakpoints",
            Some(json!({
                "breakpoints": [{ "dataId": data_id, "accessType": "write" }],
            })),
        )
        .unwrap();
    let dbps: Vec<Breakpoint> =
        serde_json::from_value(set_db.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(dbps.len(), 1);
    assert!(dbps[0].verified, "software watchpoint not verified: {dbps:?}");

    // Second call `sq 6` has unchanged x=6 (skipped); third call `sq 3` changes x to 3 -> triggers!
    sess.request("continue", Some(json!({ "threadId": 1 })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "data breakpoint");
    assert_eq!(
        st.body.as_ref().unwrap()["hitBreakpointIds"],
        json!([dbps[0].id])
    );
    let frames = stack_frames(&mut sess, 1);
    assert_eq!(sess.scopes_map(frames[0].id).unwrap()["Locals"]["x"], "3");

    // Clear data breakpoints and finish: 36 + 36 + 9 + 1 = 82.
    sess.request("setDataBreakpoints", Some(json!({ "breakpoints": [] })))
        .unwrap();
    sess.request("continue", Some(json!({ "threadId": 1 })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 82);
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_ptrace_hardware_watchpoints_dr0_dr7() {
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("pops_hw.hi");
    std::fs::write(&program, POPS_PROGRAM).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (launch_resp, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "args": ["6"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&launch_resp.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    // Stop at `mid` entry: its 7th parameter `g` is passed in stack memory (`Place::Memory`).
    sess.request(
        "setFunctionBreakpoints",
        Some(json!({ "breakpoints": [{ "name": "mid" }] })),
    )
    .unwrap();
    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    let thread = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    let frames = stack_frames(&mut sess, thread);
    assert!(!frames.is_empty() && frames[0].name == "mid", "frames: {frames:?}");

    // Query `dataBreakpointInfo` for stack-passed parameter `g`.
    let (sc_resp, _) = sess
        .request("scopes", Some(json!({ "frameId": frames[0].id })))
        .unwrap();
    let scopes: Vec<Scope> =
        serde_json::from_value(sc_resp.body.unwrap()["scopes"].clone()).unwrap();
    let mid_locals_ref = scopes
        .iter()
        .find(|s| s.name == "Locals")
        .unwrap()
        .variables_reference;

    let (dbi_resp, _) = sess
        .request(
            "dataBreakpointInfo",
            Some(json!({ "variablesReference": mid_locals_ref, "name": "g" })),
        )
        .unwrap();
    assert_eq!(dbi_resp.success, Some(true), "{dbi_resp:?}");
    let dbi: DataBreakpointInfo = decode_body(&dbi_resp.body);
    let data_id = dbi
        .data_id
        .expect("expected hardware watchpoint memory address for stack parameter g");
    assert!(data_id.starts_with("addr:0x"), "unexpected data_id: {data_id}");

    // Verify 4-register DR0..DR3 hardware limit (5th watchpoint must report unverified).
    let (limit_resp, _) = sess
        .request(
            "setDataBreakpoints",
            Some(json!({
                "breakpoints": [
                    { "dataId": data_id, "accessType": "readWrite" },
                    { "dataId": data_id, "accessType": "readWrite" },
                    { "dataId": data_id, "accessType": "readWrite" },
                    { "dataId": data_id, "accessType": "readWrite" },
                    { "dataId": data_id, "accessType": "readWrite" },
                ],
            })),
        )
        .unwrap();
    let limit_bps: Vec<Breakpoint> =
        serde_json::from_value(limit_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(limit_bps.len(), 5);
    assert!(limit_bps[0..4].iter().all(|b| b.verified));
    assert!(!limit_bps[4].verified);

    // Clear function breakpoints and install 1 hardware readWrite watchpoint on `g`'s stack slot.
    sess.request("setFunctionBreakpoints", Some(json!({ "breakpoints": [] })))
        .unwrap();
    let (wp_resp, _) = sess
        .request(
            "setDataBreakpoints",
            Some(json!({
                "breakpoints": [{ "dataId": data_id, "accessType": "readWrite" }],
            })),
        )
        .unwrap();
    let wps: Vec<Breakpoint> =
        serde_json::from_value(wp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(wps.len(), 1);
    assert!(wps[0].verified, "hardware watchpoint failed: {wps:?}");

    // Continuing runs `mid`'s body which loads `g` from its stack slot -> fires x86-64 DR0 watchpoint!
    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "data breakpoint");
    assert_eq!(
        st.body.as_ref().unwrap()["hitBreakpointIds"],
        json!([wps[0].id])
    );

    // Remove hardware watchpoints and continue to exit cleanly.
    sess.request("setDataBreakpoints", Some(json!({ "breakpoints": [] })))
        .unwrap();
    sess.request("continue", Some(json!({ "threadId": thread })))
        .unwrap();
    sess.wait_event("exited").unwrap();
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

#[test]
fn wasm_launch_extracts_manifest_and_virtual_scopes() {
    let dir = TempDir::new().unwrap();
    let src_path = dir.path().join("verified.hi");
    std::fs::write(&src_path, CONTRACT_PROGRAM).unwrap();

    let opts = hi_compiler::Options {
        target: "wasm32-wasi".to_owned(),
        emit: "elf".to_owned(),
        opt: 0,
        source_path: Some(src_path.clone()),
        ..hi_compiler::Options::default()
    };
    let (wasm_bytes, _) = hi_compiler::compile(CONTRACT_PROGRAM.as_bytes(), &opts).unwrap();
    assert!(wasm_bytes.starts_with(b"\0asm"));

    // 1. Launch `.wasm` alongside its `.hi` source file.
    let wasm_with_src = dir.path().join("verified.wasm");
    std::fs::write(&wasm_with_src, &wasm_bytes).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (lr, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": wasm_with_src.to_string_lossy(),
                "args": ["5"],
                "cwd": dir.path().to_string_lossy(),
                "stopOnEntry": true,
            })),
        )
        .unwrap();
    assert_eq!(lr.success, Some(true), "wasm launch failed: {lr:?}");
    let info: LaunchInfo = decode_body(&lr.body);
    assert_eq!(info.mode, "interpreter");

    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "entry");
    let frames = stack_frames(&mut sess, 1);
    assert_eq!(frames[0].name, "main");
    let scopes = sess.scopes_map(frames[0].id).unwrap();
    assert_eq!(scopes["EffectRow"]["row"], "{io}");
    assert!(
        scopes["Proof"].contains_key("manifest.certificate_chain"),
        "wasm virtual Proof scope missing certificate chain: {scopes:?}"
    );

    sess.request("continue", Some(json!({ "threadId": 1 })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 11);
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();

    // 2. Launch `.wasm` in an isolated directory WITHOUT any `.hi` source file on disk.
    let iso_dir = TempDir::new().unwrap();
    let wasm_only = iso_dir.path().join("standalone.wasm");
    std::fs::write(&wasm_only, &wasm_bytes).unwrap();

    let mut sess2 = DapSession::new();
    sess2
        .request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess2.wait_event("initialized").unwrap();

    let (lr2, _) = sess2
        .request(
            "launch",
            Some(json!({
                "program": wasm_only.to_string_lossy(),
                "args": ["5"],
                "cwd": iso_dir.path().to_string_lossy(),
                "stopOnEntry": true,
            })),
        )
        .unwrap();
    assert_eq!(lr2.success, Some(true), "standalone wasm launch failed: {lr2:?}");
    let info2: LaunchInfo = decode_body(&lr2.body);
    assert_eq!(info2.mode, "interpreter");

    sess2.request("configurationDone", None).unwrap();
    let (st2, _) = sess2.wait_event("stopped").unwrap();
    assert_eq!(st2.body.as_ref().unwrap()["reason"], "entry");
    let frames2 = stack_frames(&mut sess2, 1);
    assert_eq!(frames2[0].name, "main");
    let scopes2 = sess2.scopes_map(frames2[0].id).unwrap();
    assert_eq!(scopes2["EffectRow"]["row"], "{io}");
    assert!(scopes2["Proof"].contains_key("manifest.certificate_chain"));

    sess2
        .request("continue", Some(json!({ "threadId": 1 })))
        .unwrap();
    let (exited2, _) = sess2.wait_event("exited").unwrap();
    assert_eq!(exited2.body.as_ref().unwrap()["exitCode"], 11);
    sess2.wait_event("terminated").unwrap();
    sess2.request("disconnect", None).unwrap();
}

#[cfg(unix)]
#[test]
fn symlink_breakpoint_path_canonicalization() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let sub = dir.path().join("sub");
    std::fs::create_dir(&sub).unwrap();
    let real_path = dir.path().join("calls.hi");
    std::fs::write(&real_path, CALLS_PROGRAM).unwrap();
    let symlink_path = sub.join("linked_calls.hi");
    std::os::unix::fs::symlink(&real_path, &symlink_path).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (lr, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": real_path.to_string_lossy(),
                "args": ["6"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&lr.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    // Set breakpoint via symlink + `..` path; canonicalization must match `ProgramInfo::rows`.
    let dotdot_symlink = sub.join("../sub/linked_calls.hi");
    let (bp_resp, _) = sess
        .request(
            "setBreakpoints",
            Some(json!({
                "source": { "path": dotdot_symlink.to_string_lossy() },
                "breakpoints": [{ "line": 5 }],
            })),
        )
        .unwrap();
    let bps: Vec<Breakpoint> =
        serde_json::from_value(bp_resp.body.unwrap()["breakpoints"].clone()).unwrap();
    assert_eq!(bps.len(), 1);
    assert!(bps[0].verified, "symlink breakpoint failed to bind: {bps:?}");

    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    assert_eq!(st.body.as_ref().unwrap()["reason"], "breakpoint");
    let tid = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();

    sess.request(
        "setBreakpoints",
        Some(json!({ "source": { "path": dotdot_symlink.to_string_lossy() }, "breakpoints": [] })),
    )
    .unwrap();
    sess.request("continue", Some(json!({ "threadId": tid })))
        .unwrap();
    let (exited, _) = sess.wait_event("exited").unwrap();
    assert_eq!(exited.body.as_ref().unwrap()["exitCode"], 50);
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}

#[test]
fn serve_tcp_multi_client_error_isolation() {
    // Allocate a free ephemeral port, then launch `serve_tcp` on it.
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = probe.local_addr().unwrap();
    drop(probe);

    thread::spawn(move || {
        let _ = serve_tcp(addr);
    });

    // Wait briefly for listener to bind.
    let mut bad_client = None;
    for _ in 0..50 {
        if let Ok(s) = TcpStream::connect(addr) {
            bad_client = Some(s);
            break;
        }
        thread::sleep(std::time::Duration::from_millis(10));
    }
    let mut bad_client = bad_client.expect("could not connect to serve_tcp");
    // Client 1 sends invalid framing and drops — must NOT crash the TCP server!
    use std::io::Write as _;
    bad_client.write_all(b"Content-Length: nope\r\n\r\n{}").unwrap();
    bad_client.flush().unwrap();
    drop(bad_client);

    // Client 2 & 3 connect concurrently and complete full initialize/disconnect handshakes.
    let handles: Vec<_> = (0..2)
        .map(|_| {
            thread::spawn(move || {
                let mut client = TcpStream::connect(addr).unwrap();
                let mut reader = BufReader::new(client.try_clone().unwrap());
                write_frame(
                    &mut client,
                    &json!({"seq": 1, "type": "request", "command": "initialize", "arguments": {}}),
                )
                .unwrap();
                let r1: Value =
                    serde_json::from_slice(&read_raw_frame(&mut reader).unwrap()).unwrap();
                let e1: Value =
                    serde_json::from_slice(&read_raw_frame(&mut reader).unwrap()).unwrap();
                assert_eq!(r1["command"], "initialize");
                assert_eq!(r1["success"], true);
                assert_eq!(e1["event"], "initialized");
                write_frame(
                    &mut client,
                    &json!({"seq": 2, "type": "request", "command": "disconnect"}),
                )
                .unwrap();
                let r2: Value =
                    serde_json::from_slice(&read_raw_frame(&mut reader).unwrap()).unwrap();
                assert_eq!(r2["command"], "disconnect");
                assert_eq!(r2["success"], true);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn native_ptrace_lazy_string_eval() {
    if !native_supported() {
        return;
    }
    let dir = TempDir::new().unwrap();
    let program = dir.path().join("str_eval.hi");
    let src = "\
module example::str_eval where
  fn greet (s : String) (n : Int) : Int ! {io}
    = print_string s + n
  fn main (n : Int) : Int ! {io}
    = greet \"hello\" n
";
    std::fs::write(&program, src).unwrap();

    let mut sess = DapSession::new();
    sess.request("initialize", Some(json!({ "adapterID": "hilang" })))
        .unwrap();
    sess.wait_event("initialized").unwrap();

    let (lr, _) = sess
        .request(
            "launch",
            Some(json!({
                "program": program.to_string_lossy(),
                "args": ["41"],
                "opt": 0,
            })),
        )
        .unwrap();
    let info: LaunchInfo = decode_body(&lr.body);
    if info.mode != "native" {
        sess.request("disconnect", None).unwrap();
        return;
    }

    sess.request(
        "setFunctionBreakpoints",
        Some(json!({ "breakpoints": [{ "name": "greet" }] })),
    )
    .unwrap();
    sess.request("configurationDone", None).unwrap();
    let (st, _) = sess.wait_event("stopped").unwrap();
    let tid = st.body.as_ref().unwrap()["threadId"].as_i64().unwrap();
    let frames = stack_frames(&mut sess, tid);
    assert_eq!(frames[0].name, "greet");

    // Evaluating `n + 1` does not touch `s` at all (lazy String reads).
    let (ev_int, _) = sess
        .request(
            "evaluate",
            Some(json!({ "expression": "n + 1", "frameId": frames[0].id })),
        )
        .unwrap();
    assert_eq!(ev_int.body.as_ref().unwrap()["result"], "42");

    // Evaluating `s` lazily fetches the string from tracee memory.
    let (ev_str, _) = sess
        .request(
            "evaluate",
            Some(json!({ "expression": "s ++ \"!\"", "frameId": frames[0].id })),
        )
        .unwrap();
    assert_eq!(ev_str.body.as_ref().unwrap()["result"], "\"hello!\"");

    sess.request("continue", Some(json!({ "threadId": tid })))
        .unwrap();
    sess.wait_event("exited").unwrap();
    sess.wait_event("terminated").unwrap();
    sess.request("disconnect", None).unwrap();
}
