//! Comprehensive integration tests for `hi-lsp` over `lsp_server::Connection::memory()`
//! and concurrent TCP connections, exercising every LSP 3.18 request/notification on
//! real HILANG modules.

use std::collections::BTreeMap;
use std::fs;
use std::io::BufReader;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use hi_build::pkgs::{
    LOCK_FILE, LOCK_VERSION, Lockfile, Pin, put_tree, store_for_cache, write_lockfile,
};
use hi_hash::Hash;
use hi_lsp::{
    LspServer, Options, PKG_SCHEME, PkgFile, TOK_CONTRACT, TOK_GHOST, TOK_GRADE, TOK_KEYWORD,
    TOK_NAMESPACE, TOK_PARAMETER, TOK_PROOF, WorkspaceSymbolCache, byte_to_utf16,
    offset_to_position, parse_pkg_uri, path_to_uri, position_to_offset, serve_listener,
    uri_to_path, utf16_to_byte, word_at,
};
use lsp_server::{Connection, ErrorCode, Message, Notification, Request, RequestId};
use lsp_types::Position;
use serde_json::{Value, json};
use tempfile::TempDir;

// ============================================================================
// Test Harness over `lsp_server::Connection::memory()`
// ============================================================================

struct TestClient {
    conn: Connection,
    server_thread: Option<thread::JoinHandle<()>>,
    backlog: Vec<Message>,
    next_id: i32,
}

impl TestClient {
    fn start(opts: Options) -> Self {
        let (server_conn, client_conn) = Connection::memory();
        let handle = thread::spawn(move || {
            let mut srv = LspServer::new(opts);
            srv.serve_connection(&server_conn).expect("server loop");
        });
        Self {
            conn: client_conn,
            server_thread: Some(handle),
            backlog: Vec::new(),
            next_id: 0,
        }
    }

    fn notify(&self, method: &str, params: Value) {
        self.conn
            .sender
            .send(Message::Notification(Notification {
                method: method.to_owned(),
                params,
            }))
            .expect("send notification");
    }

    fn call(&mut self, method: &str, params: Value) -> Result<Value, (i32, String)> {
        self.next_id += 1;
        let id = RequestId::from(self.next_id);
        self.conn
            .sender
            .send(Message::Request(Request {
                id: id.clone(),
                method: method.to_owned(),
                params,
            }))
            .expect("send request");

        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let msg = self
                .conn
                .receiver
                .recv_timeout(remaining)
                .unwrap_or_else(|e| panic!("timed out waiting for response to {method}: {e}"));
            match msg {
                Message::Response(resp) if resp.id == id => {
                    if let Some(err) = resp.error {
                        return Err((err.code, err.message));
                    }
                    return Ok(resp.result.unwrap_or(Value::Null));
                }
                other => self.backlog.push(other),
            }
        }
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.call(method, params)
            .unwrap_or_else(|(c, m)| panic!("{method} failed ({c}): {m}"))
    }

    fn await_notification(&mut self, method: &str) -> Value {
        if let Some(pos) = self
            .backlog
            .iter()
            .position(|m| matches!(m, Message::Notification(n) if n.method == method))
            && let Message::Notification(n) = self.backlog.remove(pos)
        {
            return n.params;
        }
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let msg = self
                .conn
                .receiver
                .recv_timeout(remaining)
                .unwrap_or_else(|e| panic!("timed out waiting for notification {method}: {e}"));
            match msg {
                Message::Notification(n) if n.method == method => return n.params,
                other => self.backlog.push(other),
            }
        }
    }

    fn try_recv(&mut self, timeout: Duration) -> Option<Message> {
        if !self.backlog.is_empty() {
            return Some(self.backlog.remove(0));
        }
        self.conn.receiver.recv_timeout(timeout).ok()
    }

    fn open(&self, uri: &str, text: &str) {
        self.notify(
            "textDocument/didOpen",
            json!({
                "textDocument": {
                    "uri": uri,
                    "languageId": "hilang",
                    "version": 1,
                    "text": text,
                }
            }),
        );
    }

    fn change(&self, uri: &str, version: i32, changes: Value) {
        self.notify(
            "textDocument/didChange",
            json!({
                "textDocument": { "uri": uri, "version": version },
                "contentChanges": changes,
            }),
        );
    }

    fn shutdown_and_exit(mut self) {
        let res = self.request("shutdown", Value::Null);
        assert!(res.is_null(), "shutdown must return null, got {res}");
        self.notify("exit", Value::Null);
        drop(self.conn);
        if let Some(h) = self.server_thread.take() {
            h.join().expect("server thread exit cleanly");
        }
    }
}

fn fast_opts() -> Options {
    Options {
        debounce: Duration::from_millis(5),
        ..Options::default()
    }
}

fn at(uri: &str, line: u32, character: u32) -> Value {
    json!({
        "textDocument": { "uri": uri },
        "position": { "line": line, "character": character }
    })
}

fn doc_param(uri: &str) -> Value {
    json!({ "textDocument": { "uri": uri } })
}

fn rng(l0: u32, c0: u32, l1: u32, c1: u32) -> Value {
    json!({
        "start": { "line": l0, "character": c0 },
        "end": { "line": l1, "character": c1 }
    })
}

fn find_pos(text: &str, needle: &str, occ: usize, plus: usize) -> (u32, u32) {
    let mut start = 0usize;
    let mut found = None;
    for _ in 0..=occ {
        let rel = text[start..]
            .find(needle)
            .unwrap_or_else(|| panic!("occurrence {occ} of {needle:?} not found"));
        let abs = start + rel;
        found = Some(abs);
        start = abs + 1;
    }
    let pos = offset_to_position(text, found.unwrap() + plus);
    (pos.line, pos.character)
}

fn hover_text(val: &Value) -> &str {
    val["contents"]["value"]
        .as_str()
        .unwrap_or_else(|| panic!("expected markdown hover, got {val}"))
}

fn apply_lsp_edits(text: &str, edits: &[Value]) -> String {
    let mut parsed: Vec<(usize, usize, String)> = edits
        .iter()
        .map(|e| {
            let r = &e["range"];
            let lo = position_to_offset(
                text,
                Position::new(
                    r["start"]["line"].as_u64().unwrap() as u32,
                    r["start"]["character"].as_u64().unwrap() as u32,
                ),
            );
            let hi = position_to_offset(
                text,
                Position::new(
                    r["end"]["line"].as_u64().unwrap() as u32,
                    r["end"]["character"].as_u64().unwrap() as u32,
                ),
            );
            (lo, hi, e["newText"].as_str().unwrap().to_owned())
        })
        .collect();
    parsed.sort_by_key(|a| std::cmp::Reverse(a.0));
    let mut out = text.to_owned();
    for i in 0..parsed.len() {
        if i > 0 {
            assert!(
                parsed[i].1 <= parsed[i - 1].0,
                "overlapping edits: {edits:?}"
            );
        }
        let (lo, hi, ref rep) = parsed[i];
        out.replace_range(lo..hi, rep);
    }
    out
}

fn decode_semantic_tokens(data: &[Value]) -> Vec<(u32, u32, u32, u32, u32)> {
    let mut out = Vec::new();
    let mut line = 0u32;
    let mut col = 0u32;
    for chunk in data.as_chunks::<5>().0 {
        let dl = chunk[0].as_u64().unwrap() as u32;
        let dc = chunk[1].as_u64().unwrap() as u32;
        let len = chunk[2].as_u64().unwrap() as u32;
        let ty = chunk[3].as_u64().unwrap() as u32;
        let mods = chunk[4].as_u64().unwrap() as u32;
        if dl > 0 {
            line += dl;
            col = dc;
        } else {
            col += dc;
        }
        out.push((line, col, len, ty, mods));
    }
    out
}

fn write_files(root: &Path, files: &[(&str, &str)]) {
    for (rel, content) in files {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(full, content).unwrap();
    }
}

const MATH_MODULE: &str = "\
module util::math where
  /// Twice n.
  total fn double (n : Int) : Int = n + n
";

const MAIN_MODULE: &str = "\
module app::main where
  import util::math
  effect Log { emit : Int -> Int }

  /// Doubles twice.
  total fn quad (0 k : Int) (n : Int) : Int
    = let d = util::math::double n in d + d

  total fn pos (x : {v : Int | v ≥ 1}) : {r : Int | r ≥ 2} = x + 1

  total fn noisy (n : Int) : Int = perform emit(n) + 1
";

const EDIT_MODULE: &str = "\
module app::edit where
  total fn add (a : Int) (b : Int) : Int = a + b

  total fn calc (count : Int) (delta : Int) : Int
    = let doubled = add count count in doubled + delta
";

fn setup_workspace() -> (TempDir, std::path::PathBuf, String) {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("my work");
    write_files(
        &root,
        &[("util/math.hi", MATH_MODULE), ("main.hi", MAIN_MODULE)],
    );
    let uri = path_to_uri(&root.join("main.hi"));
    (tmp, root, uri)
}

// ============================================================================
// 1. UTF-16 Position & URI Unit Tests
// ============================================================================

#[test]
fn utf16_positions_and_uris() {
    let line = "λ🙂x = 1";
    let x_byte = line.find('x').unwrap();
    assert_eq!(byte_to_utf16(line, x_byte), 3); // λ=1, 🙂=2 -> x at UTF-16 col 3
    assert_eq!(utf16_to_byte(line, 3), x_byte);
    // Middle of surrogate pair snaps to start of 🙂.
    assert_eq!(utf16_to_byte(line, 2), line.find('🙂').unwrap());

    let text = "ab\nλ🙂x = 1\n";
    let x_off = text.find('x').unwrap();
    assert_eq!(offset_to_position(text, x_off), Position::new(1, 3));
    assert_eq!(position_to_offset(text, Position::new(1, 3)), x_off);
    assert_eq!(word_at(text, Position::new(1, 3)), "x");

    let p = Path::new("/tmp/my work/util/math.hi");
    let u = path_to_uri(p);
    assert_eq!(u, "file:///tmp/my%20work/util/math.hi");
    assert_eq!(uri_to_path(&u).as_deref(), Some(p));

    let pf = PkgFile {
        workspace: "/tmp/my ws".to_owned(),
        pkg: "util".to_owned(),
        rel: "util/math.hi".to_owned(),
    };
    let pkg_uri = pf.uri();
    assert!(pkg_uri.starts_with(&format!("{PKG_SCHEME}:///util/util/math.hi?workspace=")));
    assert_eq!(parse_pkg_uri(&pkg_uri), Some(pf));
}

// ============================================================================
// 2. Initialize / Capabilities / Shutdown / Exit / Unknown Method / Close
// ============================================================================

#[test]
fn lifecycle_and_capabilities() {
    let mut c = TestClient::start(fast_opts());
    let init = c.request("initialize", json!({}));
    assert_eq!(init["serverInfo"]["name"], "hils");
    let caps = &init["capabilities"];
    assert_eq!(caps["positionEncoding"], "utf-16");
    assert_eq!(caps["textDocumentSync"]["change"], 2);
    assert_eq!(
        caps["workspace"]["textDocumentContent"]["schemes"],
        json!(["hipkg"])
    );
    assert_eq!(
        caps["completionProvider"]["triggerCharacters"],
        json!([".", ":"])
    );
    assert_eq!(
        caps["signatureHelpProvider"]["triggerCharacters"],
        json!([" ", "("])
    );
    assert_eq!(
        caps["signatureHelpProvider"]["retriggerCharacters"],
        json!([","])
    );
    assert_eq!(caps["renameProvider"]["prepareProvider"], true);
    assert_eq!(caps["semanticTokensProvider"]["full"], true);
    assert_eq!(caps["semanticTokensProvider"]["range"], true);
    assert!(caps["semanticTokensProvider"].get("delta").is_none());

    c.notify("initialized", json!({}));

    // Unknown request returns MethodNotFound.
    let err = c.call("custom/nonexistent", json!({})).unwrap_err();
    assert_eq!(err.0, ErrorCode::MethodNotFound as i32);

    // Open, save, and close clears diagnostics.
    let uri = "file:///tmp/close_test.hi";
    c.open(uri, "module m where\n  total fn f : Int = 1\n");
    let _ = c.await_notification("textDocument/publishDiagnostics");
    c.notify(
        "textDocument/didSave",
        json!({ "textDocument": { "uri": uri } }),
    );
    c.notify(
        "textDocument/didClose",
        json!({ "textDocument": { "uri": uri } }),
    );
    let cleared = c.await_notification("textDocument/publishDiagnostics");
    assert_eq!(cleared["uri"], uri);
    assert_eq!(cleared["diagnostics"], json!([]));

    c.shutdown_and_exit();
}

// ============================================================================
// 3. Elaborated Core Session: Diagnostics, Hover, Definition, References,
//    Inlay Hints, Semantic Tokens (Full + Range), Code Actions
// ============================================================================

#[test]
fn session_answers_from_elaborated_core() {
    let (_tmp, root, uri) = setup_workspace();
    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({ "rootUri": path_to_uri(&root) }));
    c.open(&uri, MAIN_MODULE);

    // 1. Diagnostics: unused erased parameter `k` flagged by hilint with UNNECESSARY tag.
    let pub_diag = c.await_notification("textDocument/publishDiagnostics");
    let diags = pub_diag["diagnostics"].as_array().unwrap();
    assert_eq!(diags.len(), 1, "unexpected diagnostics: {diags:?}");
    assert_eq!(diags[0]["code"], "W.LINT.UNUSED_BINDING");
    assert_eq!(diags[0]["source"], "hilint");
    assert_eq!(diags[0]["tags"], json!([1]));
    assert!(diags[0]["message"].as_str().unwrap().contains("k is never used"));

    // 2. Hover on `let` binder `d`: inferred type and multiplicity.
    let (line, col) = find_pos(MAIN_MODULE, "d + d", 0, 0);
    let h = c.request("textDocument/hover", at(&uri, line, col));
    let ht = hover_text(&h);
    assert!(ht.contains("d : Int") && ht.contains("let · multiplicity ω"), "hover on d: {ht}");

    // 3. Hover on erased parameter `k`.
    let (line, col) = find_pos(MAIN_MODULE, "0 k", 0, 2);
    let h = c.request("textDocument/hover", at(&uri, line, col));
    let ht = hover_text(&h);
    assert!(ht.contains("k : Int") && ht.contains("multiplicity 0"), "hover on k: {ht}");

    // 4. Hover on imported function `double`: signature + imported doc comment!
    let (line, col) = find_pos(MAIN_MODULE, "double", 0, 1);
    let h = c.request("textDocument/hover", at(&uri, line, col));
    let ht = hover_text(&h);
    assert!(
        ht.contains("fn util::math::double (n : Int) : Int") && ht.contains("Twice n."),
        "hover on double: {ht}"
    );

    // 5. Hover on `noisy`: inferred effect row & grade.
    let (line, col) = find_pos(MAIN_MODULE, "noisy", 0, 0);
    let h = c.request("textDocument/hover", at(&uri, line, col));
    let ht = hover_text(&h);
    assert!(ht.contains("! {Log.emit} [1]"), "hover on noisy: {ht}");

    // 6. Hover on `pos`'s body `x + 1`: proof obligation discharge status!
    let (line, col) = find_pos(MAIN_MODULE, "x + 1", 0, 2);
    let h = c.request("textDocument/hover", at(&uri, line, col));
    let ht = hover_text(&h);
    for want in [
        "proof obligation",
        "hypotheses:",
        "`x ≥ 1`",
        "goal:",
        "status: discharged",
        "solver: ",
    ] {
        assert!(ht.contains(want), "obligation hover missing {want:?}:\n{ht}");
    }

    // 7. Cross-file definition of `double` into percent-encoded `my%20work/util/math.hi`.
    let (line, col) = find_pos(MAIN_MODULE, "double", 0, 2);
    let def = c.request("textDocument/definition", at(&uri, line, col));
    assert!(
        def["uri"]
            .as_str()
            .unwrap()
            .ends_with("/my%20work/util/math.hi"),
        "unexpected def URI: {def}"
    );
    assert_eq!(def["range"]["start"]["line"], 2);
    assert_eq!(def["range"]["start"]["character"], 11);

    // 8. References of local `d`: 3 with declaration, 2 without.
    let (line, col) = find_pos(MAIN_MODULE, "d + d", 0, 4);
    let refs_with = c.request(
        "textDocument/references",
        json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": col },
            "context": { "includeDeclaration": true }
        }),
    );
    let refs_without = c.request(
        "textDocument/references",
        json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": col },
            "context": { "includeDeclaration": false }
        }),
    );
    assert_eq!(refs_with.as_array().unwrap().len(), 3);
    assert_eq!(refs_without.as_array().unwrap().len(), 2);

    // 9. Inlay hints: let type, inferred effect row/grade, and proof obligation status.
    let hints = c.request(
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": uri },
            "range": rng(0, 0, 100, 0)
        }),
    );
    let labels: Vec<&str> = hints
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["label"].as_str().unwrap())
        .collect();
    assert!(labels.contains(&": Int"), "missing let hint: {labels:?}");
    assert!(
        labels.contains(&"! {Log.emit} [1]"),
        "missing effect/grade hint: {labels:?}"
    );
    assert!(
        labels.iter().any(|l| l.starts_with('✓')),
        "missing discharged proof obligation hint: {labels:?}"
    );

    // 10. Semantic tokens (full & range): `0 k` is a ghost token!
    let full_raw = c.request("textDocument/semanticTokens/full", doc_param(&uri));
    let full_toks = decode_semantic_tokens(full_raw["data"].as_array().unwrap());
    let (k_line, k_col) = find_pos(MAIN_MODULE, "0 k", 0, 2);
    assert!(
        full_toks
            .iter()
            .any(|&(l, col, _, ty, _)| l == k_line && col == k_col && ty == TOK_GHOST),
        "k is not highlighted as ghost in full tokens: {full_toks:?}"
    );
    assert!(
        full_toks.iter().any(|&(_, _, _, ty, _)| ty == TOK_KEYWORD),
        "missing keyword semantic tokens"
    );
    assert!(
        full_toks.iter().any(|&(_, _, _, ty, _)| ty == TOK_PARAMETER),
        "missing parameter semantic tokens"
    );

    let range_raw = c.request(
        "textDocument/semanticTokens/range",
        json!({
            "textDocument": { "uri": uri },
            "range": rng(k_line, 0, k_line + 1, 0)
        }),
    );
    let range_toks = decode_semantic_tokens(range_raw["data"].as_array().unwrap());
    let on_k_line: Vec<_> = full_toks
        .iter()
        .copied()
        .filter(|&(l, _, _, _, _)| l == k_line)
        .collect();
    assert!(!range_toks.is_empty());
    assert_eq!(range_toks, on_k_line);

    // 11. Code actions: quickfix and source.fixAll from `hi_compiler::lint`.
    let actions = c.request(
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": uri },
            "range": rng(k_line, k_col, k_line, k_col),
            "context": { "diagnostics": [] }
        }),
    );
    let act_arr = actions.as_array().unwrap();
    assert_eq!(act_arr.len(), 2, "expected quickfix + fixAll: {act_arr:?}");
    assert_eq!(act_arr[0]["kind"], "quickfix");
    assert_eq!(act_arr[0]["diagnostics"][0]["code"], "W.LINT.UNUSED_BINDING");
    let fixed = apply_lsp_edits(
        MAIN_MODULE,
        act_arr[0]["edit"]["changes"][&uri].as_array().unwrap(),
    );
    assert!(fixed.contains("(0 _k : Int)"), "unexpected quickfix result:\n{fixed}");

    let fix_all_only = c.request(
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": uri },
            "range": rng(k_line, k_col, k_line, k_col),
            "context": { "diagnostics": [], "only": ["source.fixAll"] }
        }),
    );
    let fix_all_arr = fix_all_only.as_array().unwrap();
    assert_eq!(fix_all_arr.len(), 1);
    assert_eq!(fix_all_arr[0]["kind"], "source.fixAll");

    c.shutdown_and_exit();
}

// ============================================================================
// 4. Syntax Error Recovery, Proof Notes, Contracts, Debouncing, Incremental Sync
// ============================================================================

#[test]
fn publishes_multiple_syntax_errors_and_proof_notes_and_contracts() {
    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({}));

    let bad_uri = "file:///tmp/two_errs.hi";
    let bad_text = "module m where\n  fn a : Int = 1 + * 2\n  fn b : Int = 2\n  fn c : Int = match 1 with 0 => 1\n";
    c.open(bad_uri, bad_text);
    let pub_d = c.await_notification("textDocument/publishDiagnostics");
    let diags = pub_d["diagnostics"].as_array().unwrap();
    assert_eq!(diags.len(), 2, "expected 2 syntax errors, got {diags:?}");
    assert_eq!(diags[0]["range"]["start"]["line"], 1);
    assert_eq!(diags[1]["range"]["start"]["line"], 3);
    assert_eq!(diags[0]["code"], "E.SYNTAX");
    assert!(diags[0]["message"].as_str().unwrap().contains("expected"));

    // Proof note `//!` and contract hover + semantic tokens.
    let contract_uri = "file:///tmp/contracts.hi";
    let contract_text = "\
module app::contracts where
  //! linear arithmetic discharges this postcondition
  /// Adds one to a non-negative integer.
  total fn bump (x : Int) : Int
    requires x ≥ 0
    ensures result ≥ 1
    = x + 1
";
    c.open(contract_uri, contract_text);
    let pub_c = c.await_notification("textDocument/publishDiagnostics");
    let c_diags = pub_c["diagnostics"].as_array().unwrap();
    assert!(
        c_diags.iter().any(|d| d["code"] == "I.PROOF" && d["severity"] == 3),
        "missing I.PROOF diagnostic: {c_diags:?}"
    );

    let (line, col) = find_pos(contract_text, "bump", 0, 1);
    let h = c.request("textDocument/hover", at(contract_uri, line, col));
    let ht = hover_text(&h);
    assert!(ht.contains("Adds one to a non-negative integer."), "hover missing doc: {ht}");
    assert!(ht.contains("**contracts**"), "hover missing contracts: {ht}");

    let sem = c.request("textDocument/semanticTokens/full", doc_param(contract_uri));
    let toks = decode_semantic_tokens(sem["data"].as_array().unwrap());
    assert!(
        toks.iter().any(|&(_, _, _, ty, _)| ty == TOK_PROOF),
        "missing proof note semantic token"
    );
    assert!(
        toks.iter().any(|&(_, _, _, ty, _)| ty == TOK_CONTRACT),
        "missing contract semantic token"
    );

    c.shutdown_and_exit();
}

#[test]
fn debounces_rapid_edits_and_applies_incremental_utf16_changes() {
    // Part 1: debouncing rapid edits.
    let mut c = TestClient::start(Options {
        debounce: Duration::from_millis(120),
        ..Options::default()
    });
    c.request("initialize", json!({}));
    let uri = "file:///tmp/debounce.hi";
    c.open(uri, "module m where\n  total fn f : Int = 1 +\n");
    for v in 2..=4 {
        let expr = format!("{}1", "1 + ".repeat(v as usize));
        c.change(
            uri,
            v,
            json!([{ "text": format!("module m where\n  total fn f : Int = {expr}\n") }]),
        );
    }
    let pub_d = c.await_notification("textDocument/publishDiagnostics");
    assert_eq!(pub_d["version"], 4);
    assert!(
        pub_d["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d["severity"] != 1),
        "unexpected errors after coalesced edit: {pub_d}"
    );
    assert!(
        c.try_recv(Duration::from_millis(250)).is_none(),
        "superseded edit should not have published diagnostics"
    );

    // Part 2: ordered incremental changes with surrogate pair emoji 🙂.
    let inc_uri = "file:///tmp/inc.hi";
    let inc_text = "module m where\n  /// 🙂 one\n  total fn f : Int = 1\n";
    c.open(inc_uri, inc_text);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    c.change(
        inc_uri,
        2,
        json!([
            { "range": rng(1, 9, 1, 12), "text": "two" },
            { "range": rng(2, 11, 2, 12), "text": "g" },
            { "range": rng(2, 21, 2, 22), "text": "40 + 2" }
        ]),
    );
    let pub_inc = c.await_notification("textDocument/publishDiagnostics");
    assert_eq!(pub_inc["version"], 2);
    assert_eq!(pub_inc["diagnostics"], json!([]));

    let h = c.request("textDocument/hover", at(inc_uri, 2, 11));
    let ht = hover_text(&h);
    assert!(ht.contains("fn g : Int") && ht.contains("🙂 two"), "hover: {ht}");

    c.shutdown_and_exit();
}

// ============================================================================
// 5. Completion (Locals, Decls, Qualified, Stdlib, Struct Fields, Keywords)
// ============================================================================

#[test]
fn completion_locals_qualified_stdlib_and_struct_fields() {
    let (_tmp, root, main_uri) = setup_workspace();
    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({ "rootUri": path_to_uri(&root) }));

    // 1. Scope-aware locals, decls, keywords (including mid-edit non-elaborating text).
    let edit_uri = "file:///tmp/edit.hi";
    c.open(edit_uri, EDIT_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");

    let (line, col) = find_pos(EDIT_MODULE, "a + b", 0, 0);
    let comp = c.request("textDocument/completion", at(edit_uri, line, col));
    let by_label: BTreeMap<&str, &Value> = comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|it| (it["label"].as_str().unwrap(), it))
        .collect();
    for want in ["a", "b", "add", "calc", "Int", "let"] {
        assert!(by_label.contains_key(want), "missing {want:?} in completions");
    }
    for unwanted in ["count", "delta", "doubled"] {
        assert!(!by_label.contains_key(unwanted), "{unwanted:?} leaked outside scope");
    }
    assert_eq!(by_label["a"]["detail"], "Int");
    assert!(by_label["a"]["sortText"].as_str() < by_label["add"]["sortText"].as_str());
    assert!(by_label["add"]["sortText"].as_str() < by_label["let"]["sortText"].as_str());

    // Mid-edit typing `de` (file does not elaborate).
    let broken = EDIT_MODULE.replace("doubled + delta", "doubled + de");
    c.change(edit_uri, 2, json!([{ "text": broken }]));
    let broken_diags = c.await_notification("textDocument/publishDiagnostics");
    assert!(!broken_diags["diagnostics"].as_array().unwrap().is_empty());

    let (line, col) = find_pos(&broken, "+ de", 0, 4);
    let comp = c.request("textDocument/completion", at(edit_uri, line, col));
    let labels: Vec<&str> = comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|it| it["label"].as_str().unwrap())
        .collect();
    assert!(labels.contains(&"delta"), "missing delta: {labels:?}");
    assert!(labels.contains(&"decreases"), "missing keyword decreases: {labels:?}");

    // 2. Qualified module completion `util::math::d` -> `double`.
    c.open(&main_uri, MAIN_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let (line, col) = find_pos(MAIN_MODULE, "util::math::double", 0, "util::math::d".len());
    let comp = c.request("textDocument/completion", at(&main_uri, line, col));
    let dbl = comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|it| it["label"] == "double")
        .expect("missing util::math::double completion");
    assert!(
        dbl["detail"]
            .as_str()
            .unwrap()
            .contains("fn util::math::double (n : Int) : Int")
    );

    // 3. Stdlib `std::` completion.
    let std_uri = "file:///tmp/std_comp.hi";
    let std_text = "module app::s where\n  import std::\n";
    c.open(std_uri, std_text);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let (line, col) = find_pos(std_text, "std::", 0, "std::".len());
    let comp = c.request("textDocument/completion", at(std_uri, line, col));
    let std_labels: Vec<&str> = comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|it| it["label"].as_str().unwrap())
        .collect();
    assert!(
        std_labels.contains(&"prelude") && std_labels.contains(&"list"),
        "missing stdlib modules: {std_labels:?}"
    );

    // 4. Struct field completion after `.`.
    let rec_uri = "file:///tmp/rec.hi";
    let rec_text = "\
module app::rec where
  structure Point where
    x : Int
    y : Int

  total fn get_x (p : Point) : Int = p.x
";
    c.open(rec_uri, rec_text);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let (line, col) = find_pos(rec_text, "p.x", 0, 2);
    let comp = c.request("textDocument/completion", at(rec_uri, line, col));
    let field_labels: Vec<&str> = comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|it| it["label"].as_str().unwrap())
        .collect();
    assert!(
        field_labels.contains(&"x") && field_labels.contains(&"y"),
        "missing struct fields: {field_labels:?}"
    );

    c.shutdown_and_exit();
}

// ============================================================================
// 6. Signature Help, Rename & PrepareRename, Formatting, Symbols
// ============================================================================

#[test]
fn signature_help_rename_formatting_and_symbols() {
    let (_tmp, root, main_uri) = setup_workspace();
    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({ "rootUri": path_to_uri(&root) }));

    let edit_uri = "file:///tmp/edit.hi";
    c.open(edit_uri, EDIT_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");

    // 1. Signature help tracks active parameter 0 and 1.
    for (plus, want_active) in [(1usize, 0u64), ("count ".len(), 1u64)] {
        let (line, col) = find_pos(EDIT_MODULE, "count count", 0, plus);
        let res = c.request("textDocument/signatureHelp", at(edit_uri, line, col));
        assert_eq!(res["activeParameter"], want_active);
        let sig = &res["signatures"][0];
        assert_eq!(sig["label"], "fn add (a : Int) (b : Int) : Int");
        assert_eq!(sig["parameters"][1]["label"][0], 17);
    }
    assert!(c.request("textDocument/signatureHelp", at(edit_uri, 0, 3)).is_null());

    // 2. PrepareRename & Rename (valid renames + capture/conflict rejections).
    let (line, col) = find_pos(EDIT_MODULE, "add count", 0, 1);
    let prep = c.request("textDocument/prepareRename", at(edit_uri, line, col));
    assert_eq!(prep["placeholder"], "add");
    assert_eq!(prep["range"]["start"]["character"], col - 1);

    let rename_at = |client: &mut TestClient, needle: &str, new_name: &str| {
        let (l, ch) = find_pos(EDIT_MODULE, needle, 0, 0);
        let res = client.call(
            "textDocument/rename",
            json!({
                "textDocument": { "uri": edit_uri },
                "position": { "line": l, "character": ch },
                "newName": new_name
            }),
        );
        res.map(|v| {
            apply_lsp_edits(
                EDIT_MODULE,
                v["changes"][edit_uri].as_array().unwrap(),
            )
        })
    };

    assert_eq!(
        rename_at(&mut c, "doubled +", "twice").unwrap(),
        EDIT_MODULE.replace("doubled", "twice")
    );
    assert_eq!(
        rename_at(&mut c, "add count", "plus").unwrap(),
        EDIT_MODULE.replace("add", "plus")
    );
    // Let RHS is outside let's scope: renaming count -> doubled is safe!
    assert!(
        rename_at(&mut c, "count :", "doubled")
            .unwrap()
            .contains("let doubled = add doubled doubled in")
    );
    for (needle, bad_name, why) in [
        ("count :", "delta", "already bound"),
        ("doubled +", "delta", "would capture the delta"),
        ("delta :", "doubled", "would capture the use of delta"),
        ("add (", "calc", "already declared"),
        ("add (", "let", "not an identifier"),
    ] {
        let (_, msg) = rename_at(&mut c, needle, bad_name).unwrap_err();
        assert!(
            msg.contains(why),
            "rename {needle:?} -> {bad_name}: got {msg:?}, want {why:?}"
        );
    }

    // Workspace-defined imported symbol (`util::math::double` inside `root`) prepares cleanly
    // for multi-file workspace rename, returning placeholder `"double"`.
    c.open(&main_uri, MAIN_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let (line, col) = find_pos(MAIN_MODULE, "double", 0, 1);
    let prep_ws = c.request("textDocument/prepareRename", at(&main_uri, line, col));
    assert_eq!(prep_ws["placeholder"], "double");

    // 3. Formatting & range formatting.
    let fmt_uri = "file:///tmp/fmt.hi";
    let unformatted = "module app::fmt where\n  total fn f (x : Int) : Int =    x+1\n\n  total fn g (y : Int) : Int =   y*2\n";
    let want_fmt = hi_syntax::format(&hi_syntax::parse(unformatted.as_bytes(), Hash::ZERO).unwrap());
    assert_ne!(want_fmt, unformatted);

    c.open(fmt_uri, unformatted);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let edits = c.request(
        "textDocument/formatting",
        json!({ "textDocument": { "uri": fmt_uri }, "options": { "tabSize": 2, "insertSpaces": true } }),
    );
    assert_eq!(
        apply_lsp_edits(unformatted, edits.as_array().unwrap()),
        want_fmt
    );

    let range_edits = c.request(
        "textDocument/rangeFormatting",
        json!({
            "textDocument": { "uri": fmt_uri },
            "range": rng(1, 0, 1, 5),
            "options": { "tabSize": 2, "insertSpaces": true }
        }),
    );
    let range_got = apply_lsp_edits(unformatted, range_edits.as_array().unwrap());
    assert!(
        range_got.contains("total fn g (y : Int) : Int =   y*2"),
        "rangeFormatting unexpectedly touched g:\n{range_got}"
    );
    assert!(
        !range_got.contains("=    x+1"),
        "rangeFormatting did not format f:\n{range_got}"
    );

    // 4. Document symbols (hierarchical) & Workspace symbols (unopened disk files).
    let doc_syms = c.request("textDocument/documentSymbol", doc_param(&main_uri));
    let names: Vec<&str> = doc_syms
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert!(
        names.contains(&"Log") && names.contains(&"quad") && names.contains(&"pos"),
        "documentSymbol names: {names:?}"
    );

    let ws_syms = c.request("workspace/symbol", json!({ "query": "doub" }));
    let arr = ws_syms.as_array().unwrap();
    assert_eq!(arr.len(), 1, "workspace symbols for doub: {arr:?}");
    assert_eq!(arr[0]["name"], "double");
    assert_eq!(arr[0]["containerName"], "util::math");
    assert!(
        arr[0]["location"]["uri"]
            .as_str()
            .unwrap()
            .ends_with("/my%20work/util/math.hi")
    );

    let ws_qd = c.request("workspace/symbol", json!({ "query": "qd" }));
    assert_eq!(ws_qd.as_array().unwrap().len(), 1);
    assert_eq!(ws_qd[0]["name"], "quad");

    c.shutdown_and_exit();
}

// ============================================================================
// 7. Workspace Packages & LSP 3.18 `workspace/textDocumentContent` (`hipkg://`)
// ============================================================================

#[test]
fn workspace_packages_and_hipkg_virtual_documents() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();

    // Part A: Local `path` package + unrequired transitive package diagnostic.
    write_files(
        root,
        &[
            (
                "ws/hi.pkg",
                "package(name = \"app\", version = \"0.1.0\")\nrequire(name = \"geom\", version = \"1.0.0\", path = \"../geom\")\n",
            ),
            (
                "geom/hi.pkg",
                "package(name = \"geom\", version = \"1.0.0\")\nrequire(name = \"util\", version = \"1.0.0\", path = \"../util\")\n",
            ),
            (
                "geom/geom/shapes.hi",
                "module geom::shapes where\n  total fn area (w : Int) (h : Int) : Int\n    = w * h\n",
            ),
            (
                "util/hi.pkg",
                "package(name = \"util\", version = \"1.0.0\")\n",
            ),
            (
                "util/util/math.hi",
                "module util::math where\n  total fn one : Int\n    = 1\n",
            ),
        ],
    );

    let good = "module app::main where\n  import geom::shapes\n\n  total fn main : Int\n    = geom::shapes::area 3 4\n";
    let bad = "module app::other where\n  import util::math\n\n  total fn main : Int\n    = util::math::one\n";

    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({ "rootUri": path_to_uri(&root.join("ws")) }));

    let good_uri = path_to_uri(&root.join("ws/app/main.hi"));
    c.open(&good_uri, good);
    let d_good = c.await_notification("textDocument/publishDiagnostics");
    assert_eq!(d_good["diagnostics"], json!([]), "unexpected diags: {d_good}");

    let (line, col) = find_pos(good, "area", 0, 1);
    let h = c.request("textDocument/hover", at(&good_uri, line, col));
    assert!(hover_text(&h).contains("geom::shapes::area"));

    let bad_uri = path_to_uri(&root.join("ws/app/other.hi"));
    c.open(&bad_uri, bad);
    let d_bad = c.await_notification("textDocument/publishDiagnostics");
    assert!(
        d_bad["diagnostics"].as_array().unwrap().iter().any(|d| {
            d["code"] == "E.PACKAGES"
                && d["message"]
                    .as_str()
                    .unwrap()
                    .contains("does not require package util")
        }),
        "expected E.PACKAGES diagnostic: {d_bad}"
    );
    c.shutdown_and_exit();

    // Part B: Fetched package vendored in workspace CAS -> `hipkg://` virtual docs!
    let tmp2 = TempDir::new().unwrap();
    let ws2 = tmp2.path().join("ws");
    let store_dir = tmp2.path().join("store");

    let base_src = "module util::base where\n  total fn two : Int\n    = 2\n";
    let math_src = "module util::math where\n  import util::base\n\n  total fn mul (a : Int) (b : Int) : Int\n    = a * b * util::base::two\n";
    let pkg_manifest = "package(name = \"util\", version = \"1.0.0\")\n";

    let mut tree = BTreeMap::new();
    tree.insert("hi.pkg".to_owned(), pkg_manifest.as_bytes().to_vec());
    tree.insert("util/base.hi".to_owned(), base_src.as_bytes().to_vec());
    tree.insert("util/math.hi".to_owned(), math_src.as_bytes().to_vec());

    let store = store_for_cache(&store_dir);
    let digest = put_tree(&store, &tree).unwrap();
    let dummy_sha = "0".repeat(64);
    let url = "https://example.invalid/util.tar.gz";

    write_files(
        &ws2,
        &[(
            "hi.pkg",
            &format!(
                "package(name = \"app\", version = \"0.1.0\")\n\
                 require(name = \"util\", version = \"1.0.0\", url = \"{url}\", sha256 = \"{dummy_sha}\")\n\
                 workspace(cache = \"../store\")\n"
            ),
        )],
    );
    let lock = Lockfile {
        version: LOCK_VERSION,
        packages: vec![Pin {
            name: "util".to_owned(),
            version: "1.0.0".to_owned(),
            source: format!("archive:{url}#sha256={dummy_sha}"),
            digest,
            selected: true,
            requires: Vec::new(),
        }],
        sources: BTreeMap::new(),
        tools: BTreeMap::new(),
        solvers: Vec::new(),
        targets: Vec::new(),
        law_set: Hash::ZERO,
        actions: BTreeMap::new(),
    };
    write_lockfile(&ws2.join(LOCK_FILE), &lock).unwrap();

    let main_src = "module app::main where\n  import util::math\n\n  total fn main : Int\n    = util::math::mul 3 4\n";
    let main_uri = path_to_uri(&ws2.join("app/main.hi"));

    let mut c2 = TestClient::start(fast_opts());
    c2.request("initialize", json!({ "rootUri": path_to_uri(&ws2) }));
    c2.open(&main_uri, main_src);
    let d_main = c2.await_notification("textDocument/publishDiagnostics");
    assert_eq!(d_main["diagnostics"], json!([]), "unexpected diags: {d_main}");

    let (line, col) = find_pos(main_src, "mul", 0, 0);
    let math_loc = c2.request("textDocument/definition", at(&main_uri, line, col));
    let math_uri = math_loc["uri"].as_str().unwrap().to_owned();
    assert_eq!(
        parse_pkg_uri(&math_uri),
        Some(PkgFile {
            workspace: ws2.to_string_lossy().into_owned(),
            pkg: "util".to_owned(),
            rel: "util/math.hi".to_owned(),
        })
    );
    assert_eq!(math_loc["range"]["start"]["line"], 3);

    let content = c2.request("workspace/textDocumentContent", json!({ "uri": math_uri }));
    assert_eq!(content["text"], math_src);

    // Opening the `hipkg://` virtual document analyzes it and navigates to `util::base::two`.
    c2.open(&math_uri, math_src);
    let d_pkg = c2.await_notification("textDocument/publishDiagnostics");
    assert_eq!(d_pkg["uri"], math_uri);
    assert_eq!(d_pkg["diagnostics"], json!([]));

    let (line, col) = find_pos(math_src, "two", 0, 0);
    let base_loc = c2.request("textDocument/definition", at(&math_uri, line, col));
    assert_eq!(
        base_loc["uri"],
        PkgFile {
            workspace: ws2.to_string_lossy().into_owned(),
            pkg: "util".to_owned(),
            rel: "util/base.hi".to_owned(),
        }
        .uri()
    );
    assert_eq!(base_loc["range"]["start"]["line"], 1);

    // Renaming read-only `hipkg://` package symbols is rejected both from a caller and inside the package.
    let (mline, mcol) = find_pos(main_src, "mul", 0, 0);
    let (_, pkg_err) = c2
        .call("textDocument/prepareRename", at(&main_uri, mline, mcol))
        .unwrap_err();
    assert!(
        pkg_err.contains("read-only") && pkg_err.contains("hipkg://"),
        "expected read-only hipkg rejection from caller, got: {pkg_err}"
    );
    let (_, pkg_self_err) = c2
        .call("textDocument/prepareRename", at(&math_uri, line, col))
        .unwrap_err();
    assert!(
        pkg_self_err.contains("read-only"),
        "expected read-only hipkg rejection inside virtual doc, got: {pkg_self_err}"
    );

    // Non-hipkg URI rejected with InvalidParams.
    let (code, _) = c2
        .call("workspace/textDocumentContent", json!({ "uri": main_uri }))
        .unwrap_err();
    assert_eq!(code, ErrorCode::InvalidParams as i32);

    c2.shutdown_and_exit();
}

// ============================================================================
// 8. Concurrent Multi-Client TCP Transport (`serve_listener`)
// ============================================================================

#[test]
fn tcp_serves_multiple_clients_concurrently() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    thread::spawn(move || {
        let _ = serve_listener(listener, fast_opts());
    });

    let uri = "file:///tmp/shared.hi";
    let mut streams = Vec::new();
    for name in ["first", "second"] {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let req = Message::Request(Request {
            id: RequestId::from(1),
            method: "initialize".to_owned(),
            params: json!({}),
        });
        req.write(&mut s).unwrap();
        let mut reader = BufReader::new(s.try_clone().unwrap());
        let resp = Message::read(&mut reader).unwrap().unwrap();
        assert!(matches!(resp, Message::Response(_)));

        let open = Message::Notification(Notification {
            method: "textDocument/didOpen".to_owned(),
            params: json!({
                "textDocument": {
                    "uri": uri,
                    "languageId": "hilang",
                    "version": 1,
                    "text": format!("module m where\n  total fn {name} : Int = 1\n")
                }
            }),
        });
        open.write(&mut s).unwrap();
        streams.push((name, s, reader));
    }

    for (name, mut s, mut reader) in streams {
        // Wait for publishDiagnostics notification.
        let notif = Message::read(&mut reader).unwrap().unwrap();
        assert!(
            matches!(notif, Message::Notification(n) if n.method == "textDocument/publishDiagnostics")
        );

        let hover_req = Message::Request(Request {
            id: RequestId::from(2),
            method: "textDocument/hover".to_owned(),
            params: at(uri, 1, 12),
        });
        hover_req.write(&mut s).unwrap();
        let resp = Message::read(&mut reader).unwrap().unwrap();
        match resp {
            Message::Response(r) => {
                let val = r.result.unwrap();
                assert!(
                    hover_text(&val).contains(&format!("fn {name} : Int")),
                    "client {name} got wrong hover: {val}"
                );
            }
            other => panic!("expected hover response, got {other:?}"),
        }

        Message::Request(Request {
            id: RequestId::from(3),
            method: "shutdown".to_owned(),
            params: Value::Null,
        })
        .write(&mut s)
        .unwrap();
        let _ = Message::read(&mut reader).unwrap();
        Message::Notification(Notification {
            method: "exit".to_owned(),
            params: Value::Null,
        })
        .write(&mut s)
        .unwrap();
    }
}

// ============================================================================
// 9. Wave 2C: §7.2 Proof-Synthesis & Precondition-Strengthening Code Actions
// ============================================================================

#[test]
fn proof_synthesis_and_precondition_strengthening_code_actions() {
    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({}));

    // Part A: Unproved refinement inside a `fn` -> Strengthen precondition (`requires ...`).
    let ref_uri = "file:///tmp/strengthen_ref.hi";
    let ref_src = "\
module app::ref_fix where
  total fn pos (x : Int) : {r : Int | r ≥ 2} = x + 1
";
    c.open(ref_uri, ref_src);
    let d_ref = c.await_notification("textDocument/publishDiagnostics");
    let diags = d_ref["diagnostics"].as_array().unwrap();
    assert!(
        diags
            .iter()
            .any(|d| d["message"].as_str().unwrap_or("").contains("not discharged")),
        "expected unproved refinement diagnostic: {diags:?}"
    );

    let (line, _col) = find_pos(ref_src, "x + 1", 0, 0);
    let actions = c.request(
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": ref_uri },
            "range": rng(line, 0, line, 60),
            "context": { "diagnostics": [] }
        }),
    );
    let act_arr = actions.as_array().unwrap();
    let strengthen = act_arr
        .iter()
        .find(|a| {
            a["title"]
                .as_str()
                .unwrap_or("")
                .starts_with("Strengthen precondition: requires ")
        })
        .unwrap_or_else(|| panic!("missing Strengthen precondition code action: {act_arr:?}"));
    assert_eq!(strengthen["kind"], "quickfix");
    let strengthened = apply_lsp_edits(
        ref_src,
        strengthen["edit"]["changes"][ref_uri].as_array().unwrap(),
    );
    assert!(
        strengthened.contains("requires "),
        "strengthened source missing requires:\n{strengthened}"
    );

    // Applying the strengthened precondition discharges the refinement obligation cleanly!
    c.change(ref_uri, 2, json!([{ "text": strengthened }]));
    let d_fixed = c.await_notification("textDocument/publishDiagnostics");
    assert!(
        d_fixed["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d["severity"] != 1),
        "strengthened precondition did not discharge refinement:\n{strengthened}\ndiags: {d_fixed}"
    );

    // Part B: Unproved theorem -> Synthesize proof (`by { omega }`, `simp`, `induction`, `smt`).
    let thm_uri = "file:///tmp/synth_thm.hi";
    let thm_src = "\
module app::thm_fix where
  theorem add_zero (x : Int) : x + 0 = x := by {}
";
    c.open(thm_uri, thm_src);
    let d_thm = c.await_notification("textDocument/publishDiagnostics");
    assert!(
        !d_thm["diagnostics"].as_array().unwrap().is_empty(),
        "expected error for empty theorem proof"
    );

    let thm_actions = c.request(
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": thm_uri },
            "range": rng(1, 0, 1, 60),
            "context": { "diagnostics": [] }
        }),
    );
    let thm_arr = thm_actions.as_array().unwrap();
    for tac in ["by { omega }", "by { simp }", "by { induction }", "by { smt }"] {
        assert!(
            thm_arr
                .iter()
                .any(|a| a["title"].as_str().unwrap_or("").contains(tac)),
            "missing tactic code action {tac:?}: {thm_arr:?}"
        );
    }
    let omega_act = thm_arr
        .iter()
        .find(|a| a["title"].as_str().unwrap_or("").contains("by { omega }"))
        .unwrap();
    let proved = apply_lsp_edits(
        thm_src,
        omega_act["edit"]["changes"][thm_uri].as_array().unwrap(),
    );
    assert!(proved.contains(":= by { omega }"), "unexpected proof edit:\n{proved}");

    c.change(thm_uri, 2, json!([{ "text": proved }]));
    let d_proved = c.await_notification("textDocument/publishDiagnostics");
    assert!(
        d_proved["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d["severity"] != 1),
        "synthesized proof did not verify:\n{proved}\ndiags: {d_proved}"
    );

    // Part C: `?` proof holes (`:= ?` and `by { ? }`).
    let hole_uri = "file:///tmp/hole_thm.hi";
    let hole_src = "\
module app::hole_fix where
  theorem id_eq (x : Int) : x + 0 = x := ?
";
    c.open(hole_uri, hole_src);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let (hline, hcol) = find_pos(hole_src, "?", 0, 0);
    let hole_actions = c.request(
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": hole_uri },
            "range": rng(hline, hcol, hline, hcol + 1),
            "context": { "diagnostics": [] }
        }),
    );
    let hole_arr = hole_actions.as_array().unwrap();
    let fill_omega = hole_arr
        .iter()
        .find(|a| a["title"].as_str().unwrap_or("").contains("by { omega }"))
        .unwrap_or_else(|| panic!("missing ? hole synthesis action: {hole_arr:?}"));
    let filled = apply_lsp_edits(
        hole_src,
        fill_omega["edit"]["changes"][hole_uri].as_array().unwrap(),
    );
    assert!(filled.contains(":= by { omega }"), "unexpected hole fill:\n{filled}");

    c.change(hole_uri, 2, json!([{ "text": filled }]));
    let d_filled = c.await_notification("textDocument/publishDiagnostics");
    assert!(
        d_filled["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d["severity"] != 1),
        "filled ? hole proof did not verify:\n{filled}\ndiags: {d_filled}"
    );

    c.shutdown_and_exit();
}

// ============================================================================
// 10. Wave 2C: Real `$/cancelRequest`, Non-Blocking Dispatch & Malformed Notifs
// ============================================================================

#[test]
fn cancel_request_returns_request_canceled_and_malformed_notifs_log_error() {
    // Long debounce ensures analysis does not complete before `$/cancelRequest` arrives.
    let mut c = TestClient::start(Options {
        debounce: Duration::from_secs(10),
        ..Options::default()
    });
    c.request("initialize", json!({}));

    let uri = "file:///tmp/cancel_test.hi";
    c.open(uri, "module m where\n  total fn f (x : Int) : Int = x + 1\n");

    // Send a hover request that will wait on pending analysis, then immediately cancel it.
    let req_id = RequestId::from(777);
    let start = Instant::now();
    c.conn
        .sender
        .send(Message::Request(Request {
            id: req_id.clone(),
            method: "textDocument/hover".to_owned(),
            params: at(uri, 1, 12),
        }))
        .unwrap();
    c.notify("$/cancelRequest", json!({ "id": 777 }));

    // Expect RequestCanceled (-32800) quickly (far below the 10s debounce).
    let resp = loop {
        let msg = c
            .conn
            .receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("timed out waiting for canceled response");
        if let Message::Response(r) = msg
            && r.id == req_id
        {
            break r;
        }
    };
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "cancelRequest blocked instead of returning immediately: {:?}",
        start.elapsed()
    );
    let err = resp.error.expect("expected RequestCanceled error response");
    assert_eq!(err.code, ErrorCode::RequestCanceled as i32);
    assert_eq!(err.code, -32800);

    // Malformed notification (`didOpen` missing required fields) logs InvalidParams error
    // via `window/logMessage` instead of being silently dropped.
    c.notify("textDocument/didOpen", json!({ "bad": true }));
    let log_msg = c.await_notification("window/logMessage");
    assert_eq!(log_msg["type"], 1); // MessageType::ERROR
    let msg_text = log_msg["message"].as_str().unwrap_or("");
    assert!(
        msg_text.contains("InvalidParams") && msg_text.contains("didOpen"),
        "unexpected malformed notification log: {log_msg}"
    );

    c.shutdown_and_exit();
}

// ============================================================================
// 11. Wave 2C: Cross-File Unsaved-Buffer Overlay
// ============================================================================

#[test]
fn cross_file_unsaved_buffer_overlay_reflects_live_edits() {
    let (_tmp, root, _main_uri) = setup_workspace();
    let math_uri = path_to_uri(&root.join("util/math.hi"));
    let app_uri = path_to_uri(&root.join("app_overlay.hi"));

    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({ "rootUri": path_to_uri(&root) }));

    // Open `util/math.hi` and add `triple` ONLY in memory (never written to disk!).
    c.open(&math_uri, MATH_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");

    let edited_math = "\
module util::math where
  /// Twice n.
  total fn double (n : Int) : Int = n + n

  /// Thrice n (unsaved).
  total fn triple (n : Int) : Int = n + n + n
";
    c.change(&math_uri, 2, json!([{ "text": edited_math }]));
    let d_math = c.await_notification("textDocument/publishDiagnostics");
    assert_eq!(d_math["uri"], math_uri);
    assert_eq!(d_math["diagnostics"], json!([]));

    // Open `app_overlay.hi` importing `util::math::triple` (which does NOT exist on disk).
    let app_src = "\
module app::overlay where
  import util::math

  total fn run (n : Int) : Int = util::math::triple n
";
    c.open(&app_uri, app_src);
    let d_app = c.await_notification("textDocument/publishDiagnostics");
    assert_eq!(d_app["uri"], app_uri);
    assert_eq!(
        d_app["diagnostics"],
        json!([]),
        "unsaved overlay should resolve util::math::triple: {d_app}"
    );

    // Hover on `triple` in `app_overlay.hi` sees the live unsaved doc comment!
    let (line, col) = find_pos(app_src, "triple", 0, 1);
    let h = c.request("textDocument/hover", at(&app_uri, line, col));
    assert!(
        hover_text(&h).contains("Thrice n (unsaved)."),
        "hover did not reflect live unsaved buffer: {h}"
    );

    // Now remove `triple` from the unsaved `util/math.hi` buffer -> `app_overlay.hi`
    // automatically re-analyzes and reports an error!
    c.change(&math_uri, 3, json!([{ "text": MATH_MODULE }]));
    let mut saw_app_error = false;
    for _ in 0..4 {
        let notif = c.await_notification("textDocument/publishDiagnostics");
        if notif["uri"] == app_uri {
            let errs = notif["diagnostics"].as_array().unwrap();
            if errs.iter().any(|d| d["severity"] == 1) {
                saw_app_error = true;
                break;
            }
        }
    }
    assert!(
        saw_app_error,
        "dependent open buffer did not report error after unsaved overlay removed triple"
    );

    c.shutdown_and_exit();
}

// ============================================================================
// 12. Wave 2C: Multi-File References & Rename + Read-Only Library Rejection
// ============================================================================

#[test]
fn multi_file_references_and_rename_and_readonly_rejection() {
    let (_tmp, root, main_uri) = setup_workspace();
    let math_uri = path_to_uri(&root.join("util/math.hi"));
    let extra_src = "\
module app::extra where
  import util::math

  total fn twice_plus_one (x : Int) : Int = util::math::double x + 1
";
    write_files(&root, &[("extra.hi", extra_src)]);
    let extra_uri = path_to_uri(&root.join("extra.hi"));

    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({ "rootUri": path_to_uri(&root) }));
    c.open(&math_uri, MATH_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    c.open(&main_uri, MAIN_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    // Deliberately keep `extra.hi` UNOPENED on disk to test disk reverse-dep scanning!

    // 1. Multi-file `references` from `util/math.hi` finds all 3 files.
    let (def_line, def_col) = find_pos(MATH_MODULE, "double", 0, 1);
    let refs = c.request(
        "textDocument/references",
        json!({
            "textDocument": { "uri": math_uri },
            "position": { "line": def_line, "character": def_col },
            "context": { "includeDeclaration": true }
        }),
    );
    let ref_uris: Vec<&str> = refs
        .as_array()
        .unwrap()
        .iter()
        .map(|loc| loc["uri"].as_str().unwrap())
        .collect();
    assert!(ref_uris.contains(&math_uri.as_str()), "missing math.hi: {ref_uris:?}");
    assert!(ref_uris.contains(&main_uri.as_str()), "missing main.hi: {ref_uris:?}");
    assert!(ref_uris.contains(&extra_uri.as_str()), "missing unopened extra.hi: {ref_uris:?}");

    // Excluding declaration returns only `main.hi` and `extra.hi`.
    let refs_no_decl = c.request(
        "textDocument/references",
        json!({
            "textDocument": { "uri": math_uri },
            "position": { "line": def_line, "character": def_col },
            "context": { "includeDeclaration": false }
        }),
    );
    let no_decl_uris: Vec<&str> = refs_no_decl
        .as_array()
        .unwrap()
        .iter()
        .map(|loc| loc["uri"].as_str().unwrap())
        .collect();
    assert!(!no_decl_uris.contains(&math_uri.as_str()));
    assert!(no_decl_uris.contains(&main_uri.as_str()));
    assert!(no_decl_uris.contains(&extra_uri.as_str()));

    // 2. Multi-file `rename` emits a multi-document WorkspaceEdit updating all 3 files!
    let edit = c.request(
        "textDocument/rename",
        json!({
            "textDocument": { "uri": math_uri },
            "position": { "line": def_line, "character": def_col },
            "newName": "twice"
        }),
    );
    let changes = edit["changes"].as_object().unwrap();
    assert_eq!(changes.len(), 3, "expected edits across 3 files: {changes:?}");

    let math_renamed = apply_lsp_edits(MATH_MODULE, changes[&math_uri].as_array().unwrap());
    let main_renamed = apply_lsp_edits(MAIN_MODULE, changes[&main_uri].as_array().unwrap());
    let extra_renamed = apply_lsp_edits(extra_src, changes[&extra_uri].as_array().unwrap());
    assert!(math_renamed.contains("total fn twice (n : Int)"));
    assert!(main_renamed.contains("util::math::twice n"));
    assert!(extra_renamed.contains("util::math::twice x"));

    // 3. Reject renaming read-only `std::` symbols.
    let std_user_uri = path_to_uri(&root.join("use_std.hi"));
    let std_user_src = "\
module app::use_std where
  import std::int

  total fn keep (x : Int) : Int = std::int::abs x
";
    c.open(&std_user_uri, std_user_src);
    let d_std = c.await_notification("textDocument/publishDiagnostics");
    assert_eq!(d_std["diagnostics"], json!([]), "use_std.hi failed: {d_std}");
    let (sline, scol) = find_pos(std_user_src, "std::int::abs", 0, "std::int::".len());
    let (_, err_msg) = c
        .call(
            "textDocument/rename",
            json!({
                "textDocument": { "uri": std_user_uri },
                "position": { "line": sline, "character": scol },
                "newName": "my_abs"
            }),
        )
        .unwrap_err();
    assert!(
        err_msg.contains("read-only") || err_msg.contains("standard library"),
        "expected read-only rejection for std:: symbol, got: {err_msg}"
    );

    c.shutdown_and_exit();
}

// ============================================================================
// 13. Wave 2C: TOK_NAMESPACE & TOK_GRADE, Imported signatureHelp Docs,
//     WorkspaceSymbolCache Deletion Eviction, and Sequential TCP Client Cleanup
// ============================================================================

#[test]
fn semantic_namespace_and_grade_tokens_imported_sig_help_and_cache_eviction() {
    let (_tmp, root, main_uri) = setup_workspace();
    let mut c = TestClient::start(fast_opts());
    c.request("initialize", json!({ "rootUri": path_to_uri(&root) }));

    // 1. Imported `signatureHelp` resolves doc comment `"Twice n."` from `util/math.hi`.
    c.open(&main_uri, MAIN_MODULE);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let (sig_line, sig_col) = find_pos(MAIN_MODULE, "util::math::double n", 0, "util::math::double ".len());
    let sig = c.request("textDocument/signatureHelp", at(&main_uri, sig_line, sig_col));
    assert_eq!(sig["signatures"][0]["documentation"]["value"], "Twice n.");

    // 2. Semantic tokens emit `TOK_NAMESPACE` (module/import/qualified path segments)
    //    and `TOK_GRADE` (`allocation`, `stack`, `[grade]`).
    let grade_uri = path_to_uri(&root.join("graded.hi"));
    let grade_src = "\
module app::graded where
  import util::math

  total fn work (n : Int) : Int [1]
    allocation ≤ 16
    stack ≤ 32
    = util::math::double n
";
    c.open(&grade_uri, grade_src);
    let _ = c.await_notification("textDocument/publishDiagnostics");
    let sem = c.request("textDocument/semanticTokens/full", doc_param(&grade_uri));
    let toks = decode_semantic_tokens(sem["data"].as_array().unwrap());

    // `app` and `graded` in `module app::graded where`, `util` and `math` in `import util::math`
    // and in `util::math::double` must be emitted as `TOK_NAMESPACE`.
    let (mod_line, mod_col) = find_pos(grade_src, "app::graded", 0, 0);
    assert!(
        toks.iter()
            .any(|&(l, col, len, ty, _)| l == mod_line && col == mod_col && len == 3 && ty == TOK_NAMESPACE),
        "missing TOK_NAMESPACE on module segment `app`: {toks:?}"
    );
    let (q_line, q_col) = find_pos(grade_src, "util::math::double", 0, 0);
    assert!(
        toks.iter()
            .any(|&(l, col, len, ty, _)| l == q_line && col == q_col && len == 4 && ty == TOK_NAMESPACE),
        "missing TOK_NAMESPACE on qualified path segment `util`: {toks:?}"
    );

    // `[1]`, `allocation ≤ 16`, and `stack ≤ 32` emit `TOK_GRADE`.
    let (g1_line, g1_col) = find_pos(grade_src, "[1]", 0, 1);
    let (alloc_line, alloc_col) = find_pos(grade_src, "allocation", 0, 0);
    let (stack_line, stack_col) = find_pos(grade_src, "stack", 0, 0);
    assert!(
        toks.iter()
            .any(|&(l, col, _, ty, _)| l == g1_line && col == g1_col && ty == TOK_GRADE),
        "missing TOK_GRADE on [1]: {toks:?}"
    );
    assert!(
        toks.iter()
            .any(|&(l, col, _, ty, _)| l == alloc_line && col == alloc_col && ty == TOK_GRADE),
        "missing TOK_GRADE on allocation: {toks:?}"
    );
    assert!(
        toks.iter()
            .any(|&(l, col, _, ty, _)| l == stack_line && col == stack_col && ty == TOK_GRADE),
        "missing TOK_GRADE on stack: {toks:?}"
    );

    // 3. `WorkspaceSymbolCache` evicts deleted `.hi` files on subsequent query.
    let temp_file = root.join("ephemeral.hi");
    fs::write(
        &temp_file,
        "module app::ephemeral where\n  total fn phantom : Int = 7\n",
    )
    .unwrap();
    let mut cache = WorkspaceSymbolCache::default();
    let before = cache.query(&[], Some(&root), "phantom").unwrap();
    assert_eq!(before.len(), 1);
    let cached_before = cache.cached_len();
    assert!(cached_before >= 2);

    fs::remove_file(&temp_file).unwrap();
    let after = cache.query(&[], Some(&root), "phantom").unwrap();
    assert!(after.is_empty(), "deleted file symbol still returned: {after:?}");
    assert_eq!(
        cache.cached_len(),
        cached_before - 1,
        "deleted .hi file was not evicted from WorkspaceSymbolCache"
    );

    // Also verify through LSP `workspace/symbol` endpoint!
    let ws_after = c.request("workspace/symbol", json!({ "query": "phantom" }));
    assert_eq!(ws_after, json!([]));

    c.shutdown_and_exit();
}
