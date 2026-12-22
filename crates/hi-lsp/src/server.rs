//! LSP 3.18 server state machine (`LspServer`), debounced background analyzer,
//! stdio transport (`serve_stdio`), and concurrent multi-client TCP transport
//! (`serve_tcp` / `serve_listener`).

use std::io::{self, BufReader};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use hashbrown::HashMap;
use hi_compiler::VERSION;
use hi_syntax::DeclKind as SyntaxDeclKind;
use lsp_server::{Connection, ErrorCode, Message, Notification, Request, RequestId, Response};
use lsp_types::{
    CancelParams, CodeActionKind, CodeActionOptions, CodeActionParams,
    CodeActionProviderCapability, CompletionOptions, CompletionParams, DidChangeTextDocumentParams,
    DidCloseTextDocumentParams, DidOpenTextDocumentParams, DidSaveTextDocumentParams,
    DocumentFormattingParams, DocumentRangeFormattingParams, DocumentSymbolParams,
    GotoDefinitionParams, HoverParams, InlayHintOptions, InlayHintParams, LogMessageParams,
    MessageType, NumberOrString, OneOf, PositionEncodingKind, PublishDiagnosticsParams,
    ReferenceParams, RenameOptions, RenameParams, SaveOptions, SemanticTokensFullOptions,
    SemanticTokensOptions, SemanticTokensParams, SemanticTokensRangeParams,
    SemanticTokensServerCapabilities, ServerCapabilities, SignatureHelpOptions,
    SignatureHelpParams, TextDocumentPositionParams, TextDocumentSyncCapability,
    TextDocumentSyncKind, TextDocumentSyncOptions, TextDocumentSyncSaveOptions,
    WorkspaceSymbolParams,
};
use serde::Deserialize;
use serde_json::{Value, json};
use thiserror::Error;

use crate::analysis::{BufferOverlay, DocView, Document, analyze_with_overlays};
use crate::features::{
    RequestError, WorkspaceContext, WorkspaceSymbolCache, code_actions, completion,
    document_symbols, format_document, prepare_rename_in_workspace, rename_in_workspace,
    signature_help, workspace_references,
};
use crate::position::{
    PKG_SCHEME, apply_incremental_edit, parse_lsp_uri, parse_pkg_uri, uri_to_path,
};
use crate::semantic::{
    definition, hover, inlay_hints, semantic_tokens, semantic_tokens_legend,
};

/// Default quiet period after an edit before re-elaboration runs.
pub const DEFAULT_DEBOUNCE: Duration = Duration::from_millis(200);

/// Errors returned by server setup or transport loops.
#[derive(Debug, Error)]
pub enum LspError {
    #[error("invalid server options: {0}")]
    InvalidOptions(String),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("LSP protocol error: {0}")]
    Protocol(String),
}

/// Configuration for [`LspServer`], [`serve_stdio`], and [`serve_tcp`].
#[derive(Debug, Clone)]
pub struct Options {
    /// Use stdin/stdout transport (`--stdio`).
    pub stdio: bool,
    /// Local TCP port to bind (`--port`).
    pub port: u16,
    /// Optional workspace root directory (overridden by `initialize` params).
    pub root: Option<PathBuf>,
    /// Extra directories searched for imports after the document's directory and `root`.
    pub module_paths: Vec<PathBuf>,
    /// Quiet period before re-elaboration after edits (defaults to [`DEFAULT_DEBOUNCE`]).
    pub debounce: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            stdio: false,
            port: 0,
            root: None,
            module_paths: Vec::new(),
            debounce: DEFAULT_DEBOUNCE,
        }
    }
}

/// Returns the LSP 3.18 server capabilities advertised by `initialize`.
///
/// Includes `positionEncoding: "utf-16"`, incremental text document sync,
/// `workspace.textDocumentContent` for the `hipkg` URI scheme, semantic tokens
/// (`full` and `range`), inlay hints, code actions (`quickfix`, `source.fixAll`),
/// completion (`.`, `:`), signature help (` `, `(`, `,`), rename with prepare,
/// formatting, range formatting, hover, definition, references, and document /
/// workspace symbols.
#[must_use]
pub fn server_capabilities() -> Value {
    let caps = ServerCapabilities {
        position_encoding: Some(PositionEncodingKind::UTF16),
        text_document_sync: Some(TextDocumentSyncCapability::Options(
            TextDocumentSyncOptions {
                open_close: Some(true),
                change: Some(TextDocumentSyncKind::INCREMENTAL),
                will_save: None,
                will_save_wait_until: None,
                save: Some(TextDocumentSyncSaveOptions::SaveOptions(SaveOptions {
                    include_text: Some(false),
                })),
            },
        )),
        hover_provider: Some(lsp_types::HoverProviderCapability::Simple(true)),
        definition_provider: Some(OneOf::Left(true)),
        references_provider: Some(OneOf::Left(true)),
        document_symbol_provider: Some(OneOf::Left(true)),
        workspace_symbol_provider: Some(OneOf::Left(true)),
        completion_provider: Some(CompletionOptions {
            trigger_characters: Some(vec![".".to_owned(), ":".to_owned()]),
            ..CompletionOptions::default()
        }),
        signature_help_provider: Some(SignatureHelpOptions {
            trigger_characters: Some(vec![" ".to_owned(), "(".to_owned()]),
            retrigger_characters: Some(vec![",".to_owned()]),
            ..SignatureHelpOptions::default()
        }),
        rename_provider: Some(OneOf::Right(RenameOptions {
            prepare_provider: Some(true),
            work_done_progress_options: Default::default(),
        })),
        document_formatting_provider: Some(OneOf::Left(true)),
        document_range_formatting_provider: Some(OneOf::Left(true)),
        code_action_provider: Some(CodeActionProviderCapability::Options(CodeActionOptions {
            code_action_kinds: Some(vec![
                CodeActionKind::QUICKFIX,
                CodeActionKind::SOURCE_FIX_ALL,
            ]),
            ..CodeActionOptions::default()
        })),
        inlay_hint_provider: Some(OneOf::Right(lsp_types::InlayHintServerCapabilities::Options(
            InlayHintOptions::default(),
        ))),
        semantic_tokens_provider: Some(SemanticTokensServerCapabilities::SemanticTokensOptions(
            SemanticTokensOptions {
                legend: semantic_tokens_legend(),
                range: Some(true),
                full: Some(SemanticTokensFullOptions::Bool(true)),
                ..SemanticTokensOptions::default()
            },
        )),
        ..ServerCapabilities::default()
    };

    let mut val = serde_json::to_value(caps).unwrap_or_else(|_| json!({}));
    // LSP 3.18 workspace.textDocumentContent capability for `hipkg://` virtual documents.
    if let Some(obj) = val.as_object_mut() {
        let ws = obj
            .entry("workspace")
            .or_insert_with(|| json!({}));
        if let Some(ws_obj) = ws.as_object_mut() {
            ws_obj.insert(
                "textDocumentContent".to_owned(),
                json!({ "schemes": [PKG_SCHEME] }),
            );
        }
    }
    val
}

struct ServerState {
    opts: Options,
    docs: HashMap<String, Document>,
    pending: HashMap<String, (u64, Instant)>,
    stop: bool,
}

impl ServerState {
    fn module_paths_for(&self, doc_path: Option<&Path>) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(parent) = doc_path.and_then(Path::parent)
            && !parent.as_os_str().is_empty()
        {
            dirs.push(parent.to_path_buf());
        }
        if let Some(root) = &self.opts.root {
            dirs.push(root.clone());
        }
        dirs.extend(self.opts.module_paths.iter().cloned());
        dirs
    }

    fn overlays_except(&self, skip_uri: &str) -> Vec<BufferOverlay> {
        self.docs
            .values()
            .filter(|d| d.uri != skip_uri)
            .map(|d| BufferOverlay {
                uri: d.uri.clone(),
                path: d.path.clone(),
                module: d.file.module.clone(),
                text: d.text.clone(),
            })
            .collect()
    }

    fn workspace_context(&self) -> WorkspaceContext {
        let open_docs: Vec<Document> = self.docs.values().cloned().collect();
        let overlays: Vec<BufferOverlay> = open_docs
            .iter()
            .map(|d| BufferOverlay {
                uri: d.uri.clone(),
                path: d.path.clone(),
                module: d.file.module.clone(),
                text: d.text.clone(),
            })
            .collect();
        WorkspaceContext {
            open_docs,
            root: self.opts.root.clone(),
            module_paths: self.opts.module_paths.clone(),
            overlays,
        }
    }

    /// Re-schedules any open documents that import `module_name` so cross-file
    /// diagnostics and semantic indexes reflect live edits to unsaved buffers.
    fn invalidate_dependents(&mut self, changed_uri: &str, module_name: &str, base_due: Instant) {
        if module_name.is_empty() {
            return;
        }
        let dep_due = base_due + Duration::from_millis(1);
        let dependents: Vec<String> = self
            .docs
            .iter()
            .filter(|(u, d)| {
                u.as_str() != changed_uri
                    && d.file
                        .decls
                        .iter()
                        .any(|decl| decl.kind == SyntaxDeclKind::Import && decl.path == module_name)
            })
            .map(|(u, _)| u.clone())
            .collect();
        for dep_uri in dependents {
            if let Some(doc) = self.docs.get_mut(&dep_uri) {
                doc.generation += 1;
                doc.analysis = None;
                self.pending.insert(dep_uri, (doc.generation, dep_due));
            }
        }
    }
}

type ActiveRequests = Arc<Mutex<HashMap<RequestId, Arc<AtomicBool>>>>;

struct ActiveRequestGuard {
    active: ActiveRequests,
    id: RequestId,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.active.lock() {
            map.remove(&self.id);
        }
    }
}

/// State machine for one HILANG LSP 3.18 client session.
///
/// Can be driven over stdio ([`serve_stdio`]), TCP ([`serve_tcp`]), or directly
/// in-memory via [`Connection::memory()`] for deterministic integration tests.
pub struct LspServer {
    shared: Arc<(Mutex<ServerState>, Condvar)>,
    ws_symbols: Arc<Mutex<WorkspaceSymbolCache>>,
    active_requests: ActiveRequests,
    shutdown_requested: bool,
}

impl LspServer {
    /// Creates a new [`LspServer`] configured with `opts`.
    #[must_use]
    pub fn new(opts: Options) -> Self {
        let state = ServerState {
            opts,
            docs: HashMap::new(),
            pending: HashMap::new(),
            stop: false,
        };
        Self {
            shared: Arc::new((Mutex::new(state), Condvar::new())),
            ws_symbols: Arc::new(Mutex::new(WorkspaceSymbolCache::default())),
            active_requests: Arc::new(Mutex::new(HashMap::new())),
            shutdown_requested: false,
        }
    }

    /// Runs the LSP message loop over `conn` until `exit` or channel close.
    pub fn serve_connection(&mut self, conn: &Connection) -> Result<(), LspError> {
        let tx = conn.sender.clone();
        let analyzer = self.spawn_analyzer(move |msg| {
            let _ = tx.send(msg);
        });
        let mut workers: Vec<thread::JoinHandle<()>> = Vec::new();
        let loop_result = self.run_loop(conn, &mut workers);

        {
            if let Ok(active) = self.active_requests.lock() {
                for flag in active.values() {
                    flag.store(true, Ordering::Release);
                }
            }
            let (lock, cvar) = &*self.shared;
            if let Ok(mut st) = lock.lock() {
                st.stop = true;
                st.pending.clear();
                cvar.notify_all();
            }
        }
        for h in workers {
            let _ = h.join();
        }
        let _ = analyzer.join();
        loop_result
    }

    fn spawn_analyzer<F>(&self, send: F) -> thread::JoinHandle<()>
    where
        F: Fn(Message) + Send + 'static,
    {
        let shared = Arc::clone(&self.shared);
        thread::spawn(move || {
            let (lock, cvar) = &*shared;
            loop {
                let job = {
                    let mut st = match lock.lock() {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    loop {
                        if st.stop {
                            return;
                        }
                        let next = st
                            .pending
                            .iter()
                            .min_by_key(|(_, (_, due))| *due)
                            .map(|(u, &(generation, due))| (u.clone(), generation, due));
                        match next {
                            None => {
                                st = match cvar.wait(st) {
                                    Ok(g) => g,
                                    Err(_) => return,
                                };
                            }
                            Some((uri, generation, due)) => {
                                let now = Instant::now();
                                if due > now {
                                    let (g, _) = match cvar.wait_timeout(st, due - now) {
                                        Ok(pair) => pair,
                                        Err(_) => return,
                                    };
                                    st = g;
                                } else {
                                    st.pending.remove(&uri);
                                    if let Some(doc) = st.docs.get(&uri)
                                        && doc.generation == generation
                                    {
                                        let dirs = st.module_paths_for(doc.path.as_deref());
                                        let overlays = st.overlays_except(&uri);
                                        break (
                                            uri,
                                            generation,
                                            doc.version,
                                            doc.text.clone(),
                                            doc.hash,
                                            doc.path.clone(),
                                            dirs,
                                            overlays,
                                        );
                                    }
                                }
                            }
                        }
                    }
                };

                let (uri, generation, version, text, hash, path, dirs, overlays) = job;
                let an = analyze_with_overlays(&text, hash, path.as_deref(), &uri, &dirs, &overlays);

                let diags_to_publish = {
                    let mut st = match lock.lock() {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    if st.stop {
                        return;
                    }
                    if let Some(doc) = st.docs.get_mut(&uri)
                        && doc.generation == generation
                    {
                        let diags = an.diagnostics.clone();
                        if an.index.is_some() {
                            doc.last_good = Some(an.clone());
                        }
                        doc.analysis = Some(an);
                        cvar.notify_all();
                        Some(diags)
                    } else {
                        None
                    }
                };

                if let Some(diagnostics) = diags_to_publish
                    && let Some(lsp_uri) = parse_lsp_uri(&uri)
                {
                    let params = PublishDiagnosticsParams {
                        uri: lsp_uri,
                        diagnostics,
                        version: Some(version),
                    };
                    let notif = Notification::new(
                        "textDocument/publishDiagnostics".to_owned(),
                        params,
                    );
                    send(Message::Notification(notif));
                }
            }
        })
    }

    fn run_loop(
        &mut self,
        conn: &Connection,
        workers: &mut Vec<thread::JoinHandle<()>>,
    ) -> Result<(), LspError> {
        for msg in &conn.receiver {
            reap_finished_handles(workers);
            match msg {
                Message::Request(req) => {
                    if matches!(req.method.as_str(), "initialize" | "shutdown") {
                        let id = req.id.clone();
                        let resp = match self.handle_lifecycle_request(req) {
                            Ok(val) => Response::new_ok(id, val),
                            Err(err) => Response::new_err(id, err.code, err.message),
                        };
                        conn.sender
                            .send(Message::Response(resp))
                            .map_err(|e| LspError::Protocol(e.to_string()))?;
                    } else {
                        self.spawn_request_worker(req, conn, workers);
                    }
                }
                Message::Notification(notif) => {
                    if self.handle_notification(notif, conn)? {
                        break;
                    }
                }
                Message::Response(_) => {}
            }
        }
        Ok(())
    }

    fn spawn_request_worker(
        &self,
        req: Request,
        conn: &Connection,
        workers: &mut Vec<thread::JoinHandle<()>>,
    ) {
        let cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut map) = self.active_requests.lock() {
            map.insert(req.id.clone(), Arc::clone(&cancel));
        }

        let shared = Arc::clone(&self.shared);
        let ws_symbols = Arc::clone(&self.ws_symbols);
        let active_requests = Arc::clone(&self.active_requests);
        let tx = conn.sender.clone();

        workers.push(thread::spawn(move || {
            let id = req.id.clone();
            let _guard = ActiveRequestGuard {
                active: active_requests,
                id: id.clone(),
            };
            let resp = if cancel.load(Ordering::Acquire) {
                let err = RequestError::canceled();
                Response::new_err(id, err.code, err.message)
            } else {
                match dispatch_worker_request(&shared, &ws_symbols, req, &cancel) {
                    Ok(_) if cancel.load(Ordering::Acquire) => {
                        let err = RequestError::canceled();
                        Response::new_err(id, err.code, err.message)
                    }
                    Ok(val) => Response::new_ok(id, val),
                    Err(err) => Response::new_err(id, err.code, err.message),
                }
            };
            let _ = tx.send(Message::Response(resp));
        }));
    }

    fn handle_notification(
        &mut self,
        notif: Notification,
        conn: &Connection,
    ) -> Result<bool, LspError> {
        match notif.method.as_str() {
            "exit" => return Ok(true),
            "initialized" | "$/setTrace" => {}
            "$/cancelRequest" => {
                match serde_json::from_value::<CancelParams>(notif.params) {
                    Ok(params) => {
                        let target_id = match params.id {
                            NumberOrString::Number(n) => RequestId::from(n),
                            NumberOrString::String(s) => RequestId::from(s),
                        };
                        if let Ok(map) = self.active_requests.lock()
                            && let Some(flag) = map.get(&target_id)
                        {
                            flag.store(true, Ordering::Release);
                        }
                        let (_, cvar) = &*self.shared;
                        cvar.notify_all();
                    }
                    Err(err) => {
                        report_invalid_notification(conn, "$/cancelRequest", &err);
                    }
                }
            }
            "textDocument/didOpen" => {
                match serde_json::from_value::<DidOpenTextDocumentParams>(notif.params) {
                    Ok(params) => {
                        let uri = params.text_document.uri.as_str().to_owned();
                        self.update_document(
                            uri,
                            params.text_document.version,
                            params.text_document.text,
                            false,
                        );
                    }
                    Err(err) => {
                        report_invalid_notification(conn, "textDocument/didOpen", &err);
                    }
                }
            }
            "textDocument/didChange" => {
                match serde_json::from_value::<DidChangeTextDocumentParams>(notif.params) {
                    Ok(params) => {
                        let uri = params.text_document.uri.as_str().to_owned();
                        let mut text = self
                            .current_doc(&uri)
                            .map(|d| d.text)
                            .unwrap_or_default();
                        for change in params.content_changes {
                            match change.range {
                                Some(range) => {
                                    text = apply_incremental_edit(&text, range, &change.text);
                                }
                                None => text = change.text,
                            }
                        }
                        self.update_document(uri, params.text_document.version, text, true);
                    }
                    Err(err) => {
                        report_invalid_notification(conn, "textDocument/didChange", &err);
                    }
                }
            }
            "textDocument/didSave" => {
                match serde_json::from_value::<DidSaveTextDocumentParams>(notif.params) {
                    Ok(params) => {
                        if let Some(saved_text) = params.text {
                            let uri = params.text_document.uri.as_str().to_owned();
                            if let Some(cur) = self.current_doc(&uri)
                                && cur.text != saved_text
                            {
                                self.update_document(uri, cur.version, saved_text, true);
                            }
                        }
                    }
                    Err(err) => {
                        report_invalid_notification(conn, "textDocument/didSave", &err);
                    }
                }
            }
            "textDocument/didClose" => {
                match serde_json::from_value::<DidCloseTextDocumentParams>(notif.params) {
                    Ok(params) => {
                        let uri_str = params.text_document.uri.as_str().to_owned();
                        {
                            let (lock, cvar) = &*self.shared;
                            if let Ok(mut st) = lock.lock() {
                                st.pending.remove(&uri_str);
                                let removed = st.docs.remove(&uri_str);
                                if let Some(doc) = removed
                                    && !doc.file.module.is_empty()
                                {
                                    let due = Instant::now() + st.opts.debounce;
                                    st.invalidate_dependents(&uri_str, &doc.file.module, due);
                                }
                                cvar.notify_all();
                            }
                        }
                        let clear = Notification::new(
                            "textDocument/publishDiagnostics".to_owned(),
                            PublishDiagnosticsParams {
                                uri: params.text_document.uri,
                                diagnostics: Vec::new(),
                                version: None,
                            },
                        );
                        let _ = conn.sender.send(Message::Notification(clear));
                    }
                    Err(err) => {
                        report_invalid_notification(conn, "textDocument/didClose", &err);
                    }
                }
            }
            _ => {}
        }
        Ok(false)
    }

    fn handle_lifecycle_request(&mut self, req: Request) -> Result<Value, RequestError> {
        match req.method.as_str() {
            "initialize" => {
                #[derive(Default, Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct LenientInit {
                    #[serde(default)]
                    root_uri: Option<String>,
                    #[serde(default)]
                    root_path: Option<String>,
                    #[serde(default)]
                    workspace_folders: Option<Vec<LenientFolder>>,
                }
                #[derive(Deserialize)]
                struct LenientFolder {
                    uri: String,
                }

                let init: LenientInit = if req.params.is_null() {
                    LenientInit::default()
                } else {
                    serde_json::from_value(req.params)
                        .map_err(|e| RequestError::invalid_params(e.to_string()))?
                };

                let chosen_root = init
                    .workspace_folders
                    .and_then(|mut fs| fs.drain(..).next())
                    .and_then(|f| uri_to_path(&f.uri))
                    .or_else(|| init.root_uri.as_deref().and_then(uri_to_path))
                    .or_else(|| init.root_path.filter(|s| !s.is_empty()).map(PathBuf::from));

                if let Some(root) = chosen_root {
                    let (lock, _) = &*self.shared;
                    if let Ok(mut st) = lock.lock() {
                        st.opts.root = Some(root);
                    }
                }

                Ok(json!({
                    "capabilities": server_capabilities(),
                    "serverInfo": {
                        "name": "hils",
                        "version": VERSION,
                    }
                }))
            }
            "shutdown" => {
                self.shutdown_requested = true;
                Ok(Value::Null)
            }
            other => Err(RequestError {
                code: ErrorCode::MethodNotFound as i32,
                message: format!("method not found: {other}"),
            }),
        }
    }

    fn update_document(
        &self,
        uri: String,
        version: i32,
        text: String,
        invalidate_dependents: bool,
    ) {
        let path = uri_to_path(&uri);
        let (lock, cvar) = &*self.shared;
        let Ok(mut st) = lock.lock() else {
            return;
        };
        let (next_gen, prev_good, prev_module) = match st.docs.get(&uri) {
            Some(prev) => (
                prev.generation + 1,
                prev.last_good.clone(),
                prev.file.module.clone(),
            ),
            None => (1, None, String::new()),
        };
        let mut doc = Document::new(uri.clone(), path, version, text, next_gen);
        doc.last_good = prev_good;
        let new_module = doc.file.module.clone();
        let due = Instant::now() + st.opts.debounce;
        st.docs.insert(uri.clone(), doc);
        st.pending.insert(uri.clone(), (next_gen, due));
        if invalidate_dependents {
            if !new_module.is_empty() {
                st.invalidate_dependents(&uri, &new_module, due);
            }
            if !prev_module.is_empty() && prev_module != new_module {
                st.invalidate_dependents(&uri, &prev_module, due);
            }
        }
        cvar.notify_all();
    }

    fn current_doc(&self, uri: &str) -> Option<Document> {
        current_doc_from(&self.shared, uri)
    }
}

fn report_invalid_notification(conn: &Connection, method: &str, err: &serde_json::Error) {
    let msg = format!(
        "InvalidParams ({}): malformed {method} notification: {err}",
        ErrorCode::InvalidParams as i32
    );
    eprintln!("hi-lsp: {msg}");
    let log = Notification::new(
        "window/logMessage".to_owned(),
        LogMessageParams {
            typ: MessageType::ERROR,
            message: msg,
        },
    );
    let _ = conn.sender.send(Message::Notification(log));
}

fn current_doc_from(shared: &(Mutex<ServerState>, Condvar), uri: &str) -> Option<Document> {
    let (lock, _) = shared;
    let st = lock.lock().ok()?;
    st.docs.get(uri).cloned()
}

fn snapshot_workspace_context(
    shared: &(Mutex<ServerState>, Condvar),
) -> Result<WorkspaceContext, RequestError> {
    let (lock, _) = shared;
    let st = lock
        .lock()
        .map_err(|_| RequestError::failed("server state lock poisoned"))?;
    Ok(st.workspace_context())
}

/// Waits for any pending analysis of `uri` to finish, aborting immediately with
/// `ErrorCode::RequestCanceled` (`-32800`) if `cancel` is triggered.
fn analyzed_cancellable(
    shared: &(Mutex<ServerState>, Condvar),
    uri: &str,
    cancel: &AtomicBool,
) -> Result<Option<DocView>, RequestError> {
    let (lock, cvar) = shared;
    let mut st = lock
        .lock()
        .map_err(|_| RequestError::failed("server state lock poisoned"))?;
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err(RequestError::canceled());
        }
        let Some(doc) = st.docs.get(uri) else {
            return Ok(None);
        };
        if doc.analysis.is_some() || st.stop {
            return Ok(Some(DocView {
                analysis: doc.analysis.clone(),
                last_good: doc.last_good.clone(),
                doc: doc.clone(),
            }));
        }
        st = cvar
            .wait(st)
            .map_err(|_| RequestError::failed("server state lock poisoned"))?;
    }
}

fn dispatch_worker_request(
    shared: &(Mutex<ServerState>, Condvar),
    ws_symbols: &Mutex<WorkspaceSymbolCache>,
    req: Request,
    cancel: &AtomicBool,
) -> Result<Value, RequestError> {
    if cancel.load(Ordering::Acquire) {
        return Err(RequestError::canceled());
    }
    match req.method.as_str() {
        "textDocument/hover" => {
            let p: HoverParams = decode_params(req.params)?;
            let uri = p.text_document_position_params.text_document.uri.as_str();
            let pos = p.text_document_position_params.position;
            let res = analyzed_cancellable(shared, uri, cancel)?
                .and_then(|v| hover(&v.doc, v.analysis.as_ref(), pos));
            to_json(res)
        }
        "textDocument/definition" => {
            let p: GotoDefinitionParams = decode_params(req.params)?;
            let uri = p.text_document_position_params.text_document.uri.as_str();
            let pos = p.text_document_position_params.position;
            let res = analyzed_cancellable(shared, uri, cancel)?
                .and_then(|v| definition(&v.doc, v.analysis.as_ref(), pos));
            to_json(res)
        }
        "textDocument/references" => {
            let p: ReferenceParams = decode_params(req.params)?;
            let uri = p.text_document_position.text_document.uri.as_str();
            let pos = p.text_document_position.position;
            let inc = p.context.include_declaration;
            let view = analyzed_cancellable(shared, uri, cancel)?;
            let res = match view {
                Some(v) => {
                    let ws = snapshot_workspace_context(shared)?;
                    workspace_references(&v.doc, v.analysis.as_ref(), pos, inc, &ws)
                }
                None => Vec::new(),
            };
            to_json(res)
        }
        "textDocument/completion" => {
            let p: CompletionParams = decode_params(req.params)?;
            let uri = p.text_document_position.text_document.uri.as_str();
            let pos = p.text_document_position.position;
            let res = analyzed_cancellable(shared, uri, cancel)?.map(|v| completion(&v, pos));
            to_json(res)
        }
        "textDocument/signatureHelp" => {
            let p: SignatureHelpParams = decode_params(req.params)?;
            let uri = p.text_document_position_params.text_document.uri.as_str();
            let pos = p.text_document_position_params.position;
            let res =
                analyzed_cancellable(shared, uri, cancel)?.and_then(|v| signature_help(&v, pos));
            to_json(res)
        }
        "textDocument/prepareRename" => {
            let p: TextDocumentPositionParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let res = match analyzed_cancellable(shared, uri, cancel)? {
                Some(v) => {
                    let ws = snapshot_workspace_context(shared)?;
                    prepare_rename_in_workspace(&v.doc, v.analysis.as_ref(), p.position, &ws)?
                }
                None => None,
            };
            to_json(res)
        }
        "textDocument/rename" => {
            let p: RenameParams = decode_params(req.params)?;
            let uri = p.text_document_position.text_document.uri.as_str();
            let pos = p.text_document_position.position;
            let v = analyzed_cancellable(shared, uri, cancel)?
                .ok_or_else(|| RequestError::failed("the document is not open"))?;
            let ws = snapshot_workspace_context(shared)?;
            let edit = rename_in_workspace(&v.doc, v.analysis.as_ref(), pos, &p.new_name, &ws)?;
            to_json(edit)
        }
        "textDocument/documentSymbol" => {
            let p: DocumentSymbolParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let res = current_doc_from(shared, uri)
                .map(|d| document_symbols(&d))
                .unwrap_or_default();
            to_json(res)
        }
        "textDocument/inlayHint" => {
            let p: InlayHintParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let res = analyzed_cancellable(shared, uri, cancel)?
                .map(|v| inlay_hints(&v.doc, v.analysis.as_ref(), Some(p.range)))
                .unwrap_or_default();
            to_json(res)
        }
        "textDocument/semanticTokens/full" => {
            let p: SemanticTokensParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let res = analyzed_cancellable(shared, uri, cancel)?
                .map(|v| semantic_tokens(&v.doc, v.analysis.as_ref(), None))
                .unwrap_or_default();
            to_json(res)
        }
        "textDocument/semanticTokens/range" => {
            let p: SemanticTokensRangeParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let res = analyzed_cancellable(shared, uri, cancel)?
                .map(|v| semantic_tokens(&v.doc, v.analysis.as_ref(), Some(p.range)))
                .unwrap_or_default();
            to_json(res)
        }
        "textDocument/formatting" => {
            let p: DocumentFormattingParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let doc = current_doc_from(shared, uri)
                .ok_or_else(|| RequestError::failed("the document is not open"))?;
            let edits = format_document(&doc, None)?;
            to_json(edits)
        }
        "textDocument/rangeFormatting" => {
            let p: DocumentRangeFormattingParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let doc = current_doc_from(shared, uri)
                .ok_or_else(|| RequestError::failed("the document is not open"))?;
            let edits = format_document(&doc, Some(p.range))?;
            to_json(edits)
        }
        "textDocument/codeAction" => {
            let p: CodeActionParams = decode_params(req.params)?;
            let uri = p.text_document.uri.as_str();
            let res = analyzed_cancellable(shared, uri, cancel)?
                .map(|v| {
                    code_actions(
                        &v.doc,
                        v.analysis.as_ref(),
                        p.range,
                        p.context.only.as_deref(),
                    )
                })
                .unwrap_or_default();
            to_json(res)
        }
        "workspace/symbol" => {
            let p: WorkspaceSymbolParams = decode_params(req.params)?;
            let (open_docs, root) = {
                let (lock, _) = shared;
                let st = lock
                    .lock()
                    .map_err(|_| RequestError::failed("server state lock poisoned"))?;
                (
                    st.docs.values().cloned().collect::<Vec<_>>(),
                    st.opts.root.clone(),
                )
            };
            let mut cache = ws_symbols
                .lock()
                .map_err(|_| RequestError::failed("workspace symbol cache lock poisoned"))?;
            let syms = cache.query(&open_docs, root.as_deref(), &p.query)?;
            to_json(syms)
        }
        "workspace/textDocumentContent" => {
            #[derive(Deserialize)]
            struct TextDocContentParams {
                uri: String,
            }
            let p: TextDocContentParams = decode_params(req.params)?;
            let pkg = parse_pkg_uri(&p.uri).ok_or_else(|| {
                RequestError::invalid_params(format!("{} is not a {PKG_SCHEME} URI", p.uri))
            })?;
            let text = pkg
                .read_text()
                .map_err(|e| RequestError::failed(format!("{}: {e}", p.uri)))?;
            Ok(json!({ "text": text }))
        }
        other => Err(RequestError {
            code: ErrorCode::MethodNotFound as i32,
            message: format!("method not found: {other}"),
        }),
    }
}

fn reap_finished_handles(handles: &mut Vec<thread::JoinHandle<()>>) {
    let mut i = 0usize;
    while i < handles.len() {
        if handles[i].is_finished() {
            let h = handles.swap_remove(i);
            let _ = h.join();
        } else {
            i += 1;
        }
    }
}

fn decode_params<T: serde::de::DeserializeOwned>(params: Value) -> Result<T, RequestError> {
    serde_json::from_value(params).map_err(|e| RequestError::invalid_params(e.to_string()))
}

fn to_json<T: serde::Serialize>(val: T) -> Result<Value, RequestError> {
    serde_json::to_value(val).map_err(|e| RequestError::failed(e.to_string()))
}

// ============================================================================
// Transport Entry Points: --stdio and --port (TCP)
// ============================================================================

/// Serves one LSP 3.18 client over stdin/stdout (`--stdio`).
pub fn serve_stdio(opts: Options) -> Result<(), LspError> {
    let (conn, io_threads) = Connection::stdio();
    let mut server = LspServer::new(opts);
    let res = server.serve_connection(&conn);
    drop(conn);
    io_threads
        .join()
        .map_err(|e| LspError::Protocol(e.to_string()))?;
    res
}

/// Listens on `127.0.0.1:<opts.port>` and serves every connecting TCP client
/// concurrently with its own isolated [`LspServer`].
pub fn serve_tcp(opts: Options) -> Result<(), LspError> {
    if opts.port == 0 {
        return Err(LspError::InvalidOptions(
            "serve_tcp requires a non-zero port".to_owned(),
        ));
    }
    let listener = TcpListener::bind(("127.0.0.1", opts.port))?;
    serve_listener(listener, opts)
}

#[derive(Default)]
struct TcpClientRegistry {
    streams: Mutex<HashMap<u64, TcpStream>>,
}

impl TcpClientRegistry {
    fn register(&self, id: u64, stream: &TcpStream) {
        if let Ok(cloned) = stream.try_clone()
            && let Ok(mut map) = self.streams.lock()
        {
            map.insert(id, cloned);
        }
    }

    fn unregister(&self, id: u64) {
        if let Ok(mut map) = self.streams.lock() {
            map.remove(&id);
        }
    }

    fn shutdown_all(&self) {
        let streams: Vec<TcpStream> = match self.streams.lock() {
            Ok(mut map) => map.drain().map(|(_, s)| s).collect(),
            Err(_) => Vec::new(),
        };
        for stream in streams {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }

    #[cfg(test)]
    fn active_count(&self) -> usize {
        self.streams.lock().map_or(0, |m| m.len())
    }
}

struct TcpClientGuard {
    registry: Arc<TcpClientRegistry>,
    id: u64,
}

impl Drop for TcpClientGuard {
    fn drop(&mut self) {
        self.registry.unregister(self.id);
    }
}

/// Accepts TCP clients on `listener`, serving each concurrently in its own thread
/// with an independent [`LspServer`] bridged via [`Connection::memory()`].
///
/// Tracks active client streams in a shared registry, reaps completed client
/// threads on each accept, logs client errors to stderr, and shuts down all
/// active client streams cleanly before joining remaining threads on exit.
pub fn serve_listener(listener: TcpListener, opts: Options) -> Result<(), LspError> {
    let registry = Arc::new(TcpClientRegistry::default());
    let mut handles: Vec<thread::JoinHandle<()>> = Vec::new();

    for (idx, incoming) in listener.incoming().enumerate() {
        reap_finished_handles(&mut handles);
        let stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                registry.shutdown_all();
                for h in handles {
                    let _ = h.join();
                }
                return Err(LspError::Io(e));
            }
        };
        let client_id = (idx as u64) + 1;
        registry.register(client_id, &stream);
        let client_registry = Arc::clone(&registry);
        let client_opts = opts.clone();
        handles.push(thread::spawn(move || {
            let _guard = TcpClientGuard {
                registry: client_registry,
                id: client_id,
            };
            if let Err(err) = serve_tcp_stream(stream, client_opts) {
                eprintln!("hi-lsp: TCP client #{client_id} error: {err}");
            }
        }));
    }

    registry.shutdown_all();
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

/// Bridges one [`TcpStream`] onto an [`lsp_server::Connection`] and drives an
/// [`LspServer`] session on it until EOF or `exit`.
pub fn serve_tcp_stream(stream: TcpStream, opts: Options) -> Result<(), LspError> {
    let read_stream = stream.try_clone()?;
    let shutdown_stream = stream.try_clone()?;
    let mut write_stream = stream;
    let (server_conn, bridge_conn) = Connection::memory();

    let reader = thread::spawn(move || {
        let mut buf = BufReader::new(read_stream);
        while let Ok(Some(msg)) = Message::read(&mut buf) {
            let is_exit = matches!(&msg, Message::Notification(n) if n.method == "exit");
            if bridge_conn.sender.send(msg).is_err() {
                break;
            }
            if is_exit {
                break;
            }
        }
    });

    let writer = thread::spawn(move || {
        for msg in &bridge_conn.receiver {
            if msg.write(&mut write_stream).is_err() {
                break;
            }
        }
    });

    let mut server = LspServer::new(opts);
    let res = server.serve_connection(&server_conn);
    drop(server_conn);
    let _ = shutdown_stream.shutdown(Shutdown::Both);
    let _ = reader.join();
    let _ = writer.join();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcp_client_registry_tracks_reaps_and_shuts_down_active_streams() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let registry = Arc::new(TcpClientRegistry::default());
        let mut handles: Vec<thread::JoinHandle<()>> = Vec::new();

        // Spawn an idle client that stays open until shutdown_all() closes its stream.
        let mut peer = TcpStream::connect(addr).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let (server_stream, _) = listener.accept().unwrap();

        registry.register(1, &server_stream);
        assert_eq!(registry.active_count(), 1);
        let reg_clone = Arc::clone(&registry);
        handles.push(thread::spawn(move || {
            let _guard = TcpClientGuard {
                registry: reg_clone,
                id: 1,
            };
            let _ = serve_tcp_stream(server_stream, Options::default());
        }));

        // Shut down all active streams cleanly and verify the client thread exits & is reaped.
        registry.shutdown_all();
        assert_eq!(registry.active_count(), 0);
        for h in handles.drain(..) {
            h.join().expect("client thread exits cleanly after shutdown_all");
        }

        // Verify the peer sees EOF cleanly.
        let mut reader = BufReader::new(&mut peer);
        assert!(matches!(Message::read(&mut reader), Ok(None) | Err(_)));
    }

    #[test]
    fn reap_finished_handles_reclaims_completed_threads() {
        let mut handles = vec![
            thread::spawn(|| {}),
            thread::spawn(|| {}),
            thread::spawn(|| {}),
        ];
        let deadline = Instant::now() + Duration::from_secs(5);
        while !handles.is_empty() && Instant::now() < deadline {
            reap_finished_handles(&mut handles);
            if !handles.is_empty() {
                thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(handles.is_empty(), "all finished handles must be reaped");
    }
}
