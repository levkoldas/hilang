//! `hi-lsp` — State-of-the-art Language Server Protocol (LSP 3.18) server for HILANG.
//!
//! Built on `lsp-server` and `lsp-types`, powered by `hi-syntax`, `hi-core`,
//! `hi-kernel`, `hi-compiler`, and `hi-build`:
//! - Dual transport: `--stdio` ([`serve_stdio`]) and concurrent multi-client TCP
//!   `--port` ([`serve_tcp`] / [`serve_listener`]), plus direct in-memory
//!   [`LspServer`] state machine testable over [`lsp_server::Connection::memory()`].
//! - Full UTF-16 position conversion ([`utf16_to_byte`], [`byte_to_utf16`]) and
//!   incremental document synchronization (`TextDocumentSyncKind::INCREMENTAL`).
//! - Diagnostics merging `hi_syntax`, `hi_compiler::Program::frontend`, coverage,
//!   open proof obligations, `//!` proof notes, package policy (`E.PACKAGES`), and
//!   `hi_compiler::lint`.
//! - Hover (type signature, effect row, grade, contracts, doc comments, and proof
//!   obligation discharge status), definition, references, document & workspace
//!   symbols, completion (`.`, `:`, locals, decls, builtins, stdlib, keywords),
//!   signature help, prepareRename & capture-safe rename, LCS-diff formatting and
//!   range formatting, lint quickfix & `source.fixAll` code actions, inlay hints,
//!   semantic tokens (full & range), and LSP 3.18 `workspace/textDocumentContent`
//!   for `hipkg:///<pkg>/<rel>?workspace=<dir>` virtual documents.

pub mod analysis;
pub mod features;
pub mod position;
pub mod semantic;
pub mod server;

pub use analysis::{
    Analysis, BufferOverlay, DocView, Document, LintFinding, SourceFile, analyze,
    analyze_with_overlays, lint_code,
};
pub use features::{RequestError, WorkspaceSymbolCache};
pub use position::{
    PKG_SCHEME, PkgFile, TextCursor, apply_incremental_edit, byte_to_utf16, fuzzy_match,
    ident_end, ident_start, last_segment, offset_to_position, parse_pkg_uri, path_to_uri,
    position_to_offset, range_from_offsets, span_to_range, uri_to_path, utf16_len, utf16_to_byte,
    word_at,
};
pub use semantic::{
    MOD_DECLARATION, MOD_DEFINITION, MOD_DEPRECATED, MOD_READONLY, SemanticIndex, Symbol,
    SymbolKindTag, TOK_COMMENT, TOK_CONTRACT, TOK_EFFECT, TOK_FUNCTION, TOK_GHOST, TOK_GRADE,
    TOK_KEYWORD, TOK_NAMESPACE, TOK_NUMBER, TOK_PARAMETER, TOK_PROOF, TOK_STRING, TOK_TYPE,
    TOK_VARIABLE, proof_state, semantic_tokens_legend, signature, signature_label,
};
pub use server::{
    DEFAULT_DEBOUNCE, LspError, LspServer, Options, serve_listener, serve_stdio, serve_tcp,
    serve_tcp_stream, server_capabilities,
};
