//! HILANG v2 surface syntax front end:
//! - UTF-8 validation & NFC normalization (`normalize`)
//! - Zero-copy-friendly lexer with layer-1 offside layout (`lex`, `lex_recover`)
//! - Hand-written recursive-descent / Pratt parser with layer-2 layout contexts
//!   and declaration-level error recovery (`parse`, `parse_recover`)
//! - Parallel corpus parsing via Rayon (`parse_many_parallel`)
//! - Deterministic, idempotent source formatter (`format`)
//! - Exhaustive span-ignoring structural equality (`tree_diff`)
//! - Hygienic macro expander (`expand`, `module_macros`)
//! - Canonical CST codec (`encode`, `decode`, `content_hash`)

pub mod capsess;
pub mod codec;
pub mod cst;
pub mod equal;
pub mod errors;
pub mod expand;
pub mod expr;
pub mod formatter;
pub mod formula;
pub mod lexer;
pub mod nfc;
pub mod parser;
pub mod types;

use hi_hash::Hash;
use rayon::prelude::*;

pub use capsess::{format_cap, format_session};
pub use codec::{CST_MAGIC, CodecError, content_hash, decode, encode};
pub use cst::{
    AttrArg, Attribute, Binder, BinderKind, CAP_ROLES, CapType, Clause, Comment, CommentKind,
    Contract, ContractKind, CtorDecl, DECL_KEYWORDS, Decl, DeclKind, EFFECTFUL_ARROW, Expr,
    ExprKind, Field, FieldInit, File, FlowClause, Formula, FormulaKind, GradeExpr, GradeKind,
    Label, LitKind, MatchCase, OpDecl, Pattern, PatternKind, Proof, ProofKind, Rights, Row,
    RowKind, SessionBranch, SessionKind, SessionType, Tactic, Token, TokenKind, TypeExpr, TypeKind,
};
pub use equal::tree_diff;
pub use errors::{ErrorList, SyntaxError, SyntaxErrorData, error_at, line_column};
pub use expand::{Macro, expand, module_macros};
pub use formatter::{format, format_binder, format_binders, format_inline, format_type};
pub use formula::{is_comparison, is_connective};
pub use lexer::{KEYWORDS, is_keyword, keywords, lex, lex_recover};
pub use nfc::normalize;
pub use parser::{ParseOutput, parse, parse_recover};

/// Parses a slice of `(source_bytes, file_hash)` pairs in parallel using Rayon,
/// preserving the input order.
pub fn parse_many_parallel(inputs: &[(&[u8], Hash)]) -> Vec<Result<File, ErrorList>> {
    inputs
        .par_iter()
        .map(|&(src, hash)| parse(src, hash))
        .collect()
}
