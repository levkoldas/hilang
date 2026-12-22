//! Concrete Syntax Tree (CST) and lexical token types for HILANG.

use std::fmt;

use hi_base::{Mult, Span};
use hi_hash::Hash;
use serde::{Deserialize, Serialize};

/// The root of a parsed HILANG source file.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct File {
    pub module: String,
    pub module_span: Span,
    pub decls: Vec<Decl>,
    pub spans: Vec<Span>,
    pub file_hash: Hash,
    pub comments: Vec<Comment>,
    pub proof_notes: Vec<String>,
    pub attributes: Vec<Attribute>,
    /// NFC-normalized source bytes.
    pub source: Vec<u8>,
}

/// Classifies a lexical token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TokenKind {
    Eof = 0,
    Ident = 1,
    QIdent = 2,
    Int = 3,
    Float = 4,
    String = 5,
    Char = 6,
    Keyword = 7,
    Symbol = 8,
    Comment = 9,
    DocComment = 10,
    ProofNote = 11,
    Newline = 12,
    Indent = 13,
    Dedent = 14,
    Invalid = 15,
}

impl TokenKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eof => "EOF",
            Self::Ident => "IDENT",
            Self::QIdent => "QIDENT",
            Self::Int => "INT",
            Self::Float => "FLOAT",
            Self::String => "STRING",
            Self::Char => "CHAR",
            Self::Keyword => "KEYWORD",
            Self::Symbol => "SYMBOL",
            Self::Comment => "COMMENT",
            Self::DocComment => "DOC",
            Self::ProofNote => "PROOFNOTE",
            Self::Newline => "NEWLINE",
            Self::Indent => "INDENT",
            Self::Dedent => "DEDENT",
            Self::Invalid => "INVALID",
        }
    }
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A lexical token carrying its text, normalized byte span, and 1-based line/column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
    pub span: Span,
    pub line: usize,
    pub column: usize,
}

impl Token {
    #[inline]
    pub fn is(&self, kind: TokenKind, text: &str) -> bool {
        self.kind == kind && self.text == text
    }
}

/// Top-level declaration forms of the surface grammar (15 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DeclKind {
    Import = 0,
    Effect = 1,
    Handler = 2,
    Data = 3,
    Type = 4,
    Fn = 5,
    Theorem = 6,
    Lemma = 7,
    Protocol = 8,
    Macro = 9,
    Instance = 10,
    Measure = 11,
    Structure = 12,
    Class = 13,
    Mutual = 14,
}

pub const DECL_KEYWORDS: [&str; 15] = [
    "import",
    "effect",
    "handler",
    "data",
    "type",
    "fn",
    "theorem",
    "lemma",
    "protocol",
    "macro",
    "instance",
    "measure",
    "structure",
    "class",
    "mutual",
];

impl DeclKind {
    pub const fn as_str(self) -> &'static str {
        DECL_KEYWORDS[self as usize]
    }
}

impl fmt::Display for DeclKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Uniform concrete-syntax declaration node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decl {
    pub kind: DeclKind,
    pub name: String,
    pub path: String,
    pub alias: String,
    pub hash: String,
    pub modifiers: Vec<String>,
    pub type_args: Vec<TypeExpr>,
    pub extends: Vec<TypeExpr>,
    pub binders: Vec<Binder>,
    pub result: Option<TypeExpr>,
    pub effect: Option<Row>,
    pub grade: Option<GradeExpr>,
    pub contracts: Vec<Contract>,
    pub body: Option<Expr>,
    pub proof: Option<Proof>,
    pub where_decls: Vec<Decl>,
    pub ops: Vec<OpDecl>,
    pub ctors: Vec<CtorDecl>,
    pub clauses: Vec<Clause>,
    pub fields: Vec<Field>,
    pub attributes: Vec<Attribute>,
    pub docs: Vec<String>,
    pub notes: Vec<String>,
    pub span: Span,
}

impl Decl {
    pub fn empty(kind: DeclKind) -> Self {
        Self {
            kind,
            name: String::new(),
            path: String::new(),
            alias: String::new(),
            hash: String::new(),
            modifiers: Vec::new(),
            type_args: Vec::new(),
            extends: Vec::new(),
            binders: Vec::new(),
            result: None,
            effect: None,
            grade: None,
            contracts: Vec::new(),
            body: None,
            proof: None,
            where_decls: Vec::new(),
            ops: Vec::new(),
            ctors: Vec::new(),
            clauses: Vec::new(),
            fields: Vec::new(),
            attributes: Vec::new(),
            docs: Vec::new(),
            notes: Vec::new(),
            span: Span::ZERO,
        }
    }
}

/// Distinguishes ordinary, implicit, and instance binders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum BinderKind {
    #[default]
    Explicit = 0,
    Implicit = 1,
    Instance = 2,
}

/// One parameter binding with an optional QTT multiplicity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Binder {
    pub kind: BinderKind,
    pub mult: Mult,
    pub mult_given: bool,
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

/// The `name` of a `TypeKind::Arrow` written `=>` (default effectful arrow).
pub const EFFECTFUL_ARROW: &str = "=>";

/// Concrete-syntax type forms (19 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TypeKind {
    Name = 0,
    Universe = 1,
    Prop = 2,
    SProp = 3,
    Refine = 4,
    Arrow = 5,
    Sigma = 6,
    Mult = 7,
    Computation = 8,
    Graded = 9,
    Paren = 10,
    Cap = 11,
    Sess = 12,
    Sum = 13,
    Lens = 14,
    App = 15,
    Lit = 16,
    Op = 17,
    Forall = 18,
}

impl TypeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Name => "name",
            Self::Universe => "universe",
            Self::Prop => "prop",
            Self::SProp => "sprop",
            Self::Refine => "refine",
            Self::Arrow => "arrow",
            Self::Sigma => "sigma",
            Self::Mult => "mult",
            Self::Computation => "computation",
            Self::Graded => "graded",
            Self::Paren => "paren",
            Self::Cap => "cap",
            Self::Sess => "sess",
            Self::Sum => "sum",
            Self::Lens => "lens",
            Self::App => "app",
            Self::Lit => "lit",
            Self::Op => "op",
            Self::Forall => "forall",
        }
    }
}

impl fmt::Display for TypeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Concrete-syntax type expression.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeExpr {
    pub kind: TypeKind,
    pub name: String,
    pub args: Vec<TypeExpr>,
    pub mult: Mult,
    pub universe: usize,
    pub binder: Option<Box<Binder>>,
    pub binders: Vec<Binder>,
    pub result: Option<Box<TypeExpr>>,
    pub left: Option<Box<TypeExpr>>,
    pub right: Option<Box<TypeExpr>>,
    pub row: Option<Row>,
    pub grade: Option<GradeExpr>,
    pub pred: Option<Formula>,
    pub cap: Option<CapType>,
    pub span: Span,
}

impl TypeExpr {
    pub fn empty(kind: TypeKind, span: Span) -> Self {
        Self {
            kind,
            name: String::new(),
            args: Vec::new(),
            mult: Mult::Erased,
            universe: 0,
            binder: None,
            binders: Vec::new(),
            result: None,
            left: None,
            right: None,
            row: None,
            grade: None,
            pred: None,
            cap: None,
            span,
        }
    }
}

/// Distinguishes an explicit effect row, a row variable, and the empty row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RowKind {
    Set = 0,
    Var = 1,
    Empty = 2,
}

/// An effect row: `{label, ... | tail}`, `ρ`, or `∅`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row {
    pub kind: RowKind,
    pub name: String,
    pub tail: String,
    pub items: Vec<Label>,
    pub span: Span,
}

/// A single effect label, optionally applied to type arguments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Label {
    pub name: String,
    pub args: Vec<TypeExpr>,
    pub span: Span,
}

/// Grade expression forms (9 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GradeKind {
    Int = 0,
    Var = 1,
    Inf = 2,
    Add = 3,
    Mul = 4,
    Ceil = 5,
    Min = 6,
    Max = 7,
    Sub = 8,
}

/// A grade expression from the quantitative grade algebra.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GradeExpr {
    pub kind: GradeKind,
    pub value: u64,
    pub name: String,
    pub args: Vec<GradeExpr>,
    pub term: Option<Box<Expr>>,
    pub span: Span,
}

impl GradeExpr {
    pub fn empty(kind: GradeKind, span: Span) -> Self {
        Self {
            kind,
            value: 0,
            name: String::new(),
            args: Vec::new(),
            term: None,
            span,
        }
    }
}

/// Declaration and function contract kinds (14 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ContractKind {
    Requires = 0,
    Ensures = 1,
    Decreases = 2,
    TerminationBy = 3,
    DecreasingBy = 4,
    Allocation = 5,
    Stack = 6,
    Flow = 7,
    ConstantTime = 8,
    ProofBudget = 9,
    Solver = 10,
    NoRace = 11,
    NoSyscall = 12,
    NoAlloc = 13,
}

impl ContractKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Requires => "requires",
            Self::Ensures => "ensures",
            Self::Decreases => "decreases",
            Self::TerminationBy => "termination_by",
            Self::DecreasingBy => "decreasing_by",
            Self::Allocation => "allocation",
            Self::Stack => "stack",
            Self::Flow => "flow",
            Self::ConstantTime => "constant_time",
            Self::ProofBudget => "proof_budget",
            Self::Solver => "solver",
            Self::NoRace => "no_race",
            Self::NoSyscall => "no_syscall",
            Self::NoAlloc => "no_alloc",
        }
    }

    pub fn from_keyword(s: &str) -> Option<Self> {
        match s {
            "requires" => Some(Self::Requires),
            "ensures" => Some(Self::Ensures),
            "decreases" => Some(Self::Decreases),
            "termination_by" => Some(Self::TerminationBy),
            "decreasing_by" => Some(Self::DecreasingBy),
            "allocation" => Some(Self::Allocation),
            "stack" => Some(Self::Stack),
            "flow" => Some(Self::Flow),
            "constant_time" => Some(Self::ConstantTime),
            "proof_budget" => Some(Self::ProofBudget),
            "solver" => Some(Self::Solver),
            "no_race" => Some(Self::NoRace),
            "no_syscall" => Some(Self::NoSyscall),
            "no_alloc" => Some(Self::NoAlloc),
            _ => None,
        }
    }
}

impl fmt::Display for ContractKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured information-flow contract clause (§1.2):
/// `source (: source_label)? arrow sink (: sink_label)?`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlowClause {
    pub source: String,
    pub source_span: Span,
    pub source_label: String,
    pub source_label_span: Span,
    pub arrow: String,
    pub arrow_span: Span,
    pub sink: String,
    pub sink_span: Span,
    pub sink_label: String,
    pub sink_label_span: Span,
    pub span: Span,
}

impl FlowClause {
    /// Renders the canonical surface text of this flow clause.
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&self.source);
        if !self.source_label.is_empty() {
            out.push_str(" : ");
            out.push_str(&self.source_label);
        }
        out.push(' ');
        out.push_str(&self.arrow);
        out.push(' ');
        out.push_str(&self.sink);
        if !self.sink_label.is_empty() {
            out.push_str(" : ");
            out.push_str(&self.sink_label);
        }
        out
    }
}

/// One contract annotation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contract {
    pub kind: ContractKind,
    pub pred: Option<Formula>,
    pub text: String,
    pub term: Option<Expr>,
    pub tactics: Vec<Tactic>,
    pub grade: Option<GradeExpr>,
    pub values: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<FlowClause>,
    pub span: Span,
}

impl Contract {
    pub fn empty(kind: ContractKind, span: Span) -> Self {
        Self {
            kind,
            pred: None,
            text: String::new(),
            term: None,
            tactics: Vec::new(),
            grade: None,
            values: Vec::new(),
            flow: None,
            span,
        }
    }
}

/// A single `@[name(arg, ...)]` annotation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attribute {
    pub name: String,
    pub args: Vec<AttrArg>,
    pub span: Span,
}

/// One attribute argument, `name` or `name(v, …)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttrArg {
    pub name: String,
    pub values: Vec<String>,
    pub value_spans: Vec<Span>,
    pub span: Span,
}

/// Distinguishes line, block, documentation, and proof-note comments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CommentKind {
    Line = 0,
    Block = 1,
    Doc = 2,
    ProofNote = 3,
}

/// Preserved source trivia comment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Comment {
    pub kind: CommentKind,
    pub text: String,
    pub span: Span,
}

/// An operation signature inside an effect declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpDecl {
    pub name: String,
    pub ty: TypeExpr,
    pub span: Span,
}

/// A constructor signature inside a data declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtorDecl {
    pub name: String,
    pub ty: TypeExpr,
    pub span: Span,
}

/// A handler clause, instance method definition, or class default method.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clause {
    pub name: String,
    pub patterns: Vec<Pattern>,
    pub body: Expr,
    pub span: Span,
}

/// A named field of a structure, class, or protocol declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Field {
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub session: Option<SessionType>,
    pub span: Span,
}

/// Pattern forms (7 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PatternKind {
    Ident = 0,
    Wildcard = 1,
    Literal = 2,
    Ctor = 3,
    Tuple = 4,
    Inl = 5,
    Inr = 6,
}

/// A concrete-syntax pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pattern {
    pub kind: PatternKind,
    pub name: String,
    pub lit: LitKind,
    pub args: Vec<Pattern>,
    pub span: Span,
}

/// One arm of a `match` expression.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchCase {
    pub patterns: Vec<Pattern>,
    pub body: Expr,
    pub span: Span,
}

/// Expression forms (40 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ExprKind {
    Ident = 0,
    Lit = 1,
    Lambda = 2,
    App = 3,
    Let = 4,
    If = 5,
    Match = 6,
    By = 7,
    Atomic = 8,
    Handle = 9,
    Perform = 10,
    Resume = 11,
    Throw = 12,
    Drop = 13,
    Revise = 14,
    Revoke = 15,
    Comptime = 16,
    Quote = 17,
    Unquote = 18,
    Borrow = 19,
    Consume = 20,
    Region = 21,
    As = 22,
    Field = 23,
    Cast = 24,
    Tuple = 25,
    Inl = 26,
    Inr = 27,
    Refl = 28,
    Assume = 29,
    Tick = 30,
    Synchronous = 31,
    Block = 32,
    Op = 33,
    Unary = 34,
    Bind = 35,
    Pure = 36,
    Record = 37,
    Type = 38,
    TypeArg = 39,
}

impl ExprKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ident => "ident",
            Self::Lit => "lit",
            Self::Lambda => "lambda",
            Self::App => "app",
            Self::Let => "let",
            Self::If => "if",
            Self::Match => "match",
            Self::By => "by",
            Self::Atomic => "atomic",
            Self::Handle => "handle",
            Self::Perform => "perform",
            Self::Resume => "resume",
            Self::Throw => "throw",
            Self::Drop => "drop",
            Self::Revise => "revise",
            Self::Revoke => "revoke",
            Self::Comptime => "comptime",
            Self::Quote => "quote",
            Self::Unquote => "unquote",
            Self::Borrow => "borrow",
            Self::Consume => "consume",
            Self::Region => "region",
            Self::As => "as",
            Self::Field => "field",
            Self::Cast => "cast",
            Self::Tuple => "tuple",
            Self::Inl => "inl",
            Self::Inr => "inr",
            Self::Refl => "refl",
            Self::Assume => "assume",
            Self::Tick => "tick",
            Self::Synchronous => "synchronous",
            Self::Block => "block",
            Self::Op => "op",
            Self::Unary => "unary",
            Self::Bind => "bind",
            Self::Pure => "pure",
            Self::Record => "record",
            Self::Type => "type",
            Self::TypeArg => "type-arg",
        }
    }
}

impl fmt::Display for ExprKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Literal atom classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum LitKind {
    #[default]
    Int = 0,
    Float = 1,
    String = 2,
    Char = 3,
    Bool = 4,
}

/// Concrete-syntax expression node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
    pub name: String,
    pub text: String,
    pub lit: LitKind,
    pub mult: Mult,
    pub binders: Vec<Binder>,
    pub fn_expr: Option<Box<Expr>>,
    pub args: Vec<Expr>,
    pub value: Option<Box<Expr>>,
    pub body: Option<Box<Expr>>,
    pub then_branch: Option<Box<Expr>>,
    pub else_branch: Option<Box<Expr>>,
    pub scrut: Option<Box<Expr>>,
    pub cases: Vec<MatchCase>,
    pub ty: Option<TypeExpr>,
    pub tactics: Vec<Tactic>,
    pub pred: Option<Formula>,
    pub inits: Vec<FieldInit>,
}

impl Expr {
    pub fn empty(kind: ExprKind, span: Span) -> Self {
        Self {
            kind,
            span,
            name: String::new(),
            text: String::new(),
            lit: LitKind::Int,
            mult: Mult::Erased,
            binders: Vec::new(),
            fn_expr: None,
            args: Vec::new(),
            value: None,
            body: None,
            then_branch: None,
            else_branch: None,
            scrut: None,
            cases: Vec::new(),
            ty: None,
            tactics: Vec::new(),
            pred: None,
            inits: Vec::new(),
        }
    }
}

/// One `name := value` initializer in a record construction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldInit {
    pub name: String,
    pub value: Expr,
    pub span: Span,
}

/// Distinguishes tactic blocks from term proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ProofKind {
    Tactic = 0,
    Term = 1,
}

/// Right-hand side of a theorem, lemma, or law.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proof {
    pub kind: ProofKind,
    pub tactics: Vec<Tactic>,
    pub term: Option<Expr>,
    pub span: Span,
}

/// A proof tactic invocation: `IDENT tactic_arg*`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tactic {
    pub name: String,
    pub args: Vec<String>,
    pub terms: Vec<Expr>,
    pub span: Span,
}

/// Refinement logic formula forms (10 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum FormulaKind {
    Var = 0,
    Int = 1,
    Bool = 2,
    App = 3,
    Unary = 4,
    Binary = 5,
    Quant = 6,
    String = 7,
    Char = 8,
    Float = 9,
}

impl FormulaKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Var => "var",
            Self::Int => "int",
            Self::Bool => "bool",
            Self::App => "app",
            Self::Unary => "unary",
            Self::Binary => "binary",
            Self::Quant => "quant",
            Self::String => "string",
            Self::Char => "char",
            Self::Float => "float",
        }
    }
}

impl fmt::Display for FormulaKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A parsed refinement predicate or a term inside one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Formula {
    pub kind: FormulaKind,
    pub op: String,
    pub name: String,
    pub vars: Vec<String>,
    pub domain: Option<Box<TypeExpr>>,
    pub bound_op: String,
    pub bound: Option<Box<Formula>>,
    pub args: Vec<Formula>,
    pub span: Span,
}

impl Formula {
    pub fn empty(kind: FormulaKind, span: Span) -> Self {
        Self {
            kind,
            op: String::new(),
            name: String::new(),
            vars: Vec::new(),
            domain: None,
            bound_op: String::new(),
            bound: None,
            args: Vec::new(),
            span,
        }
    }
}

/// Bitmask of capability authorities (`R | W | X`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Rights(pub u8);

impl Rights {
    pub const NONE: Self = Self(0);
    pub const READ: Self = Self(1 << 0);
    pub const WRITE: Self = Self(1 << 1);
    pub const EXEC: Self = Self(1 << 2);
    pub const ALL: Self = Self(Self::READ.0 | Self::WRITE.0 | Self::EXEC.0);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for Rights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return f.write_str("0");
        }
        let mut first = true;
        for (bit, label) in [(Self::READ, "R"), (Self::WRITE, "W"), (Self::EXEC, "X")] {
            if self.contains(bit) {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(label)?;
                first = false;
            }
        }
        Ok(())
    }
}

/// Pony-style reference capability roles.
pub const CAP_ROLES: [&str; 6] = ["iso", "trn", "ref", "val", "box", "tag"];

/// `cap<Resource(Index…), Rights, Role>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapType {
    pub resource: String,
    pub index: Vec<TypeExpr>,
    pub rights: Rights,
    pub has_rights: bool,
    pub role: String,
}

/// Local session type forms (7 kinds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SessionKind {
    End = 0,
    Send = 1,
    Recv = 2,
    Select = 3,
    Offer = 4,
    Rec = 5,
    Var = 6,
}

/// A local session type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionType {
    pub kind: SessionKind,
    pub peer: String,
    pub payload: Option<Box<TypeExpr>>,
    pub next: Option<Box<SessionType>>,
    pub branches: Vec<SessionBranch>,
    pub name: String,
    pub span: Span,
}

impl SessionType {
    pub fn empty(kind: SessionKind, span: Span) -> Self {
        Self {
            kind,
            peer: String::new(),
            payload: None,
            next: None,
            branches: Vec::new(),
            name: String::new(),
            span,
        }
    }
}

/// One labelled branch of a session choice (`⊕` or `&`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionBranch {
    pub label: String,
    pub body: SessionType,
    pub span: Span,
}
