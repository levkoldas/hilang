//! Complete CORE abstract syntax tree, types, helper constructors, substitution,
//! alpha-equivalence, and canonical diagnostics for the HILANG Trusted Computing Base.

use std::collections::BTreeMap;
use std::fmt;

use hi_base::{DetHashMap, DetHashSet, GradeOp, Mult, NodeId, Span, det_map, det_set};
use hi_hash::Hash;
use thiserror::Error;

// ---------------------------------------------------------------------------
// Kernel Errors & Diagnostics
// ---------------------------------------------------------------------------

/// Structured CORE diagnostic produced during kernel checking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreDiagnostic {
    pub code: String,
    pub span: Span,
    pub message: String,
}

impl CoreDiagnostic {
    pub fn new(code: impl Into<String>, span: Span, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            span,
            message: message.into(),
        }
    }

    pub fn type_err(span: Span, message: impl Into<String>) -> Self {
        Self::new("core-type", span, message)
    }
}

impl fmt::Display for CoreDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.span.lo == 0 && self.span.hi == 0 {
            write!(f, "{}: {}", self.code, self.message)
        } else {
            write!(
                f,
                "{}@{}:{}: {}",
                self.code, self.span.lo, self.span.hi, self.message
            )
        }
    }
}

/// Top-level error returned by `hi-kernel`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KernelError {
    #[error("core: {0}")]
    Message(String),
    #[error("{0}")]
    Diag(CoreDiagnostic),
    #[error("core: wire format error: {0}")]
    Wire(String),
    #[error("core: certificate error: {0}")]
    Certificate(String),
    #[error("core: {decl}: {source}")]
    InDecl {
        decl: String,
        #[source]
        source: Box<KernelError>,
    },
}

impl KernelError {
    pub fn msg(s: impl Into<String>) -> Self {
        Self::Message(s.into())
    }

    pub fn type_err(span: Span, msg: impl Into<String>) -> Self {
        Self::Diag(CoreDiagnostic::type_err(span, msg))
    }

    pub fn wire(msg: impl Into<String>) -> Self {
        Self::Wire(msg.into())
    }

    pub fn cert(msg: impl Into<String>) -> Self {
        Self::Certificate(msg.into())
    }

    pub fn in_decl(decl: impl Into<String>, err: KernelError) -> Self {
        Self::InDecl {
            decl: decl.into(),
            source: Box::new(err),
        }
    }
}

impl From<hi_hash::CborError> for KernelError {
    fn from(e: hi_hash::CborError) -> Self {
        Self::Wire(e.to_string())
    }
}

// ---------------------------------------------------------------------------
// TermKind (all 40 variants, exact wire discriminants 0..=39)
// ---------------------------------------------------------------------------

/// Enumerates all 40 CORE term forms. Types are first-class terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum TermKind {
    #[default]
    Var = 0,
    Lit = 1,
    Unit = 2,
    Lam = 3,
    App = 4,
    Let = 5,
    If = 6,
    Match = 7,
    Prod = 8,
    Proj = 9,
    Inl = 10,
    Inr = 11,
    Perform = 12,
    Handle = 13,
    Resume = 14,
    NewRegion = 15,
    Reset = 16,
    Drop = 17,
    Borrow = 18,
    Proof = 19,
    Cast = 20,
    Assume = 21,
    Tick = 22,
    Atomic = 23,
    Prim = 24,
    Type = 25,
    Prop = 26,
    SProp = 27,
    Pi = 28,
    Sigma = 29,
    Refine = 30,
    Cap = 31,
    Sess = 32,
    Grade = 33,
    Row = 34,
    Sum = 35,
    Con = 36,
    Computation = 37,
    GradeAnn = 38,
    Mult = 39,
}

impl TermKind {
    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Var),
            1 => Some(Self::Lit),
            2 => Some(Self::Unit),
            3 => Some(Self::Lam),
            4 => Some(Self::App),
            5 => Some(Self::Let),
            6 => Some(Self::If),
            7 => Some(Self::Match),
            8 => Some(Self::Prod),
            9 => Some(Self::Proj),
            10 => Some(Self::Inl),
            11 => Some(Self::Inr),
            12 => Some(Self::Perform),
            13 => Some(Self::Handle),
            14 => Some(Self::Resume),
            15 => Some(Self::NewRegion),
            16 => Some(Self::Reset),
            17 => Some(Self::Drop),
            18 => Some(Self::Borrow),
            19 => Some(Self::Proof),
            20 => Some(Self::Cast),
            21 => Some(Self::Assume),
            22 => Some(Self::Tick),
            23 => Some(Self::Atomic),
            24 => Some(Self::Prim),
            25 => Some(Self::Type),
            26 => Some(Self::Prop),
            27 => Some(Self::SProp),
            28 => Some(Self::Pi),
            29 => Some(Self::Sigma),
            30 => Some(Self::Refine),
            31 => Some(Self::Cap),
            32 => Some(Self::Sess),
            33 => Some(Self::Grade),
            34 => Some(Self::Row),
            35 => Some(Self::Sum),
            36 => Some(Self::Con),
            37 => Some(Self::Computation),
            38 => Some(Self::GradeAnn),
            39 => Some(Self::Mult),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Var => "var",
            Self::Lit => "lit",
            Self::Unit => "unit",
            Self::Lam => "lam",
            Self::App => "app",
            Self::Let => "let",
            Self::If => "if",
            Self::Match => "match",
            Self::Prod => "prod",
            Self::Proj => "proj",
            Self::Inl => "inl",
            Self::Inr => "inr",
            Self::Perform => "perform",
            Self::Handle => "handle",
            Self::Resume => "resume",
            Self::NewRegion => "newregion",
            Self::Reset => "reset",
            Self::Drop => "drop",
            Self::Borrow => "borrow",
            Self::Proof => "proof",
            Self::Cast => "cast",
            Self::Assume => "assume",
            Self::Tick => "tick",
            Self::Atomic => "atomic",
            Self::Prim => "prim",
            Self::Type => "Type",
            Self::Prop => "Prop",
            Self::SProp => "SProp",
            Self::Pi => "Pi",
            Self::Sigma => "Sigma",
            Self::Refine => "refine",
            Self::Cap => "cap",
            Self::Sess => "sess",
            Self::Grade => "grade",
            Self::Row => "row",
            Self::Sum => "sum",
            Self::Con => "con",
            Self::Computation => "computation",
            Self::GradeAnn => "graded",
            Self::Mult => "mult",
        }
    }

    pub const fn is_type(self) -> bool {
        matches!(
            self,
            Self::Type
                | Self::Prop
                | Self::SProp
                | Self::Pi
                | Self::Sigma
                | Self::Refine
                | Self::Cap
                | Self::Sess
                | Self::Grade
                | Self::Row
                | Self::Sum
                | Self::Con
                | Self::Computation
                | Self::GradeAnn
                | Self::Mult
        )
    }
}

impl fmt::Display for TermKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------
// PatternKind (7 variants, exact wire discriminants 0..=6)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum PatternKind {
    #[default]
    Var = 0,
    Wildcard = 1,
    Literal = 2,
    Ctor = 3,
    Tuple = 4,
    Inl = 5,
    Inr = 6,
}

impl PatternKind {
    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Var),
            1 => Some(Self::Wildcard),
            2 => Some(Self::Literal),
            3 => Some(Self::Ctor),
            4 => Some(Self::Tuple),
            5 => Some(Self::Inl),
            6 => Some(Self::Inr),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// CompOp & LogicOp
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum CompOp {
    #[default]
    Le = 0,
    Lt = 1,
    Eq = 2,
    Ne = 3,
    Ge = 4,
    Gt = 5,
}

impl CompOp {
    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Le),
            1 => Some(Self::Lt),
            2 => Some(Self::Eq),
            3 => Some(Self::Ne),
            4 => Some(Self::Ge),
            5 => Some(Self::Gt),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Le => "≤",
            Self::Lt => "<",
            Self::Eq => "=",
            Self::Ne => "≠",
            Self::Ge => "≥",
            Self::Gt => ">",
        }
    }

    pub const fn negate(self) -> Self {
        match self {
            Self::Le => Self::Gt,
            Self::Lt => Self::Ge,
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Ge => Self::Lt,
            Self::Gt => Self::Le,
        }
    }

    pub const fn flip(self) -> Self {
        match self {
            Self::Le => Self::Ge,
            Self::Lt => Self::Gt,
            Self::Ge => Self::Le,
            Self::Gt => Self::Lt,
            other => other,
        }
    }
}

impl fmt::Display for CompOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum LogicOp {
    #[default]
    Atom = 0,
    And = 1,
    Or = 2,
    Not = 3,
    True = 4,
    False = 5,
    Forall = 6,
    Exists = 7,
}

impl LogicOp {
    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Atom),
            1 => Some(Self::And),
            2 => Some(Self::Or),
            3 => Some(Self::Not),
            4 => Some(Self::True),
            5 => Some(Self::False),
            6 => Some(Self::Forall),
            7 => Some(Self::Exists),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// ProofKind (all 13 variants, exact wire discriminants 0..=12)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum ProofKind {
    #[default]
    Refl = 0,
    Sym = 1,
    Trans = 2,
    Congr = 3,
    Assumption = 4,
    Smt = 5,
    Induction = 6,
    Simp = 7,
    Rewrite = 8,
    Exact = 9,
    Decrease = 10,
    Have = 11,
    Intro = 12,
}

impl ProofKind {
    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Refl),
            1 => Some(Self::Sym),
            2 => Some(Self::Trans),
            3 => Some(Self::Congr),
            4 => Some(Self::Assumption),
            5 => Some(Self::Smt),
            6 => Some(Self::Induction),
            7 => Some(Self::Simp),
            8 => Some(Self::Rewrite),
            9 => Some(Self::Exact),
            10 => Some(Self::Decrease),
            11 => Some(Self::Have),
            12 => Some(Self::Intro),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Refl => "refl",
            Self::Sym => "sym",
            Self::Trans => "trans",
            Self::Congr => "congr",
            Self::Assumption => "assumption",
            Self::Smt => "smt_cert",
            Self::Induction => "induction",
            Self::Simp => "simp",
            Self::Rewrite => "rewrite",
            Self::Exact => "exact",
            Self::Decrease => "decrease",
            Self::Have => "have",
            Self::Intro => "intro",
        }
    }
}

impl fmt::Display for ProofKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------
// Core AST Structures
// ---------------------------------------------------------------------------

/// ACUI effect row: sorted deduplicated labels and optional tail variable(s).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Row {
    pub labels: Vec<String>,
    pub tail: String,
    pub closed: bool,
}

impl Row {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn single(label: impl Into<String>) -> Self {
        Self {
            labels: vec![label.into()],
            tail: String::new(),
            closed: false,
        }
    }

    pub fn open(tail: impl Into<String>) -> Self {
        Self {
            labels: Vec::new(),
            tail: tail.into(),
            closed: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty() && self.tail.is_empty()
    }

    pub fn contains(&self, label: &str) -> bool {
        self.labels.iter().any(|l| l == label)
    }

    pub fn normalize(&self) -> Self {
        let mut labels = self.labels.clone();
        labels.sort();
        labels.dedup();
        Self {
            labels,
            tail: self.tail.clone(),
            closed: self.closed,
        }
    }

    pub fn canonical_key(&self) -> String {
        if self.labels.is_empty() && self.tail.is_empty() {
            String::new()
        } else {
            self.normalize().to_string()
        }
    }
}

impl fmt::Display for Row {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.labels.is_empty() && self.tail.is_empty() {
            return f.write_str("∅");
        }
        f.write_str("{")?;
        for (i, l) in self.labels.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            f.write_str(l)?;
        }
        if !self.tail.is_empty() {
            if !self.labels.is_empty() {
                f.write_str(", ")?;
            }
            write!(f, "|{}", self.tail)?;
        }
        f.write_str("}")
    }
}

/// Ordered semiring resource grade expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Grade {
    pub op: GradeOp,
    pub value: u64,
    pub name: String,
    pub args: Vec<Grade>,
    pub text: String,
}

impl Grade {
    pub fn zero() -> Self {
        Self {
            op: GradeOp::Zero,
            ..Self::default()
        }
    }

    pub fn one() -> Self {
        Self {
            op: GradeOp::One,
            ..Self::default()
        }
    }

    pub fn inf() -> Self {
        Self {
            op: GradeOp::Inf,
            ..Self::default()
        }
    }

    pub fn literal(value: u64) -> Self {
        Self {
            op: GradeOp::Literal,
            value,
            ..Self::default()
        }
    }

    pub fn is_default(&self) -> bool {
        self.op == GradeOp::Zero
            && self.value == 0
            && self.name.is_empty()
            && self.args.is_empty()
            && self.text.is_empty()
    }

    pub fn canonical_key(&self) -> String {
        if self.is_default() {
            String::new()
        } else {
            format!("[{self}]")
        }
    }
}

impl fmt::Display for Grade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.op {
            GradeOp::Zero => f.write_str("0"),
            GradeOp::One => f.write_str("1"),
            GradeOp::Inf => f.write_str("ω"),
            GradeOp::Add | GradeOp::Mul | GradeOp::Min | GradeOp::Max => {
                let op = match self.op {
                    GradeOp::Add => "+",
                    GradeOp::Mul => "*",
                    GradeOp::Min => "min",
                    GradeOp::Max => "max",
                    _ => unreachable!(),
                };
                write!(f, "{op}(")?;
                for (i, a) in self.args.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{a}")?;
                }
                f.write_str(")")
            }
            GradeOp::Ceil => write!(f, "⌈{}⌉", self.text),
            GradeOp::Var => {
                if self.name.is_empty() {
                    f.write_str(&self.text)
                } else {
                    f.write_str(&self.name)
                }
            }
            GradeOp::Literal => write!(f, "{}", self.value),
        }
    }
}

/// Affine/polynomial integer expression with sorted atom keys.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LinExpr {
    pub const_val: i64,
    pub coeff: BTreeMap<String, i64>,
    pub terms: Vec<Term>,
}

/// Formats an `i64` so that the formula parser reads it back cleanly
/// (since `9223372036854775808` overflows `i64`).
pub fn format_int(n: i64) -> String {
    if n == i64::MIN {
        "-9223372036854775807 - 1".to_string()
    } else {
        n.to_string()
    }
}

impl fmt::Display for LinExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let nonzero: Vec<(&String, &i64)> = self.coeff.iter().filter(|&(_, &c)| c != 0).collect();
        let mut first = true;
        if self.const_val != 0 || nonzero.is_empty() {
            f.write_str(&format_int(self.const_val))?;
            first = false;
        }
        for (k, &c) in nonzero {
            if !first {
                f.write_str(" + ")?;
            }
            first = false;
            match c {
                1 => f.write_str(k)?,
                -1 => write!(f, "-{k}")?,
                i64::MIN => write!(f, "({})*{k}", format_int(c))?,
                _ => write!(f, "{c}*{k}")?,
            }
        }
        Ok(())
    }
}

/// Proposition in the refinement logic.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Formula {
    pub kind: LogicOp,
    pub comp: CompOp,
    pub left: Option<LinExpr>,
    pub right: Option<LinExpr>,
    pub args: Vec<Formula>,
    pub var: String,
    pub text: String,
    pub span: Span,
}

impl Formula {
    pub fn true_f() -> Self {
        Self {
            kind: LogicOp::True,
            ..Self::default()
        }
    }

    pub fn false_f() -> Self {
        Self {
            kind: LogicOp::False,
            ..Self::default()
        }
    }

    pub fn atom(left: LinExpr, comp: CompOp, right: LinExpr) -> Self {
        Self {
            kind: LogicOp::Atom,
            comp,
            left: Some(left),
            right: Some(right),
            ..Self::default()
        }
    }
}

impl fmt::Display for Formula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            LogicOp::And | LogicOp::Or => {
                let op = if self.kind == LogicOp::And {
                    " ∧ "
                } else {
                    " ∨ "
                };
                f.write_str("(")?;
                for (i, a) in self.args.iter().enumerate() {
                    if i > 0 {
                        f.write_str(op)?;
                    }
                    write!(f, "{a}")?;
                }
                f.write_str(")")
            }
            LogicOp::Not => {
                if let Some(a) = self.args.first() {
                    write!(f, "¬{a}")
                } else {
                    f.write_str("¬")
                }
            }
            LogicOp::True => f.write_str("true"),
            LogicOp::False => f.write_str("false"),
            LogicOp::Forall | LogicOp::Exists => {
                if !self.text.is_empty() {
                    return f.write_str(&self.text);
                }
                let q = if self.kind == LogicOp::Forall {
                    "∀"
                } else {
                    "∃"
                };
                let lo = self
                    .left
                    .as_ref()
                    .map_or_else(|| "-∞".to_string(), ToString::to_string);
                let hi = self
                    .right
                    .as_ref()
                    .map_or_else(|| "∞".to_string(), ToString::to_string);
                let body = self
                    .args
                    .first()
                    .map_or_else(|| "true".to_string(), ToString::to_string);
                write!(f, "({q} {} ∈ [{lo}, {hi}], {body})", self.var)
            }
            LogicOp::Atom => {
                if !self.text.is_empty() {
                    return f.write_str(&self.text);
                }
                let l = self
                    .left
                    .as_ref()
                    .map_or_else(|| "0".to_string(), ToString::to_string);
                let r = self
                    .right
                    .as_ref()
                    .map_or_else(|| "0".to_string(), ToString::to_string);
                write!(f, "{l} {} {r}", self.comp)
            }
        }
    }
}

/// Kernel-admitted proof certificate record.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Certificate {
    pub version: u64,
    pub source: Hash,
    pub goal: Hash,
    pub solver: String,
    pub proof: Vec<u8>,
    pub checker: String,
    pub env_digest: Hash,
}

impl Certificate {
    pub fn content_hash(&self) -> Hash {
        crate::wire::certificate_hash(self)
    }
}

/// Kernel proof term.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Proof {
    pub kind: ProofKind,
    pub goal: String,
    pub args: Vec<Proof>,
    pub formula: String,
    pub tactic: String,
    pub cert: Option<Box<Certificate>>,
    pub span: Span,
}

/// Generated proof obligation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Obligation {
    pub id: u64,
    pub kind: String,
    pub goal: String,
    pub assumptions: Vec<String>,
    pub formula: Option<Formula>,
    pub span: Span,
    pub cert_hash: Hash,
    pub discharged: bool,
    pub solver: String,
}

/// CORE binder with QTT multiplicity.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Binding {
    pub name: String,
    pub mult: Mult,
    pub ty: Option<Box<Term>>,
    pub implicit: bool,
    pub instance: bool,
    pub span: Span,
}

impl Binding {
    pub fn new(name: impl Into<String>, mult: Mult, ty: Term) -> Self {
        Self {
            name: name.into(),
            mult,
            ty: Some(Box::new(ty)),
            implicit: false,
            instance: false,
            span: Span::ZERO,
        }
    }
}

/// Pattern used by `match` and handler clauses.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Pattern {
    pub kind: PatternKind,
    pub name: String,
    pub args: Vec<Pattern>,
    pub lit: String,
    pub implicit: usize,
    pub span: Span,
}

/// One match arm.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Case {
    pub pattern: Option<Pattern>,
    pub body: Option<Box<Term>>,
    pub span: Span,
}

/// Elaborated declaration contract.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Contract {
    pub kind: String,
    pub text: String,
    pub formula: Option<Formula>,
    pub term: Option<Box<Term>>,
    pub grade: Option<Grade>,
    pub values: Vec<String>,
    pub span: Span,
}

/// Effect operation signature.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Op {
    pub name: String,
    pub ty: Option<Box<Term>>,
    pub span: Span,
}

/// Data constructor signature.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Ctor {
    pub name: String,
    pub ty: Option<Box<Term>>,
    pub span: Span,
}

/// Handler operation clause.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Clause {
    pub name: String,
    pub patterns: Vec<Option<Pattern>>,
    pub body: Option<Box<Term>>,
    pub span: Span,
}

/// Named field of a protocol, handler instance, region, or class law list.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Field {
    pub name: String,
    pub ty: Option<Box<Term>>,
    pub span: Span,
}

/// Top-level elaborated declaration.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Decl {
    pub kind: String,
    pub name: String,
    pub modifiers: Vec<String>,
    pub params: Vec<Binding>,
    pub result: Option<Box<Term>>,
    pub effect: Row,
    pub grade: Grade,
    pub body: Option<Box<Term>>,
    pub proof: Option<Box<Proof>>,
    pub contracts: Vec<Contract>,
    pub ops: Vec<Op>,
    pub ctors: Vec<Ctor>,
    pub clauses: Vec<Clause>,
    pub fields: Vec<Field>,
    pub attributes: Vec<String>,
    pub metric: Option<Box<Term>>,
    pub decrease_proof: Option<Box<Proof>>,
    pub law_lhs: Option<Box<Term>>,
    pub law_rhs: Option<Box<Term>>,
    pub proof_budget: u64,
    pub solver: String,
    pub span: Span,
}

impl Decl {
    pub fn has_modifier(&self, m: &str) -> bool {
        self.modifiers.iter().any(|x| x == m)
    }

    pub fn is_partial(&self) -> bool {
        self.has_modifier("partial")
    }

    pub fn is_multishot(&self) -> bool {
        self.has_modifier("multishot") || self.has_attr("multishot")
    }

    pub fn has_attr(&self, name: &str) -> bool {
        self.attr_args(name).is_some()
    }

    /// Parses an attribute `name` or `name(a, b)` from `self.attributes`.
    pub fn attr_args(&self, name: &str) -> Option<Vec<String>> {
        for raw in &self.attributes {
            let s = raw.trim();
            if s == name {
                return Some(Vec::new());
            }
            if let Some(rest) = s.strip_prefix(name)
                && let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')'))
            {
                let args = inner
                    .split(',')
                    .map(|a| a.trim().trim_matches('"').to_string())
                    .filter(|a| !a.is_empty())
                    .collect();
                return Some(args);
            }
        }
        None
    }
}

/// Complete CORE / ELAB module payload.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModuleData {
    pub version: u64,
    pub module: String,
    pub source: Hash,
    pub spans: Vec<Span>,
    pub decls: Vec<Decl>,
    pub obligations: Vec<Obligation>,
    pub certificates: Vec<Certificate>,
    pub proofs_erased: u64,
    pub diagnostics: Vec<CoreDiagnostic>,
}

/// CORE term node (values and types share one representation).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Term {
    pub id: NodeId,
    pub span: Span,
    pub kind: TermKind,
    pub name: String,
    pub text: String,
    pub value: u64,
    pub mult: Mult,
    pub universe: u32,
    pub args: Vec<Term>,
    pub binds: Vec<Binding>,
    pub ty: Option<Box<Term>>,
    pub effect: Row,
    pub grade: Grade,
    pub formula: Option<Formula>,
    pub cases: Vec<Case>,
    pub pattern: Option<Pattern>,
    pub proof: Option<Box<Proof>>,
}

impl Term {
    pub fn is_type(&self) -> bool {
        self.kind.is_type()
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            TermKind::Var => f.write_str(&self.name),
            TermKind::Lit => f.write_str(&self.text),
            TermKind::Unit => f.write_str("()"),
            TermKind::Lam => {
                f.write_str("λ ")?;
                for (i, b) in self.binds.iter().enumerate() {
                    if i > 0 {
                        f.write_str(" ")?;
                    }
                    write!(f, "{} {}", b.mult, b.name)?;
                }
                if let Some(body) = self.args.first() {
                    write!(f, ". {body}")
                } else {
                    f.write_str(". ‹nil›")
                }
            }
            TermKind::App => {
                f.write_str("(")?;
                for (i, a) in self.args.iter().enumerate() {
                    if i > 0 {
                        f.write_str(" ")?;
                    }
                    write!(f, "{a}")?;
                }
                f.write_str(")")
            }
            TermKind::Let => {
                let name = self.binds.first().map_or("_", |b| b.name.as_str());
                let val = self
                    .args
                    .first()
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                let body = self
                    .args
                    .get(1)
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                write!(f, "let {name} = {val} in {body}")
            }
            TermKind::If => {
                let c = self
                    .args
                    .first()
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                let a = self
                    .args
                    .get(1)
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                let b = self
                    .args
                    .get(2)
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                write!(f, "if {c} then {a} else {b}")
            }
            TermKind::Pi | TermKind::Sigma => {
                if self.kind == TermKind::Sigma
                    && self.binds.len() == 1
                    && !named_binder(&self.binds[0].name)
                    && self.binds[0].mult == Mult::Unrestricted
                    && let Some(bt) = self.binds[0].ty.as_deref()
                    && let Some(cod) = self.args.first()
                {
                    let first = if matches!(bt.kind, TermKind::Sigma | TermKind::Pi | TermKind::Sum)
                    {
                        format!("({bt})")
                    } else {
                        bt.to_string()
                    };
                    return write!(f, "{first} ** {cod}");
                }
                let parts: Vec<String> = self
                    .binds
                    .iter()
                    .map(|b| {
                        let bt = b
                            .ty
                            .as_deref()
                            .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                        format!("{} {}:{bt}", b.mult, b.name)
                    })
                    .collect();
                let cod = self
                    .args
                    .first()
                    .map(unwrap_computation)
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                if self.kind == TermKind::Sigma {
                    return write!(f, "({}) ** {cod}", parts.join(", "));
                }
                let r = if self.binds.len() > 1 {
                    let mut eff = self.effect.clone();
                    if let Some(a) = self.args.first()
                        && a.kind == TermKind::Computation
                    {
                        eff = crate::effects::row_union(&eff, &a.effect);
                    }
                    eff
                } else {
                    crate::effects::latent_row(self)
                };
                if r.is_empty() {
                    write!(f, "({}) -> {cod}", parts.join(", "))
                } else {
                    let is_pi = self
                        .args
                        .first()
                        .map(unwrap_computation)
                        .is_some_and(|c| c.kind == TermKind::Pi);
                    let cod_text = if is_pi { format!("({cod})") } else { cod };
                    write!(f, "({}) -> {cod_text} ! {r}", parts.join(", "))
                }
            }
            TermKind::Refine => {
                let base = self
                    .args
                    .first()
                    .map_or_else(|| "‹nil›".to_string(), ToString::to_string);
                let pred = self
                    .formula
                    .as_ref()
                    .map_or_else(|| "true".to_string(), ToString::to_string);
                write!(f, "{{v : {base} | {pred}}}")
            }
            TermKind::Con => {
                if self.args.is_empty() {
                    f.write_str(&self.name)
                } else {
                    let args: Vec<String> = self.args.iter().map(ToString::to_string).collect();
                    write!(f, "{}<{}>", self.name, args.join(", "))
                }
            }
            TermKind::Perform => {
                let args: Vec<String> = self.args.iter().map(ToString::to_string).collect();
                write!(f, "perform {}({})", self.name, args.join(", "))
            }
            TermKind::Type => {
                if self.universe == 0 {
                    f.write_str("Type")
                } else {
                    write!(f, "Type {}", self.universe)
                }
            }
            TermKind::Prop => f.write_str("Prop"),
            TermKind::SProp => f.write_str("SProp"),
            TermKind::Cap => f.write_str(&cap_string(self)),
            TermKind::Sess => {
                if self.text.is_empty() {
                    write!(f, "sess {}", self.name)
                } else {
                    write!(f, "sess({})", self.text)
                }
            }
            TermKind::Sum if self.args.len() == 2 => {
                write!(f, "({} + {})", self.args[0], self.args[1])
            }
            TermKind::Computation if self.args.len() == 1 => {
                write!(f, "{} ! {}", self.args[0], self.effect)
            }
            TermKind::Prim if self.args.len() == 2 => {
                write!(f, "({} {} {})", self.args[0], self.name, self.args[1])
            }
            TermKind::Proof => {
                if let Some(p) = &self.proof {
                    write!(f, "proof:{}", p.kind)
                } else {
                    f.write_str("proof")
                }
            }
            _ => {
                if !self.name.is_empty() {
                    write!(f, "{} {}", self.kind, self.name)
                } else {
                    write!(f, "{}", self.kind)
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Term Constructors & Queries
// ---------------------------------------------------------------------------

pub fn con(name: impl Into<String>) -> Term {
    Term {
        kind: TermKind::Con,
        name: name.into(),
        ..Term::default()
    }
}

pub fn var_term(name: impl Into<String>) -> Term {
    Term {
        kind: TermKind::Var,
        name: name.into(),
        ..Term::default()
    }
}

pub fn int_lit(n: i64) -> Term {
    Term {
        kind: TermKind::Lit,
        name: "int".to_string(),
        text: n.to_string(),
        value: n as u64,
        ..Term::default()
    }
}

pub fn unit_type() -> Term {
    con("Unit")
}
pub fn bool_type() -> Term {
    con("Bool")
}
pub fn int_type() -> Term {
    con("Int")
}
pub fn nat_type() -> Term {
    con("Nat")
}
pub fn prop_type() -> Term {
    Term {
        kind: TermKind::Prop,
        ..Term::default()
    }
}
pub fn type_sort(u: u32) -> Term {
    Term {
        kind: TermKind::Type,
        universe: u,
        ..Term::default()
    }
}

pub fn array_of(elem: Term) -> Term {
    Term {
        kind: TermKind::Con,
        name: "Array".to_string(),
        args: vec![elem],
        ..Term::default()
    }
}

pub fn pair_type(first: Term, second: Term) -> Term {
    Term {
        kind: TermKind::Sigma,
        binds: vec![Binding::new("_", Mult::Unrestricted, first)],
        args: vec![second],
        ty: Some(Box::new(type_sort(0))),
        ..Term::default()
    }
}

pub fn named_binder(name: &str) -> bool {
    !name.is_empty() && name != "_"
}

pub fn unwrap_computation(t: &Term) -> &Term {
    if t.kind == TermKind::Computation
        && let Some(a) = t.args.first()
    {
        return a;
    }
    t
}

pub fn type_base(mut t: &Term) -> &Term {
    loop {
        match t.kind {
            TermKind::Computation | TermKind::GradeAnn | TermKind::Mult => {
                if let Some(a) = t.args.first() {
                    t = a;
                } else {
                    return t;
                }
            }
            _ => return t,
        }
    }
}

pub fn erase_refinements(mut t: &Term) -> &Term {
    t = unwrap_computation(t);
    while t.kind == TermKind::Refine {
        if let Some(a) = t.args.first() {
            t = a;
        } else {
            break;
        }
    }
    t
}

pub fn value_base(t: &Term) -> Term {
    let mut cur = type_base(t);
    while cur.kind == TermKind::Refine {
        if let Some(a) = cur.args.first() {
            cur = type_base(a);
        } else {
            break;
        }
    }
    if cur.kind == TermKind::Con && cur.name == "Nat" {
        return int_type();
    }
    cur.clone()
}

pub fn is_int_type(t: &Term) -> bool {
    let b = value_base(t);
    b.kind == TermKind::Con && b.name == "Int"
}

pub fn is_nat_type(t: &Term) -> bool {
    let mut cur = type_base(t);
    while cur.kind == TermKind::Refine {
        if let Some(a) = cur.args.first() {
            cur = type_base(a);
        } else {
            break;
        }
    }
    cur.kind == TermKind::Con && cur.name == "Nat"
}

pub fn is_bool_type(t: &Term) -> bool {
    let b = value_base(t);
    b.kind == TermKind::Con && b.name == "Bool"
}

pub fn is_session_type(t: &Term) -> bool {
    unwrap_computation(t).kind == TermKind::Sess
}

pub fn array_elem(t: &Term) -> Option<&Term> {
    let mut cur = type_base(unwrap_computation(t));
    while cur.kind == TermKind::Refine {
        cur = type_base(cur.args.first()?);
    }
    if cur.kind == TermKind::Con && cur.name == "Array" && cur.args.len() == 1 {
        Some(&cur.args[0])
    } else {
        None
    }
}

/// Splits the first binder off a `Pi` type (whose node may carry multiple binders).
pub fn pi_head(t: &Term) -> Option<(Binding, Term)> {
    if t.kind != TermKind::Pi || t.binds.is_empty() || t.args.is_empty() {
        return None;
    }
    if t.binds.len() == 1 {
        Some((t.binds[0].clone(), t.args[0].clone()))
    } else {
        let mut rest = t.clone();
        let head = rest.binds.remove(0);
        Some((head, rest))
    }
}

/// Returns the two component types of a `Sigma` type, substituting `fst` for the binder if given.
pub fn pair_types(sigma: &Term, fst: Option<&Term>) -> Option<(Term, Term)> {
    if sigma.kind != TermKind::Sigma || sigma.binds.is_empty() || sigma.args.is_empty() {
        return None;
    }
    let first = sigma.binds[0].ty.as_deref()?.clone();
    let mut second = if sigma.binds.len() == 1 {
        sigma.args[0].clone()
    } else {
        let mut rest = sigma.clone();
        rest.binds.remove(0);
        rest
    };
    if let Some(f) = fst
        && named_binder(&sigma.binds[0].name)
    {
        second = subst_term(&second, &sigma.binds[0].name, f);
    }
    Some((first, second))
}

/// Extracts non-implicit field types and result type from a constructor signature.
pub fn ctor_signature(ty: &Term) -> (Vec<Term>, Term) {
    let mut fields = Vec::new();
    let mut cur = ty;
    while cur.kind == TermKind::Pi && !cur.binds.is_empty() && !cur.args.is_empty() {
        for b in &cur.binds {
            if !b.implicit
                && let Some(bt) = b.ty.as_deref()
            {
                fields.push(bt.clone());
            }
        }
        cur = &cur.args[0];
    }
    (fields, cur.clone())
}

pub fn result_type_of(mut t: &Term) -> Term {
    while t.kind == TermKind::Pi && !t.args.is_empty() {
        if t.binds.first().is_some_and(|b| !b.implicit) {
            return t.args[0].clone();
        }
        t = &t.args[0];
    }
    t.clone()
}

pub fn signature_of(d: &Decl) -> Term {
    let mut result = d.result.as_deref().cloned().unwrap_or_else(unit_type);
    for i in (0..d.params.len()).rev() {
        let b = d.params[i].clone();
        let mut pi = Term {
            kind: TermKind::Pi,
            binds: vec![b],
            args: vec![result],
            ty: Some(Box::new(type_sort(0))),
            ..Term::default()
        };
        if i == d.params.len() - 1 {
            pi.effect = d.effect.clone();
            pi.grade = d.grade.clone();
        }
        result = pi;
    }
    if d.params.is_empty() {
        result.effect = d.effect.clone();
        result.grade = d.grade.clone();
    }
    result
}

// ---------------------------------------------------------------------------
// Capability Rights & Rendering Helpers
// ---------------------------------------------------------------------------

pub const RIGHT_READ: u64 = 1;
pub const RIGHT_WRITE: u64 = 2;
pub const RIGHT_EXEC: u64 = 4;
pub const ALL_RIGHTS: u64 = RIGHT_READ | RIGHT_WRITE | RIGHT_EXEC;

pub fn rights_string(r: u64) -> String {
    let mut s = String::new();
    if r & RIGHT_READ != 0 {
        s.push('R');
    }
    if r & RIGHT_WRITE != 0 {
        s.push('W');
    }
    if r & RIGHT_EXEC != 0 {
        s.push('X');
    }
    if s.is_empty() {
        "∅".to_string()
    } else {
        s
    }
}

pub fn cap_string(t: &Term) -> String {
    let mut s = format!("cap<{}", t.name);
    if !t.args.is_empty() {
        let args: Vec<String> = t.args.iter().map(ToString::to_string).collect();
        s.push('(');
        s.push_str(&args.join(", "));
        s.push(')');
    }
    s.push_str(", ");
    s.push_str(&rights_string(t.value));
    s.push_str(", ");
    s.push_str(&t.text);
    s.push('>');
    s
}

// ---------------------------------------------------------------------------
// Builtins & Effect Labels
// ---------------------------------------------------------------------------

pub const ARRAY_GET_UNCHECKED: &str = "array_get%unchecked";
pub const ARRAY_SET_UNCHECKED: &str = "array_set%unchecked";
pub const ARRAY_SET_IN_PLACE: &str = "array_set%inplace";
pub const ARRAY_SET_IN_PLACE_UNCHECKED: &str = "array_set%inplace%unchecked";
pub const ARRAY_GET_LAST: &str = "array_get%last";
pub const ARRAY_GET_LAST_UNCHECKED: &str = "array_get%last%unchecked";
pub const DIV_UNCHECKED: &str = "div%unchecked";
pub const MOD_UNCHECKED: &str = "mod%unchecked";
pub const PRIM_ADD_WRAP: &str = "+%";
pub const PRIM_SUB_WRAP: &str = "-%";
pub const PRIM_MUL_WRAP: &str = "*%";
pub const ATOMIC_EXCLUSIVE: &str = "exclusive";
pub const CELL_REUSE: &str = "reuse%cell";
pub const SPAWN_ROW_VAR: &str = "spawn%e";
pub const C_FUNCTION_BUILTIN: &str = "c_function";
pub const MMIO_RESOURCE: &str = "MMIO";
pub const MMIO_LABEL: &str = "mmio";
pub const FFI_LABEL: &str = "ffi";

pub fn logical_builtin(name: &str) -> &str {
    match name {
        ARRAY_GET_UNCHECKED | ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED => "array_get",
        ARRAY_SET_UNCHECKED | ARRAY_SET_IN_PLACE | ARRAY_SET_IN_PLACE_UNCHECKED => "array_set",
        "array_len" => "len",
        other => other,
    }
}

pub fn is_array_builtin(name: &str) -> bool {
    matches!(
        name,
        "array_new"
            | "array_len"
            | "array_get"
            | ARRAY_GET_UNCHECKED
            | ARRAY_GET_LAST
            | ARRAY_GET_LAST_UNCHECKED
            | "array_set"
            | ARRAY_SET_UNCHECKED
            | ARRAY_SET_IN_PLACE
            | ARRAY_SET_IN_PLACE_UNCHECKED
            | "array_prefetch"
            | "array_resize"
    )
}

pub fn is_float_prim(name: &str) -> bool {
    matches!(
        name,
        "fadd" | "fsub" | "fmul" | "fdiv" | "fneg" | "feq" | "fne" | "flt" | "fle" | "fgt" | "fge"
    )
}

pub fn is_builtin_type_name(name: &str) -> bool {
    matches!(
        name,
        "Int"
            | "Nat"
            | "Bool"
            | "Unit"
            | "Never"
            | "String"
            | "Char"
            | "Float"
            | "Bytes"
            | "FD"
            | "Array"
            | "Matrix"
            | "Shared"
            | "Task"
            | "Region"
            | "Continuation"
            | "Handler"
            | "View"
            | "Stream"
            | "Proof"
            | "Measure"
            | "Reliability"
            | "FormalPower"
            | "Shift"
            | "cap"
            | "sess"
            | "protocol"
            | "region"
            | "effect"
            | "Σ"
            | "Π"
    )
}

pub fn split_label(name: &str) -> (&str, &str) {
    if let Some((e, o)) = name.rsplit_once('.') {
        (e, o)
    } else {
        ("", name)
    }
}

pub fn effect_base(eff: &str) -> &str {
    eff.split(['<', '[']).next().unwrap_or(eff)
}

pub fn operation_name(label: &str) -> &str {
    let base = label.split('(').next().unwrap_or(label);
    split_label(base).1
}

pub fn effect_label_name(name: &str) -> &str {
    name.split('(').next().unwrap_or(name)
}

pub fn exn_label(payload: &Term) -> String {
    let mut t = type_base(payload);
    while t.kind == TermKind::Refine {
        if let Some(a) = t.args.first() {
            t = type_base(a);
        } else {
            break;
        }
    }
    if t.kind == TermKind::Con && t.args.is_empty() {
        format!("exn<{}>", t.name)
    } else {
        format!("exn<{t}>")
    }
}

pub fn prim_result_type(name: &str, a: &Term, b: &Term, claimed: Option<&Term>) -> Term {
    match name {
        "=" | "≡" | "≠" | "≤" | "≥" | "<" | ">" | "∈" | "∉" | "==" | "!=" | "<=" | ">=" | "&&"
        | "||" | "∧" | "∨" => bool_type(),
        "+" | "*" if is_nat_type(a) && is_nat_type(b) => nat_type(),
        "-" if claimed.is_some_and(is_nat_type) => nat_type(),
        _ => int_type(),
    }
}

/// Builtin MMIO access descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmioAccess {
    pub width: usize,
    pub write: bool,
    pub barrier: bool,
}

impl MmioAccess {
    pub const fn arity(self) -> usize {
        if self.barrier {
            1
        } else if self.write {
            3
        } else {
            2
        }
    }
}

pub fn mmio_builtin(name: &str) -> Option<MmioAccess> {
    match name {
        "mmio_read8" => Some(MmioAccess {
            width: 1,
            write: false,
            barrier: false,
        }),
        "mmio_read16" => Some(MmioAccess {
            width: 2,
            write: false,
            barrier: false,
        }),
        "mmio_read32" => Some(MmioAccess {
            width: 4,
            write: false,
            barrier: false,
        }),
        "mmio_read64" => Some(MmioAccess {
            width: 8,
            write: false,
            barrier: false,
        }),
        "mmio_write8" => Some(MmioAccess {
            width: 1,
            write: true,
            barrier: false,
        }),
        "mmio_write16" => Some(MmioAccess {
            width: 2,
            write: true,
            barrier: false,
        }),
        "mmio_write32" => Some(MmioAccess {
            width: 4,
            write: true,
            barrier: false,
        }),
        "mmio_write64" => Some(MmioAccess {
            width: 8,
            write: true,
            barrier: false,
        }),
        "mmio_barrier" => Some(MmioAccess {
            width: 0,
            write: false,
            barrier: true,
        }),
        _ => None,
    }
}

fn builtin_pi(params: &[Term], result: Term, row: Row) -> Term {
    let mut t = result;
    for (i, p) in params.iter().enumerate().rev() {
        let mult = if p.kind == TermKind::Con && (p.name == "Array" || p.name == "Matrix") {
            Mult::Linear
        } else {
            Mult::Unrestricted
        };
        let mut pi = Term {
            kind: TermKind::Pi,
            binds: vec![Binding::new(
                format!("_{}", (b'a' + (i as u8)) as char),
                mult,
                p.clone(),
            )],
            args: vec![t],
            ty: Some(Box::new(type_sort(0))),
            ..Term::default()
        };
        if i == params.len() - 1 {
            pi.effect = row.clone();
        }
        t = pi;
    }
    t
}

fn element_poly(body: Term) -> Term {
    let mut b = Binding::new("T", Mult::Erased, type_sort(0));
    b.implicit = true;
    Term {
        kind: TermKind::Pi,
        binds: vec![b],
        args: vec![body],
        ty: Some(Box::new(type_sort(0))),
        ..Term::default()
    }
}

pub fn builtin_type(name: &str) -> Option<Term> {
    let i = int_type();
    let str_t = con("String");
    let mat = con("Matrix");
    let flt = con("Float");
    let elem = var_term("T");
    let arr = array_of(elem.clone());
    let alloc = Row::single("alloc");
    let io = Row::single("io");
    let shared = Row::single("shared");
    let par = Row::single("par");
    let pure = Row::empty();

    let ty = match name {
        "array_new" => element_poly(builtin_pi(&[i, elem], arr, alloc)),
        "array_len" => element_poly(builtin_pi(&[arr], i, pure)),
        "array_get" | ARRAY_GET_UNCHECKED | ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED => {
            element_poly(builtin_pi(&[arr, i], elem, pure))
        }
        "array_set" | ARRAY_SET_UNCHECKED | ARRAY_SET_IN_PLACE | ARRAY_SET_IN_PLACE_UNCHECKED => {
            element_poly(builtin_pi(&[arr.clone(), i, elem], arr, alloc))
        }
        "array_resize" => element_poly(builtin_pi(&[arr.clone(), i, elem], arr, alloc)),
        "array_prefetch" => element_poly(builtin_pi(&[arr, i], unit_type(), pure)),
        "numa_bind" => builtin_pi(&[i.clone(), i], unit_type(), alloc),
        "generation_check" => element_poly(builtin_pi(&[i.clone(), i, elem.clone()], elem, pure)),
        "matrix_new" => builtin_pi(&[i.clone(), i], mat, alloc),
        "matrix_rows" | "matrix_cols" => builtin_pi(&[mat], i, pure),
        "matrix_get" => builtin_pi(&[mat, i.clone(), i.clone()], i, pure),
        "matrix_set" => builtin_pi(&[mat.clone(), i.clone(), i.clone(), i], mat, alloc),
        "matrix_add" | "matrix_sub" | "matrix_mul" => builtin_pi(&[mat.clone(), mat.clone()], mat, alloc),
        "matrix_transpose" => builtin_pi(std::slice::from_ref(&mat), mat.clone(), alloc),
        "matrix_scale" => builtin_pi(&[i, mat.clone()], mat, alloc),
        "float_of_int" | "float_from_bits" => builtin_pi(&[i], flt, pure),
        "int_of_float" | "float_bits" => builtin_pi(&[flt], i, pure),
        "float_sqrt" => builtin_pi(std::slice::from_ref(&flt), flt.clone(), pure),
        "popcount" | "clz" | "ctz" => builtin_pi(std::slice::from_ref(&i), i.clone(), pure),
        "mulhi" | "umulhi" => builtin_pi(&[i.clone(), i.clone()], i, pure),
        "sbi_call" | "sbi_value" => builtin_pi(
            &[i.clone(), i.clone(), i.clone(), i.clone(), i.clone()],
            i,
            Row::single("sbi"),
        ),
        C_FUNCTION_BUILTIN => element_poly(builtin_pi(&[elem], i, pure)),
        "string_len" => builtin_pi(&[str_t], i, pure),
        "string_byte" => builtin_pi(&[str_t, i.clone()], i, pure),
        "string_concat" => builtin_pi(&[str_t.clone(), str_t.clone()], str_t, alloc),
        "string_slice" => builtin_pi(&[str_t.clone(), i.clone(), i], str_t, alloc),
        "string_eq" => builtin_pi(&[str_t.clone(), str_t], bool_type(), pure),
        "string_of_bytes" => builtin_pi(&[array_of(i.clone()), i.clone(), i], str_t, alloc),
        "char_code" => builtin_pi(&[con("Char")], i, pure),
        "char_of_code" => builtin_pi(&[i], con("Char"), pure),
        "print_string" => builtin_pi(&[str_t], i, io),
        "shared_new" => builtin_pi(&[i], con("Shared"), alloc),
        "atomic_get" => builtin_pi(&[con("Shared"), i.clone()], i, shared),
        "atomic_set" => builtin_pi(&[con("Shared"), i.clone(), i], unit_type(), shared),
        "atomic_add" => builtin_pi(&[con("Shared"), i.clone(), i.clone()], i, shared),
        "atomic_cas" => builtin_pi(&[con("Shared"), i.clone(), i.clone(), i.clone()], i, shared),
        "spawn" => {
            let e = Row::open(SPAWN_ROW_VAR);
            let fn_t = builtin_pi(std::slice::from_ref(&i), i.clone(), e.clone());
            builtin_pi(
                &[fn_t, i],
                con("Task"),
                crate::effects::row_union(&par, &e),
            )
        }
        "join" => builtin_pi(&[con("Task")], i, par),
        "print_int" => builtin_pi(std::slice::from_ref(&i), i.clone(), io),
        "channel_peer" => {
            let s = var_term("S");
            let u = var_term("T");
            let pi = builtin_pi(&[s], u, pure);
            let mut bt = Binding::new("T", Mult::Erased, type_sort(0));
            bt.implicit = true;
            let inner = Term {
                kind: TermKind::Pi,
                binds: vec![bt],
                args: vec![pi],
                ty: Some(Box::new(type_sort(0))),
                ..Term::default()
            };
            let mut bs = Binding::new("S", Mult::Erased, type_sort(0));
            bs.implicit = true;
            Term {
                kind: TermKind::Pi,
                binds: vec![bs],
                args: vec![inner],
                ty: Some(Box::new(type_sort(0))),
                ..Term::default()
            }
        }
        "channel_new" => {
            let s = var_term("S");
            let pi = builtin_pi(&[i], s, alloc);
            let mut bs = Binding::new("S", Mult::Erased, type_sort(0));
            bs.implicit = true;
            Term {
                kind: TermKind::Pi,
                binds: vec![bs],
                args: vec![pi],
                ty: Some(Box::new(type_sort(0))),
                ..Term::default()
            }
        }
        _ => {
            let a = mmio_builtin(name)?;
            let mut params = vec![elem];
            let res = if a.write {
                params.push(i.clone());
                params.push(i);
                unit_type()
            } else if !a.barrier {
                params.push(i.clone());
                i
            } else {
                unit_type()
            };
            let mut pi = builtin_pi(&params, res, Row::single(MMIO_LABEL));
            pi.binds[0].mult = Mult::Linear;
            element_poly(pi)
        }
    };
    Some(ty)
}

pub fn builtin_stripped(name: &str, n: usize) -> bool {
    let Some(mut ty) = builtin_type(name) else {
        return false;
    };
    let (mut implicit, mut total) = (0usize, 0usize);
    while ty.kind == TermKind::Pi && !ty.binds.is_empty() && !ty.args.is_empty() {
        if ty.binds[0].implicit {
            implicit += 1;
        }
        total += 1;
        ty = unwrap_computation(&ty.args[0]).clone();
    }
    implicit > 0 && n == total.saturating_sub(implicit)
}

pub fn array_call(t: &Term) -> Option<(&str, &[Term])> {
    if t.kind != TermKind::App || t.args.is_empty() || t.args[0].kind != TermKind::Var {
        return None;
    }
    let name = t.args[0].name.as_str();
    if !is_array_builtin(name) {
        return None;
    }
    let args = &t.args[1..];
    if !builtin_stripped(name, args.len()) && !args.is_empty() {
        Some((name, &args[1..]))
    } else {
        Some((name, args))
    }
}

// ---------------------------------------------------------------------------
// Patterns, Free Names, Mentions, Capture-Avoiding Substitution, Alpha-Eq
// ---------------------------------------------------------------------------

pub fn pattern_names(p: &Pattern, out: &mut DetHashSet<String>) {
    if p.kind == PatternKind::Var {
        out.insert(p.name.clone());
    }
    for a in &p.args {
        pattern_names(a, out);
    }
}

pub fn pattern_binds(p: Option<&Pattern>, name: &str) -> bool {
    let Some(p) = p else { return false };
    if p.kind == PatternKind::Var && p.name == name {
        return true;
    }
    p.args.iter().any(|a| pattern_binds(Some(a), name))
}

pub fn pattern_order(p: Option<&Pattern>) -> Vec<String> {
    let mut out = Vec::new();
    fn go(p: &Pattern, out: &mut Vec<String>) {
        if p.kind == PatternKind::Var {
            out.push(p.name.clone());
        }
        for a in &p.args {
            go(a, out);
        }
    }
    if let Some(p) = p {
        go(p, &mut out);
    }
    out
}

pub fn pattern_shape(p: Option<&Pattern>) -> String {
    let Some(p) = p else {
        return "_".to_string();
    };
    match p.kind {
        PatternKind::Var => "x".to_string(),
        PatternKind::Wildcard => "_".to_string(),
        PatternKind::Literal => p.lit.clone(),
        _ => {
            let parts: Vec<String> = p.args.iter().map(|a| pattern_shape(Some(a))).collect();
            format!("{}{}({})", p.kind as u8, p.name, parts.join(","))
        }
    }
}

pub fn free_names(t: &Term, out: &mut DetHashSet<String>) {
    let mut bound: DetHashMap<String, usize> = det_map();
    fn shift(bound: &mut DetHashMap<String, usize>, name: &str, delta: isize) {
        let cur = bound.get(name).copied().unwrap_or(0) as isize + delta;
        if cur <= 0 {
            bound.remove(name);
        } else {
            bound.insert(name.to_string(), cur as usize);
        }
    }
    fn pat_shift(bound: &mut DetHashMap<String, usize>, p: Option<&Pattern>, delta: isize) {
        let Some(p) = p else { return };
        if p.kind == PatternKind::Var {
            shift(bound, &p.name, delta);
        }
        for a in &p.args {
            pat_shift(bound, Some(a), delta);
        }
    }
    fn walk_formula(f: &Formula, bound: &DetHashMap<String, usize>, out: &mut DetHashSet<String>) {
        for side in [&f.left, &f.right].into_iter().flatten() {
            for k in side.coeff.keys() {
                if !bound.contains_key(k) {
                    out.insert(k.clone());
                }
            }
        }
        for a in &f.args {
            walk_formula(a, bound, out);
        }
    }
    fn walk(t: &Term, bound: &mut DetHashMap<String, usize>, out: &mut DetHashSet<String>) {
        match t.kind {
            TermKind::Var => {
                if !bound.contains_key(&t.name) {
                    out.insert(t.name.clone());
                }
            }
            TermKind::Let
            | TermKind::Pi
            | TermKind::Sigma
            | TermKind::Lam
            | TermKind::NewRegion
            | TermKind::Borrow => {
                for b in &t.binds {
                    if let Some(bt) = b.ty.as_deref() {
                        walk(bt, bound, out);
                    }
                }
                let rest = if t.kind == TermKind::Let && !t.args.is_empty() {
                    walk(&t.args[0], bound, out);
                    &t.args[1..]
                } else {
                    &t.args[..]
                };
                for b in &t.binds {
                    shift(bound, &b.name, 1);
                }
                for a in rest {
                    walk(a, bound, out);
                }
                for b in &t.binds {
                    shift(bound, &b.name, -1);
                }
            }
            TermKind::Match => {
                if let Some(s) = t.args.first() {
                    walk(s, bound, out);
                }
                for c in &t.cases {
                    pat_shift(bound, c.pattern.as_ref(), 1);
                    if let Some(b) = c.body.as_deref() {
                        walk(b, bound, out);
                    }
                    pat_shift(bound, c.pattern.as_ref(), -1);
                }
            }
            _ => {
                for a in &t.args {
                    walk(a, bound, out);
                }
                if let Some(ty) = t.ty.as_deref() {
                    walk(ty, bound, out);
                }
            }
        }
        if let Some(f) = &t.formula {
            walk_formula(f, bound, out);
        }
    }
    walk(t, &mut bound, out);
}

pub fn mentions(t: &Term, name: &str) -> bool {
    if matches!(t.kind, TermKind::Var | TermKind::Con) && t.name == name {
        return true;
    }
    if t.args.iter().any(|a| mentions(a, name)) {
        return true;
    }
    if t.binds
        .iter()
        .any(|b| b.ty.as_deref().is_some_and(|ty| mentions(ty, name)))
    {
        return true;
    }
    t.cases
        .iter()
        .any(|c| c.body.as_deref().is_some_and(|b| mentions(b, name)))
}

pub fn mentions_free(t: &Term, names: &DetHashSet<String>) -> bool {
    let mut free = det_set();
    free_names(t, &mut free);
    free.iter().any(|n| names.contains(n))
}

pub fn visit_terms(t: &Term, f: &mut impl FnMut(&Term) -> bool) {
    if !f(t) {
        return;
    }
    for a in &t.args {
        visit_terms(a, f);
    }
    for c in &t.cases {
        if let Some(b) = c.body.as_deref() {
            visit_terms(b, f);
        }
    }
}

fn fresh_name(base: &str, avoid: &DetHashSet<String>, extra: &DetHashMap<String, String>) -> String {
    for i in 1usize.. {
        let cand = format!("{base}_{i}");
        if !avoid.contains(&cand) && !extra.values().any(|v| v == &cand) {
            return cand;
        }
    }
    unreachable!()
}

pub fn alpha_fresh(base: &str, a: &Term, b: &Term) -> String {
    let mut avoid = det_set();
    free_names(a, &mut avoid);
    free_names(b, &mut avoid);
    if !avoid.contains(base) {
        base.to_string()
    } else {
        fresh_name(base, &avoid, &det_map())
    }
}

pub fn rename_pat_var(p: &Pattern, old: &str, nw: &str) -> Pattern {
    let mut c = p.clone();
    if c.kind == PatternKind::Var && c.name == old {
        c.name = nw.to_string();
    }
    c.args = c.args.iter().map(|a| rename_pat_var(a, old, nw)).collect();
    c
}

pub fn subst_free_name(t: &Term, old: &str, nw: &str) -> Term {
    if t.kind == TermKind::Var {
        let mut c = t.clone();
        if c.name == old {
            c.name = nw.to_string();
        }
        return c;
    }
    let mut c = t.clone();
    c.ty = t.ty.as_deref().map(|ty| Box::new(subst_free_name(ty, old, nw)));
    if let Some(f) = &t.formula
        && !(t.kind == TermKind::Refine && t.name == old)
    {
        let mut ren = det_map();
        ren.insert(old.to_string(), nw.to_string());
        c.formula = Some(crate::formula::rename_formula(f, &ren));
    }
    let mut shadowed = false;
    c.binds = t
        .binds
        .iter()
        .map(|b| {
            let mut nb = b.clone();
            if !shadowed {
                nb.ty = b.ty.as_deref().map(|ty| Box::new(subst_free_name(ty, old, nw)));
            }
            if b.name == old {
                shadowed = true;
            }
            nb
        })
        .collect();
    c.args = t
        .args
        .iter()
        .enumerate()
        .map(|(i, a)| {
            if shadowed && !(t.kind == TermKind::Let && i == 0) {
                a.clone()
            } else {
                subst_free_name(a, old, nw)
            }
        })
        .collect();
    c.cases = t
        .cases
        .iter()
        .map(|cs| {
            let mut nc = cs.clone();
            if !shadowed && !pattern_binds(cs.pattern.as_ref(), old) {
                nc.body = cs
                    .body
                    .as_deref()
                    .map(|b| Box::new(subst_free_name(b, old, nw)));
            }
            nc
        })
        .collect();
    c
}

/// Capture-avoiding substitution `t[name := arg]`.
pub fn subst_term(t: &Term, name: &str, arg: &Term) -> Term {
    subst_term_lin(t, name, arg, None)
}

/// Capture-avoiding substitution with an optional arithmetic stand-in `val` for formulas.
pub fn subst_term_lin(t: &Term, name: &str, arg: &Term, val: Option<&LinExpr>) -> Term {
    let mut free_opt: Option<DetHashSet<String>> = None;
    let lin_val = val.cloned().or_else(|| term_to_lin_simple(arg));
    subst_inner(t, name, arg, &lin_val, &mut free_opt)
}

fn term_to_lin_simple(t: &Term) -> Option<LinExpr> {
    match t.kind {
        TermKind::Var => Some(crate::formula::lin_atom(&t.name)),
        TermKind::Lit if t.name.is_empty() || t.name == "int" => {
            crate::formula::parse_num(&t.text).ok().map(crate::formula::lin_const)
        }
        TermKind::Lit if t.name == "bool" => {
            Some(crate::formula::lin_const(if t.text == "true" { 1 } else { 0 }))
        }
        _ => None,
    }
}

fn subst_inner(
    t: &Term,
    name: &str,
    arg: &Term,
    lin_val: &Option<LinExpr>,
    free_opt: &mut Option<DetHashSet<String>>,
) -> Term {
    if t.kind == TermKind::Var {
        return if t.name == name { arg.clone() } else { t.clone() };
    }
    let mut c = t.clone();
    c.ty = t
        .ty
        .as_deref()
        .map(|ty| Box::new(subst_inner(ty, name, arg, lin_val, free_opt)));
    let mut renames: DetHashMap<String, String> = det_map();
    let mut subst_name = name;
    if !t.binds.is_empty() {
        let free = free_opt.get_or_insert_with(|| {
            let mut s = det_set();
            free_names(arg, &mut s);
            s
        });
        for b in &t.binds {
            if b.name == name {
                subst_name = "\0shadowed";
            }
            if free.contains(&b.name) {
                let nw = fresh_name(&b.name, free, &renames);
                renames.insert(b.name.clone(), nw);
            }
        }
        c.binds = t
            .binds
            .iter()
            .map(|b| {
                let mut nb = b.clone();
                nb.ty = b
                    .ty
                    .as_deref()
                    .map(|ty| Box::new(subst_inner(ty, name, arg, lin_val, free_opt)));
                if let Some(r) = renames.get(&b.name) {
                    nb.name = r.clone();
                }
                nb
            })
            .collect();
    }
    c.args = t
        .args
        .iter()
        .enumerate()
        .map(|(i, a)| {
            if t.kind == TermKind::Let && i == 0 {
                subst_inner(a, name, arg, lin_val, free_opt)
            } else {
                let mut v = subst_inner(a, subst_name, arg, lin_val, free_opt);
                for (old, nw) in &renames {
                    v = subst_free_name(&v, old, nw);
                }
                v
            }
        })
        .collect();
    c.cases = t
        .cases
        .iter()
        .map(|cs| {
            let mut pat = cs.pattern.clone();
            let mut body = cs.body.as_deref().cloned();
            if !pattern_binds(pat.as_ref(), name) {
                if let Some(ref mut p) = pat {
                    let free = free_opt.get_or_insert_with(|| {
                        let mut s = det_set();
                        free_names(arg, &mut s);
                        s
                    });
                    let mut pnames = det_set();
                    pattern_names(p, &mut pnames);
                    for v in pnames {
                        if free.contains(&v) {
                            let nw = fresh_name(&v, free, &det_map());
                            *p = rename_pat_var(p, &v, &nw);
                            if let Some(ref mut b) = body {
                                *b = subst_free_name(b, &v, &nw);
                            }
                        }
                    }
                }
                if let Some(ref mut b) = body {
                    *b = subst_inner(b, name, arg, lin_val, free_opt);
                }
            }
            if let Some(ref mut b) = body {
                for (old, nw) in &renames {
                    *b = subst_free_name(b, old, nw);
                }
            }
            Case {
                pattern: pat,
                body: body.map(Box::new),
                span: cs.span,
            }
        })
        .collect();
    if let Some(f) = &t.formula {
        let mut f_cur = f.clone();
        let mut fname = name;
        if t.kind == TermKind::Refine && !t.name.is_empty() {
            let free = free_opt.get_or_insert_with(|| {
                let mut s = det_set();
                free_names(arg, &mut s);
                s
            });
            if t.name == name {
                fname = "\0shadowed";
            } else if free.contains(&t.name) {
                let nw = fresh_name(&t.name, free, &det_map());
                let mut ren = det_map();
                ren.insert(t.name.clone(), nw.clone());
                f_cur = crate::formula::rename_formula(&f_cur, &ren);
                c.name = nw;
            }
        }
        let replacement = lin_val.clone().unwrap_or_else(|| {
            let h = Hash::bytes(arg.to_string().as_bytes());
            crate::formula::lin_atom(&format!("$arg{}", h.short_hex()))
        });
        let mut sub = det_map();
        sub.insert(fname.to_string(), replacement);
        c.formula = Some(crate::formula::subst_formula(&f_cur, &sub).unwrap_or(f_cur));
    }
    c
}

// ---------------------------------------------------------------------------
// Alpha Equivalence
// ---------------------------------------------------------------------------

pub fn alpha_equal(a: &Term, b: &Term) -> bool {
    alpha_eq(a, b, &[])
}

fn same_var(scope: &[(String, String)], a: &str, b: &str) -> bool {
    for (sa, sb) in scope.iter().rev() {
        if sa == a || sb == b {
            return sa == a && sb == b;
        }
    }
    a == b
}

fn scope_renamings(scope: &[(String, String)]) -> (DetHashMap<String, String>, DetHashMap<String, String>) {
    let mut ra = det_map();
    let mut rb = det_map();
    for (lvl, (sa, sb)) in scope.iter().enumerate().rev() {
        let tag = format!("${lvl}");
        ra.entry(sa.clone()).or_insert_with(|| tag.clone());
        rb.entry(sb.clone()).or_insert(tag);
    }
    (ra, rb)
}

fn alpha_formula(a: Option<&Formula>, b: Option<&Formula>, scope: &[(String, String)]) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(fa), Some(fb)) => {
            let (ra, rb) = scope_renamings(scope);
            crate::formula::formula_key(&crate::formula::rename_formula(fa, &ra))
                == crate::formula::formula_key(&crate::formula::rename_formula(fb, &rb))
        }
        _ => false,
    }
}

fn proof_goal_str(t: &Term) -> &str {
    t.proof.as_deref().map_or(t.text.as_str(), |p| p.goal.as_str())
}

fn alpha_eq(a: &Term, b: &Term, scope: &[(String, String)]) -> bool {
    if a.kind == TermKind::Proof || b.kind == TermKind::Proof {
        return proof_goal_str(a) == proof_goal_str(b);
    }
    if a.kind != b.kind
        || a.text != b.text
        || a.value != b.value
        || a.universe != b.universe
        || a.mult != b.mult
        || a.args.len() != b.args.len()
        || a.binds.len() != b.binds.len()
        || a.cases.len() != b.cases.len()
        || a.effect.canonical_key() != b.effect.canonical_key()
        || a.grade.canonical_key() != b.grade.canonical_key()
        || pattern_shape(a.pattern.as_ref()) != pattern_shape(b.pattern.as_ref())
    {
        return false;
    }
    match a.kind {
        TermKind::Var => return same_var(scope, &a.name, &b.name),
        TermKind::Refine => {
            let mut inner = scope.to_vec();
            inner.push((a.name.clone(), b.name.clone()));
            if !alpha_formula(a.formula.as_ref(), b.formula.as_ref(), &inner) {
                return false;
            }
            return a.args.iter().zip(&b.args).all(|(x, y)| alpha_eq(x, y, scope));
        }
        TermKind::Let if !a.binds.is_empty() && !a.args.is_empty() => {
            if !alpha_binding(&a.binds[0], &b.binds[0], scope)
                || !alpha_eq(&a.args[0], &b.args[0], scope)
            {
                return false;
            }
            let mut inner = scope.to_vec();
            inner.push((a.binds[0].name.clone(), b.binds[0].name.clone()));
            return a.args[1..]
                .iter()
                .zip(&b.args[1..])
                .all(|(x, y)| alpha_eq(x, y, &inner));
        }
        TermKind::Match => {
            if !a.args.iter().zip(&b.args).all(|(x, y)| alpha_eq(x, y, scope)) {
                return false;
            }
            for (ca, cb) in a.cases.iter().zip(&b.cases) {
                if pattern_shape(ca.pattern.as_ref()) != pattern_shape(cb.pattern.as_ref()) {
                    return false;
                }
                let mut inner = scope.to_vec();
                let va = pattern_order(ca.pattern.as_ref());
                let vb = pattern_order(cb.pattern.as_ref());
                for (xa, xb) in va.into_iter().zip(vb) {
                    inner.push((xa, xb));
                }
                let ok = match (ca.body.as_deref(), cb.body.as_deref()) {
                    (None, None) => true,
                    (Some(x), Some(y)) => alpha_eq(x, y, &inner),
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            return true;
        }
        _ => {}
    }
    if a.name != b.name || !alpha_formula(a.formula.as_ref(), b.formula.as_ref(), scope) {
        return false;
    }
    let mut inner = scope.to_vec();
    for (ba, bb) in a.binds.iter().zip(&b.binds) {
        if !alpha_binding(ba, bb, &inner) {
            return false;
        }
        inner.push((ba.name.clone(), bb.name.clone()));
    }
    a.args
        .iter()
        .zip(&b.args)
        .all(|(x, y)| alpha_eq(x, y, &inner))
}

fn alpha_binding(a: &Binding, b: &Binding, scope: &[(String, String)]) -> bool {
    if a.mult != b.mult || a.implicit != b.implicit || a.instance != b.instance {
        return false;
    }
    match (a.ty.as_deref(), b.ty.as_deref()) {
        (None, None) => true,
        (Some(ta), Some(tb)) => alpha_eq(ta, tb, scope),
        _ => false,
    }
}
