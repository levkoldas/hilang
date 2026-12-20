// Package syntax implements the HILANG front end: NFC normalization, lexing with
// layout tokens, a hand-written recursive-descent/Pratt parser producing a
// concrete syntax tree, and a deterministic formatter.
package syntax

import (
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// File is the root of a parsed HILANG source file. Module is the qualified module
// name, Decls are the top-level declarations in source order, and Spans holds
// every span produced by the lexer (in token order).
type File struct {
	Module     string
	ModuleSpan ir.Span // the `module` header
	Decls      []Decl
	Spans      []ir.Span
	FileHash   hash.Hash
	Comments   []Comment
	ProofNotes []string
	Attributes []Attribute
	Source     []byte // NFC-normalized source bytes
}

// TokenKind classifies a lexical token.
type TokenKind uint8

const (
	TokEOF TokenKind = iota
	TokIdent
	TokQIdent
	TokInt
	TokFloat
	TokString
	TokChar
	TokKeyword
	TokSymbol
	TokComment
	TokDocComment
	TokProofNote
	TokNewline
	TokIndent
	TokDedent
	TokInvalid
)

func (k TokenKind) String() string {
	return [...]string{
		"EOF", "IDENT", "QIDENT", "INT", "FLOAT", "STRING", "CHAR", "KEYWORD",
		"SYMBOL", "COMMENT", "DOC", "PROOFNOTE", "NEWLINE",
		"INDENT", "DEDENT", "INVALID",
	}[k]
}

// Token carries the token text, its byte span in normalized source, and its
// 1-based line/column location.
type Token struct {
	Kind   TokenKind
	Text   string
	Span   ir.Span
	Line   int
	Column int
}

// Is reports whether the token has the given kind and text.
func (t Token) Is(k TokenKind, text string) bool { return t.Kind == k && t.Text == text }

// DeclKind enumerates the top-level declaration forms of the surface grammar.
type DeclKind uint8

const (
	DeclImport DeclKind = iota
	DeclEffect
	DeclHandler
	DeclData
	DeclType
	DeclFn
	DeclTheorem
	DeclLemma
	DeclProtocol
	DeclMacro
	DeclInstance
	DeclMeasure
	DeclStructure // structure S (params) where fields
	DeclClass     // class C (params) where method signatures (Fields)
	DeclMutual    // mutual … end: Where holds the mutually recursive declarations
)

// declKeywords spells each declaration kind as the keyword beginning it.
var declKeywords = [...]string{
	"import", "effect", "handler", "data", "type", "fn", "theorem", "lemma",
	"protocol", "macro", "instance", "measure", "structure", "class", "mutual",
}

func (k DeclKind) String() string { return declKeywords[k] }

// Decl is a uniform concrete-syntax declaration node. Unused fields are left
// zero-valued; every production of decl is represented by this one type so
// that passes can walk declarations uniformly.
type Decl struct {
	Kind       DeclKind
	Name       string     // declared identifier
	Path       string     // qualified name (import path, handler effect)
	Alias      string     // import alias
	Hash       string     // import hash literal
	Modifiers  []string   // total, partial, pure, linear, erased, ...
	TypeArgs   []TypeExpr // handler effect arguments: `handler h : State Int`
	Extends    []TypeExpr // class superclasses: `class Ord (a : Type) extends Eq a`
	Binders    []Binder   // function/handler/instance binders; data/structure/class parameter telescope
	Result     *TypeExpr  // declared return type; data result (index) type; instance class type
	Effect     *Row       // declared effect row
	Grade      *GradeExpr // declared grade
	Contracts  []Contract // requires/ensures/decreases/...
	Body       *Expr      // definition body, when present
	Proof      *Proof     // theorem/lemma/law proof
	Where      []Decl     // a mutual block's declarations; a class's laws; an instance's law proofs
	Ops        []OpDecl   // effect operations
	Ctors      []CtorDecl // data constructors
	Clauses    []Clause   // handler clauses; instance method definitions; class default methods
	Fields     []Field    // structure fields, class methods, protocol roles
	Attributes []Attribute
	Docs       []string // /// documentation attached to the declaration
	Notes      []string // //! proof notes attached to the declaration
	Span       ir.Span
}

// BinderKind distinguishes ordinary, implicit, and instance binders.
type BinderKind uint8

const (
	BinderExplicit BinderKind = iota
	BinderImplicit
	BinderInstance
)

// Binder is one parameter binding, with an optional QTT multiplicity.
type Binder struct {
	Kind BinderKind
	Mult Mult // 0, 1, or unrestricted (omega)
	// MultGiven reports a written multiplicity: an implicit binder of a
	// function declaration without one gets an inferred multiplicity.
	MultGiven bool
	Name      string
	Type      *TypeExpr
	Span      ir.Span
}

// Mult is a QTT multiplicity; values match ir.Mult.
type Mult = ir.Mult

const (
	Erased       = ir.Erased
	Linear       = ir.Linear
	Unrestricted = ir.Unrestricted
)

// TypeKind enumerates the concrete-syntax type forms.
type TypeKind uint8

const (
	TypeName     TypeKind = iota // Path with Args (includes tyvars and type constructors)
	TypeUniverse                 // Type u
	TypeProp
	TypeSProp
	TypeRefine      // {x : T | formula}
	TypeArrow       // dependent function: Binders -> Result
	TypeSigma       // dependent pair: Binders ** Result
	TypeMult        // multiplicity-qualified type
	TypeComputation // T ! row
	TypeGraded      // T [grade]
	TypeParen
	TypeCap    // cap<Resource, Rights, Role>: Cap
	TypeSess   // sess role: an endpoint of a protocol role (Name)
	TypeSum    // T + U
	TypeLens   // lens T U
	TypeApp    // built-in type application: Stream<A, B, C>, ...
	TypeLit    // integer literal argument: Vect 0 a
	TypeOp     // arithmetic on index terms: Vect (n * 2) a (Name is the operator)
	TypeForall // ∀ a (b : K). Result: implicit, erased Binders over Result
)

func (k TypeKind) String() string {
	return [...]string{
		"name", "universe", "prop", "sprop", "refine", "arrow", "sigma", "mult",
		"computation", "graded", "paren", "cap", "sess", "sum", "lens", "app",
		"lit", "op", "forall",
	}[k]
}

// TypeExpr is a concrete-syntax type node. Name holds an identifier or dotted
// path; Args holds type arguments; Binder/Result encode dependent forms;
// Left/Right encode binary forms. Type arguments are terms: an argument may
// be a TypeLit, a TypeOp, or a TypeSum whose operands are terms (`n + 1`);
// the elaborator decides by the operands' sorts.
type TypeExpr struct {
	Kind     TypeKind
	Name     string
	Args     []TypeExpr
	Mult     Mult
	Universe int
	Binder   *Binder
	Binders  []Binder
	Result   *TypeExpr
	Left     *TypeExpr
	Right    *TypeExpr
	Row      *Row
	Grade    *GradeExpr
	Pred     *Formula // refinement predicate
	Cap      *CapType // TypeCap
	Span     ir.Span
}

// EffectfulArrow is the Name of a TypeArrow written `=>`: the arrow whose
// latent row is the default effectful row (specification §1.5).
const EffectfulArrow = "=>"

func arrowName(token string) string {
	if token == EffectfulArrow {
		return EffectfulArrow
	}
	return ""
}

// RowKind distinguishes an explicit row, a row variable, and the empty row.
type RowKind uint8

const (
	RowSet RowKind = iota
	RowVar
	RowEmpty
)

// Row is an effect row: {label, ... | tail}.
type Row struct {
	Kind  RowKind
	Name  string // row variable name, when Kind == RowVar
	Tail  string // row variable appearing after '|'
	Items []Label
	Span  ir.Span
}

// Label is a single effect label, optionally applied to type arguments.
type Label struct {
	Name string
	Args []TypeExpr
	Span ir.Span
}

// GradeKind enumerates grade expressions.
type GradeKind uint8

const (
	GradeInt GradeKind = iota
	GradeVar
	GradeInf
	GradeAdd
	GradeMul
	GradeCeil
	GradeMin
	GradeMax
	GradeSub // a - b: linear arithmetic of the Int and Nat parameters
)

// GradeExpr is a grade expression from the quantitative grade algebra.
type GradeExpr struct {
	Kind  GradeKind
	Value uint64
	Name  string
	Args  []GradeExpr
	Term  *Expr
	Span  ir.Span
}

// ContractKind enumerates declaration and function contracts.
type ContractKind uint8

const (
	ContractRequires ContractKind = iota
	ContractEnsures
	ContractDecreases
	ContractTerminationBy
	ContractDecreasingBy
	ContractAllocation
	ContractStack
	ContractFlow
	ContractConstantTime
	ContractProofBudget
	ContractSolver
	ContractNoRace
	ContractNoSyscall
	ContractNoAlloc
	contractKinds // the number of contract kinds
)

func (k ContractKind) String() string {
	return [...]string{
		"requires", "ensures", "decreases", "termination_by", "decreasing_by",
		"allocation", "stack", "flow", "constant_time", "proof_budget", "solver",
		"no_race", "no_syscall", "no_alloc",
	}[k]
}

// Contract is one contract annotation. Pred is the requires/ensures
// predicate; Text holds a flow clause or option text; Term/Tactics/Grade
// hold structured operands where applicable.
type Contract struct {
	Kind    ContractKind
	Pred    *Formula
	Text    string
	Term    *Expr
	Tactics []Tactic
	Grade   *GradeExpr
	Values  []string
	Span    ir.Span
}

// Attribute is a single @[name(arg, ...)] annotation.
type Attribute struct {
	Name string
	Args []AttrArg
	Span ir.Span
}

// AttrArg is one attribute argument, `name` or `name(v, …)`: Span covers
// it whole, ValueSpans each value.
type AttrArg struct {
	Name       string
	Values     []string
	ValueSpans []ir.Span
	Span       ir.Span
}

// CommentKind distinguishes line, block, documentation, and proof-note comments.
type CommentKind uint8

const (
	CommentLine CommentKind = iota
	CommentBlock
	CommentDoc
	CommentProofNote
)

// Comment retains source trivia; the CST keeps comments for tools and proof notes.
type Comment struct {
	Kind CommentKind
	Text string
	Span ir.Span
}

// OpDecl is an operation signature inside an effect declaration.
type OpDecl struct {
	Name string
	Type *TypeExpr
	Span ir.Span
}

// CtorDecl is a constructor signature inside a data declaration.
type CtorDecl struct {
	Name string
	Type *TypeExpr
	Span ir.Span
}

// Clause is a handler clause: op patterns => expr.
type Clause struct {
	Name     string
	Patterns []Pattern
	Body     *Expr
	Span     ir.Span
}

// Field is a named field of a protocol, region, or feature declaration. A
// protocol field is a role and its local session type (Session; Type is
// nil).
type Field struct {
	Name    string
	Type    *TypeExpr
	Session *SessionType
	Span    ir.Span
}

// PatternKind enumerates pattern forms.
type PatternKind uint8

const (
	PatternIdent PatternKind = iota
	PatternWildcard
	PatternLiteral
	PatternCtor
	PatternTuple
	PatternInl
	PatternInr
)

// Pattern is a concrete-syntax pattern.
type Pattern struct {
	Kind PatternKind
	Name string  // identifier, constructor name, or literal text (decoded for strings and chars)
	Lit  LitKind // literal patterns
	Args []Pattern
	Span ir.Span
}

// MatchCase is one arm of a match expression.
type MatchCase struct {
	Patterns []Pattern
	Body     *Expr
	Span     ir.Span
}

// ExprKind enumerates expression forms.
type ExprKind uint8

const (
	ExprIdent ExprKind = iota
	ExprLit
	ExprLambda
	ExprApp
	ExprLet
	ExprIf
	ExprMatch
	ExprBy
	ExprAtomic
	ExprHandle
	ExprPerform
	ExprResume
	ExprThrow
	ExprDrop
	ExprRevise
	ExprRevoke
	ExprComptime
	ExprQuote
	ExprUnquote
	ExprBorrow
	ExprConsume
	ExprRegion
	ExprAs
	ExprField
	ExprCast
	ExprTuple
	ExprInl
	ExprInr
	ExprRefl
	ExprAssume
	ExprTick
	ExprSynchronous
	ExprBlock // layout or brace block: Args are the statements
	ExprOp
	ExprUnary
	ExprBind    // block statement `let x ← e`: Name, Mult, Value
	ExprPure    // `pure e`: Value
	ExprRecord  // `{ x := e, … }`: Inits
	ExprType    // a sort in expression position (`Type`, `Type 1`, `Prop`, `SProp`): Type
	ExprTypeArg // explicit type argument `@T` of an application: Type
)

func (k ExprKind) String() string {
	return [...]string{
		"ident", "lit", "lambda", "app", "let", "if", "match", "by", "atomic",
		"handle", "perform", "resume", "throw", "drop", "revise",
		"revoke", "comptime", "quote", "unquote", "borrow", "consume",
		"region", "as", "field", "cast", "tuple", "inl", "inr", "refl",
		"assume", "tick", "synchronous", "block", "op", "unary", "bind", "pure", "record", "type", "type-arg",
	}[k]
}

// LitKind distinguishes literal atoms.
type LitKind uint8

const (
	LitInt LitKind = iota
	LitFloat
	LitString
	LitChar
	LitBool
)

// Expr is a concrete-syntax expression node. Fn/Args/Value/Body/Then/Else
// encode application, binding, and branching.
//
// A block (ExprBlock) lists its statements in Args. A statement is an
// ExprLet with a nil Body (`let x = e`, scoping over the statements after
// it), an ExprBind (`let x ← e`), or an expression evaluated for its effect;
// the last statement is an expression and gives the block's value. A block
// of one statement is represented by that statement.
type Expr struct {
	Kind    ExprKind
	Span    ir.Span
	Name    string // identifier, path, operator, or keyword text
	Text    string // literal text (decoded for strings and chars)
	Lit     LitKind
	Mult    Mult
	Binders []Binder
	Fn      *Expr
	Args    []*Expr
	Value   *Expr
	Body    *Expr
	Then    *Expr
	Else    *Expr
	Scrut   *Expr
	Cases   []MatchCase
	Type    *TypeExpr
	Tactics []Tactic
	Pred    *Formula    // assume
	Inits   []FieldInit // record construction
}

// FieldInit is one `name := value` of a record construction.
type FieldInit struct {
	Name  string
	Value *Expr
	Span  ir.Span
}

// ProofKind distinguishes tactic blocks from term proofs.
type ProofKind uint8

const (
	ProofTactic ProofKind = iota
	ProofTerm
)

// Proof is the right-hand side of a theorem, lemma, or law.
type Proof struct {
	Kind    ProofKind
	Tactics []Tactic
	Term    *Expr
	Span    ir.Span
}

// Tactic is a proof tactic invocation: IDENT tactic_arg*.
type Tactic struct {
	Name  string
	Args  []string
	Terms []Expr
	Span  ir.Span
}
