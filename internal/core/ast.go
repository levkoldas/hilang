// Package core implements the HILANG kernel, bidirectional elaborator and the
// semantic checks that admit a CORE module. Data produced by Elaborate is a
// canonical CBOR encoding of ModuleData; Check is the sole admission point.
package core

import (
	"fmt"
	"hilang/internal/cert"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"math"
	"sort"
	"strconv"
	"strings"
)

// TermKind enumerates CORE terms. Types are terms: Π, Σ, refinements, rows,
// grades and capabilities are all first-class CORE nodes.
type TermKind uint8

const (
	KVar TermKind = iota
	KLit
	KUnit
	KLam
	KApp
	KLet
	KIf
	KMatch
	KProd
	KProj
	KInl
	KInr
	KPerform
	KHandle
	KResume
	KNewRegion
	KReset
	KDrop
	KBorrow
	KProof
	KCast
	KAssume
	KTick
	KAtomic
	KPrim
	KType
	KProp
	KSProp
	KPi
	KSigma
	KRefine
	KCap
	KSess
	KGrade
	KRow
	KSum
	KCon
	KComputation
	KGradeAnn
	KMult
)

func (k TermKind) String() string {
	return [...]string{
		"var", "lit", "unit", "lam", "app", "let", "if", "match", "prod",
		"proj", "inl", "inr", "perform", "handle", "resume", "newregion",
		"reset", "drop", "borrow", "proof", "cast", "assume", "tick",
		"atomic", "prim", "Type", "Prop", "SProp", "Pi", "Sigma", "refine",
		"cap", "sess", "grade", "row", "sum", "con", "computation", "graded",
		"mult",
	}[k]
}

// PatternKind enumerates CORE patterns.
type PatternKind uint8

const (
	PatVar PatternKind = iota
	PatWildcard
	PatLiteral
	PatCtor
	PatTuple
	PatInl
	PatInr
)

// Binding is one CORE binder. Mult is the QTT multiplicity (0, 1 or ω).
type Binding struct {
	Name     string
	Mult     ir.Mult
	Type     *Term
	Implicit bool
	Instance bool
	Span     ir.Span
}

// Pattern is a CORE pattern used by match and handler clauses.
// For a constructor pattern, the first Implicit Args bind the
// constructor's index variables (erased; written by the elaborator).
type Pattern struct {
	Kind     PatternKind
	Name     string
	Args     []*Pattern
	Lit      string
	Implicit int
	Span     ir.Span
}

// Case is one match arm.
type Case struct {
	Pattern *Pattern
	Body    *Term
	Span    ir.Span
}

// Row is an ACUI effect row. Labels are canonical and sorted; Tail is 0 when
// the row is closed.
type Row struct {
	Labels []string
	Tail   string
	Closed bool
}

func (r Row) String() string {
	parts := make([]string, 0, len(r.Labels)+1)
	parts = append(parts, r.Labels...)
	if r.Tail != "" {
		parts = append(parts, "|"+r.Tail)
	}
	if len(parts) == 0 {
		return "∅"
	}
	return "{" + strings.Join(parts, ", ") + "}"
}

// Contains reports whether a row syntactically contains a label.
func (r Row) Contains(label string) bool {
	for _, l := range r.Labels {
		if l == label {
			return true
		}
	}
	return false
}

// Normalize sorts and deduplicates labels.
func (r Row) Normalize() Row {
	labels := append([]string(nil), r.Labels...)
	sort.Strings(labels)
	out := labels[:0]
	for _, l := range labels {
		if len(out) == 0 || out[len(out)-1] != l {
			out = append(out, l)
		}
	}
	return Row{Labels: out, Tail: r.Tail, Closed: r.Closed}
}

// Grade is a grade expression in the ordered semiring.
type Grade struct {
	Op    ir.GradeOp
	Value uint64
	Name  string
	Args  []*Grade
	Text  string
}

func (g Grade) String() string {
	switch g.Op {
	case ir.GZero:
		return "0"
	case ir.GOne:
		return "1"
	case ir.GInf:
		return "ω"
	case ir.GAdd, ir.GMul, ir.GMin, ir.GMax:
		op := "+"
		switch g.Op {
		case ir.GMul:
			op = "*"
		case ir.GMin:
			op = "min"
		case ir.GMax:
			op = "max"
		}
		parts := make([]string, 0, len(g.Args))
		for _, a := range g.Args {
			parts = append(parts, a.String())
		}
		return op + "(" + strings.Join(parts, ",") + ")"
	case ir.GCeil:
		return "⌈" + g.Text + "⌉"
	case ir.GVar:
		if g.Name == "" {
			return g.Text
		}
		return g.Name
	default:
		return strconv.FormatUint(g.Value, 10)
	}
}

// CompOp is a comparison in the refinement logic.
type CompOp uint8

const (
	CompLe CompOp = iota
	CompLt
	CompEq
	CompNe
	CompGe
	CompGt
)

func (c CompOp) String() string {
	return [...]string{"≤", "<", "=", "≠", "≥", ">"}[c]
}

// LogicOp is a connective in the refinement logic.
type LogicOp uint8

const (
	FormAtom LogicOp = iota
	FormAnd
	FormOr
	FormNot
	FormTrue
	FormFalse
	FormForall
	FormExists
)

// Formula is a proposition in the Presburger/BV/ADT fragment understood by
// the refinement kernel. Text preserves the source spelling for diagnostics.
//
// A quantifier (FormForall, FormExists) binds Var over the integers in
// [Left, Right] — Left nil is unbounded below, Right nil unbounded above —
// with body Args[0]. Var is %d for a quantifier at nesting depth d, so the
// variables bound along any path are distinct and never captured
// (quantifier.go).
type Formula struct {
	Kind  LogicOp
	Comp  CompOp
	Left  *LinExpr
	Right *LinExpr
	Args  []*Formula
	Var   string
	Text  string
	Span  ir.Span
}

func (f *Formula) String() string {
	if f == nil {
		return "true"
	}
	switch f.Kind {
	case FormAnd, FormOr:
		op := " ∧ "
		if f.Kind == FormOr {
			op = " ∨ "
		}
		parts := make([]string, 0, len(f.Args))
		for _, a := range f.Args {
			parts = append(parts, a.String())
		}
		return "(" + strings.Join(parts, op) + ")"
	case FormNot:
		return "¬" + f.Args[0].String()
	case FormTrue:
		return "true"
	case FormFalse:
		return "false"
	case FormForall, FormExists:
		if f.Text != "" {
			return f.Text
		}
		q, lo, hi := "∀", "-∞", "∞"
		if f.Kind == FormExists {
			q = "∃"
		}
		if f.Left != nil {
			lo = f.Left.String()
		}
		if f.Right != nil {
			hi = f.Right.String()
		}
		return "(" + q + " " + f.Var + " ∈ [" + lo + ", " + hi + "], " + f.Args[0].String() + ")"
	default:
		if f.Text != "" {
			return f.Text
		}
		return f.Left.String() + " " + f.Comp.String() + " " + f.Right.String()
	}
}

// LinExpr is an affine integer expression with named variables.
type LinExpr struct {
	Const int64
	Coeff map[string]int64
	Terms []*Term
}

func (l *LinExpr) String() string {
	if l == nil {
		return "0"
	}
	keys := make([]string, 0, len(l.Coeff))
	for k, c := range l.Coeff {
		if c != 0 {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys)+1)
	if l.Const != 0 || len(keys) == 0 {
		parts = append(parts, formatInt(l.Const))
	}
	for _, k := range keys {
		switch c := l.Coeff[k]; c {
		case 1:
			parts = append(parts, k)
		case -1:
			parts = append(parts, "-"+k)
		case math.MinInt64:
			parts = append(parts, "("+formatInt(c)+")*"+k)
		default:
			parts = append(parts, strconv.FormatInt(c, 10)+"*"+k)
		}
	}
	return strings.Join(parts, " + ")
}

// ProofKind enumerates kernel proof term forms.
type ProofKind uint8

const (
	PRefl ProofKind = iota
	PSym
	PTrans
	PCongr
	PAssumption
	PSMT
	PInduction
	PSimp
	PRewrite
	PExact
	// PDecrease is a function's termination proof: one proof per
	// decrease goal of its recursive calls, in order (decrease.go).
	PDecrease
	// PHave instantiates a law (Tactic: a theorem, a class law, or an
	// induction hypothesis of a generalized induction) at the arguments
	// Formula records (the application atom law(a₁,…,aₙ)) and checks
	// Args[0] with the instance as a hypothesis (lawful.go).
	PHave
	// PIntro proves a universal ∀ v ∈ [lo, hi], φ by Args[0], a proof of
	// φ at the fresh variable Tactic names under lo ≤ Tactic ≤ hi.
	PIntro
)

func (k ProofKind) String() string {
	names := [...]string{
		"refl", "sym", "trans", "congr", "assumption", "smt_cert",
		"induction", "simp", "rewrite", "exact", "decrease", "have", "intro",
	}
	if int(k) < len(names) {
		return names[k]
	}
	return "proof(" + strconv.Itoa(int(k)) + ")"
}

// Certificate is the kernel-admitted proof record for one obligation.
type Certificate struct {
	Version   uint64
	Source    hash.Hash
	Goal      hash.Hash
	Solver    string
	Proof     []byte
	Checker   string
	EnvDigest hash.Hash
}

// Cert converts the certificate to the shared cert package representation.
func (c *Certificate) Cert() cert.Certificate {
	return cert.Certificate{
		Version: c.Version, Source: c.Source, Goal: c.Goal, Solver: c.Solver,
		Proof: append([]byte(nil), c.Proof...), Checker: c.Checker,
		EnvDigest: c.EnvDigest,
	}
}

// Hash returns the content address of the certificate payload.
func (c *Certificate) Hash() hash.Hash {
	if c == nil {
		return hash.Hash{}
	}
	var scratch [256]byte
	e := wireEncoder{Encoder: scratch[:0]}
	e.certificate(c)
	return hash.Bytes(e.Encoder)
}

// Proof is a kernel proof term (see proofcheck.go). Goal records the
// proposition a subproof claims, which the kernel checks against the goal
// it derives; Formula is a cited hypothesis or the name a rewrite step
// uses; Tactic is a rewrite step's kind or an induction's variable.
// Every certificate is replayed.
type Proof struct {
	Kind    ProofKind
	Goal    string
	Args    []*Proof
	Formula string
	Tactic  string
	Cert    *Certificate
	Span    ir.Span
}

// Obligation is one generated proof obligation.
type Obligation struct {
	ID          uint64
	Kind        string
	Goal        string
	Assumptions []string
	Formula     *Formula
	Span        ir.Span
	CertHash    hash.Hash
	Discharged  bool
	Solver      string
}

// Contract is an elaborated declaration contract.
type Contract struct {
	Kind    string
	Text    string
	Formula *Formula
	Term    *Term
	Grade   *Grade
	Values  []string
	Span    ir.Span
}

// Op is an effect operation signature.
type Op struct {
	Name string
	Type *Term
	Span ir.Span
}

// Ctor is a data constructor signature.
type Ctor struct {
	Name string
	Type *Term
	Span ir.Span
}

// Clause is one handler operation clause.
type Clause struct {
	Name     string
	Patterns []*Pattern
	Body     *Term
	Span     ir.Span
}

// Field is a named field of a protocol, region or feature declaration.
type Field struct {
	Name string
	Type *Term
	Span ir.Span
}

// Decl is one elaborated top-level declaration.
type Decl struct {
	Kind          string
	Name          string
	Modifiers     []string
	Params        []*Binding
	Result        *Term
	Effect        Row
	Grade         Grade
	Body          *Term
	Proof         *Proof
	Contracts     []*Contract
	Ops           []*Op
	Ctors         []*Ctor
	Clauses       []*Clause
	Fields        []*Field
	Attributes    []string
	Metric        *Term
	DecreaseProof *Proof
	// LawLHS and LawRHS are the sides of an @[law] equation over data, as
	// CORE terms in the theorem's parameters: the mid-end rewrites calls
	// matching LawLHS to LawRHS (laws over Int are rewritten by the
	// backend instead; see Laws).
	LawLHS, LawRHS *Term
	ProofBudget    uint64
	Solver         string
	Span           ir.Span
}

// Diagnostic is a structured CORE diagnostic.
type Diagnostic struct {
	Code    string
	Span    ir.Span
	Message string
}

func (d Diagnostic) Error() string {
	if d.Span.Lo == 0 && d.Span.Hi == 0 {
		return d.Code + ": " + d.Message
	}
	return fmt.Sprintf("%s@%d:%d: %s", d.Code, d.Span.Lo, d.Span.Hi, d.Message)
}

// ModuleData is the payload of an ir.Module at IRKind CORE or ELAB.
type ModuleData struct {
	Version      uint64
	Module       string
	Source       hash.Hash
	Spans        []ir.Span
	Decls        []Decl
	Obligations  []Obligation
	Certificates []Certificate
	ProofsErased uint64
	Diagnostics  []Diagnostic
}

// Term is one CORE node. Args holds children in order; Binds holds the
// binders of a Π, Σ, λ, let, match, region or handler node. Type is the
// synthesized type filled by elaboration and re-checked by the kernel.
type Term struct {
	ID       ir.NodeID
	Span     ir.Span
	Kind     TermKind
	Name     string
	Text     string
	Value    uint64
	Mult     ir.Mult
	Universe uint32
	Args     []*Term
	Binds    []*Binding
	Type     *Term
	Effect   Row
	Grade    Grade
	Formula  *Formula
	Cases    []*Case
	Pattern  *Pattern
	Proof    *Proof
}

// IsType reports whether a term node is a type former.
func (t *Term) IsType() bool {
	switch t.Kind {
	case KType, KProp, KSProp, KPi, KSigma, KRefine, KCap, KSess, KGrade,
		KRow, KSum, KCon, KComputation, KGradeAnn, KMult:
		return true
	}
	return false
}

// String renders a CORE term for diagnostics.
func (t *Term) String() string {
	if t == nil {
		return "‹nil›"
	}
	switch t.Kind {
	case KVar:
		return t.Name
	case KLit:
		return t.Text
	case KUnit:
		return "()"
	case KLam:
		parts := make([]string, 0, len(t.Binds))
		for _, b := range t.Binds {
			parts = append(parts, multString(b.Mult)+" "+b.Name)
		}
		return "λ " + strings.Join(parts, " ") + ". " + t.Args[0].String()
	case KApp:
		parts := make([]string, 0, len(t.Args))
		for _, a := range t.Args {
			parts = append(parts, a.String())
		}
		return "(" + strings.Join(parts, " ") + ")"
	case KLet:
		return "let " + t.Binds[0].Name + " = " + t.Args[0].String() + " in " + t.Args[1].String()
	case KIf:
		return "if " + t.Args[0].String() + " then " + t.Args[1].String() + " else " + t.Args[2].String()
	case KPi, KSigma:
		if t.Kind == KSigma && len(t.Binds) == 1 && !namedBinder(t.Binds[0].Name) && t.Binds[0].Mult == ir.Unrestricted {
			// A non-dependent product: A ** B (right-associative).
			first := t.Binds[0].Type.String()
			if k := t.Binds[0].Type.Kind; k == KSigma || k == KPi || k == KSum {
				first = "(" + first + ")"
			}
			return first + " ** " + t.Args[0].String()
		}
		parts := make([]string, 0, len(t.Binds))
		for _, b := range t.Binds {
			parts = append(parts, multString(b.Mult)+" "+b.Name+":"+b.Type.String())
		}
		if t.Kind == KSigma {
			return "(" + strings.Join(parts, ", ") + ") ** " + t.Args[0].String()
		}
		// An arrow shows the row it performs when applied (latentRow), so
		// two arrows that differ only in where their rows are latent print
		// differently.
		cod := unwrapComputation(t.Args[0])
		r := latentRow(t)
		if len(t.Binds) > 1 {
			r = t.Effect
			if t.Args[0] != nil && t.Args[0].Kind == KComputation {
				r = rowUnion(r, t.Args[0].Effect)
			}
		}
		if len(r.Labels) == 0 && r.Tail == "" {
			return "(" + strings.Join(parts, ", ") + ") -> " + cod.String()
		}
		text := cod.String()
		if cod != nil && cod.Kind == KPi {
			text = "(" + text + ")"
		}
		return "(" + strings.Join(parts, ", ") + ") -> " + text + " ! " + r.String()
	case KRefine:
		return "{v : " + t.Args[0].String() + " | " + t.Formula.String() + "}"
	case KCon:
		if len(t.Args) == 0 {
			return t.Name
		}
		parts := make([]string, 0, len(t.Args))
		for _, a := range t.Args {
			parts = append(parts, a.String())
		}
		return t.Name + "<" + strings.Join(parts, ", ") + ">"
	case KPerform:
		parts := make([]string, 0, len(t.Args))
		for _, a := range t.Args {
			parts = append(parts, a.String())
		}
		return "perform " + t.Name + "(" + strings.Join(parts, ", ") + ")"
	case KType:
		if t.Universe == 0 {
			return "Type"
		}
		return "Type " + strconv.Itoa(int(t.Universe))
	case KProp:
		return "Prop"
	case KSProp:
		return "SProp"
	case KCap:
		return capString(t)
	case KSess:
		if t.Text == "" {
			return "sess " + t.Name
		}
		if s, err := sessionFromTerm(t, nil); err == nil {
			return s.String()
		}
	case KSum:
		if len(t.Args) == 2 {
			return "(" + t.Args[0].String() + " + " + t.Args[1].String() + ")"
		}
	case KComputation:
		if len(t.Args) == 1 {
			return t.Args[0].String() + " ! " + t.Effect.String()
		}
	case KPrim:
		if len(t.Args) == 2 {
			return "(" + t.Args[0].String() + " " + t.Name + " " + t.Args[1].String() + ")"
		}
	case KProof:
		if t.Proof == nil {
			return "proof"
		}
		return "proof:" + t.Proof.Kind.String()
	}
	if t.Name != "" {
		return t.Kind.String() + " " + t.Name
	}
	return t.Kind.String()
}

func multString(m ir.Mult) string {
	switch m {
	case ir.Erased:
		return "0"
	case ir.Linear:
		return "1"
	default:
		return "ω"
	}
}
