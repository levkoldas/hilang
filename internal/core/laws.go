package core

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// LawExpr is one side of an algebraic law: Op is "var", "const", "+", "-"
// or "*".
type LawExpr struct {
	Op    string
	Name  string
	Value int64
	Args  []*LawExpr
}

func (e *LawExpr) String() string {
	switch e.Op {
	case "var":
		return e.Name
	case "const":
		return strconv.FormatInt(e.Value, 10)
	}
	return "(" + e.Args[0].String() + " " + e.Op + " " + e.Args[1].String() + ")"
}

func (e *LawExpr) vars(out map[string]bool) {
	if e.Op == "var" {
		out[e.Name] = true
	}
	for _, a := range e.Args {
		a.vars(out)
	}
}

// Law is a kernel-proved equation used as the rewrite rule LHS → RHS.
type Law struct {
	Name     string
	LHS, RHS *LawExpr
}

// Laws extracts the module's laws — the theorems marked @[law] — and checks that each is usable by the optimizer: an
// unconditional equation over integer parameters built from +, - and *
// (identities of ℤ under these operations hold in every quotient ring
// ℤ/2ⁿ, so a law proved over ℤ is sound for wrapping machine arithmetic),
// whose left side is an operation to match on and binds every variable of
// the right side.
//
// Laws over data (TermLaw) are not among them: the CORE mid-end applies
// those.
func Laws(md ModuleData) ([]Law, error) {
	var out []Law
	for _, d := range md.Decls {
		if !isLaw(&d) || !integerLaw(&d) {
			continue
		}
		l, err := lawOf(&d)
		if err != nil {
			return nil, typeError(d.Span, "law %s: %v", d.Name, err)
		}
		out = append(out, l)
	}
	return out, nil
}

// isLaw reports an @[law] theorem or lemma (the registry admits the
// attribute on nothing else).
func isLaw(d *Decl) bool { return d.HasAttr("law") }

// integerLaw reports a law over Int parameters only: an algebraic
// identity the backend applies to machine arithmetic. Any other law is a
// rewrite of CORE terms (Decl.LawLHS → Decl.LawRHS).
func integerLaw(d *Decl) bool {
	for _, b := range d.Params {
		if !isIntType(b.Type) {
			return false
		}
	}
	return true
}

func lawOf(d *Decl) (Law, error) {
	// The kernel admitted the theorem with its proof; the module the
	// backend reads may have had its proofs erased since.
	for _, c := range d.Contracts {
		if c.Kind == "requires" {
			return Law{}, fmt.Errorf("is conditional; optimizer laws must hold unconditionally")
		}
	}
	params := map[string]bool{}
	for _, b := range d.Params {
		if b.Type == nil || b.Type.Kind != KCon || b.Type.Name != "Int" {
			return Law{}, fmt.Errorf("parameter %s must be an Int", b.Name)
		}
		params[b.Name] = true
	}
	if d.Result == nil || d.Result.Kind != KRefine || d.Result.Formula == nil {
		return Law{}, fmt.Errorf("statement is not an equation")
	}
	text := d.Result.Formula.Text
	lhsText, rhsText, ok := strings.Cut(text, "=")
	if !ok || strings.ContainsAny(lhsText+rhsText, "=<>≤≥≠!") {
		return Law{}, fmt.Errorf("statement %q is not a single equation", text)
	}
	lhs, err := parseLawExpr(lhsText)
	if err != nil {
		return Law{}, err
	}
	rhs, err := parseLawExpr(rhsText)
	if err != nil {
		return Law{}, err
	}
	used := map[string]bool{}
	lhs.vars(used)
	rhs.vars(used)
	for v := range used {
		if !params[v] {
			return Law{}, fmt.Errorf("%s is not a quantified parameter", v)
		}
	}
	l := Law{Name: d.Name, LHS: lhs, RHS: rhs}
	if !l.Usable() {
		return Law{}, fmt.Errorf("%s is not a usable rewrite: the left side must be an operation binding every variable of the right side", text)
	}
	return l, nil
}

// Usable reports whether LHS → RHS is a rewrite rule: the left side is an
// operation, and every variable of the right side occurs in it.
func (l Law) Usable() bool {
	from, to := l.LHS, l.RHS
	if from.Op == "var" || from.Op == "const" {
		return false
	}
	have, need := map[string]bool{}, map[string]bool{}
	from.vars(have)
	to.vars(need)
	for v := range need {
		if !have[v] {
			return false
		}
	}
	return true
}

// parseLawExpr parses e ::= t (('+'|'-') t)* ; t ::= f ('*' f)* ;
// f ::= INT | IDENT | '(' e ')' | '-' f.
func parseLawExpr(src string) (*LawExpr, error) {
	var toks []string
	for i := 0; i < len(src); {
		r := rune(src[i])
		switch {
		case unicode.IsSpace(r):
			i++
		case strings.ContainsRune("+-*()", r):
			toks = append(toks, string(r))
			i++
		case unicode.IsDigit(r):
			j := i
			for j < len(src) && unicode.IsDigit(rune(src[j])) {
				j++
			}
			toks = append(toks, src[i:j])
			i = j
		case unicode.IsLetter(r) || r == '_':
			j := i
			for j < len(src) && (unicode.IsLetter(rune(src[j])) || unicode.IsDigit(rune(src[j])) || src[j] == '_') {
				j++
			}
			toks = append(toks, src[i:j])
			i = j
		default:
			return nil, fmt.Errorf("unsupported symbol %q in law (only +, -, * over integers)", string(r))
		}
	}
	pos := 0
	peek := func() string {
		if pos < len(toks) {
			return toks[pos]
		}
		return ""
	}
	var expr, term, factor func() (*LawExpr, error)
	expr = func() (*LawExpr, error) {
		l, err := term()
		for err == nil && (peek() == "+" || peek() == "-") {
			op := toks[pos]
			pos++
			var r *LawExpr
			if r, err = term(); err == nil {
				l = &LawExpr{Op: op, Args: []*LawExpr{l, r}}
			}
		}
		return l, err
	}
	term = func() (*LawExpr, error) {
		l, err := factor()
		for err == nil && peek() == "*" {
			pos++
			var r *LawExpr
			if r, err = factor(); err == nil {
				l = &LawExpr{Op: "*", Args: []*LawExpr{l, r}}
			}
		}
		return l, err
	}
	factor = func() (*LawExpr, error) {
		t := peek()
		pos++
		switch {
		case t == "(":
			e, err := expr()
			if err != nil {
				return nil, err
			}
			if peek() != ")" {
				return nil, fmt.Errorf("missing ) in law")
			}
			pos++
			return e, nil
		case t == "-":
			f, err := factor()
			if err != nil {
				return nil, err
			}
			return &LawExpr{Op: "-", Args: []*LawExpr{{Op: "const"}, f}}, nil
		case t != "" && unicode.IsDigit(rune(t[0])):
			n, err := strconv.ParseInt(t, 10, 64)
			return &LawExpr{Op: "const", Value: n}, err
		case t != "" && (unicode.IsLetter(rune(t[0])) || t[0] == '_'):
			return &LawExpr{Op: "var", Name: t}, nil
		}
		return nil, fmt.Errorf("unexpected %q in law", t)
	}
	e, err := expr()
	if err == nil && pos != len(toks) {
		err = fmt.Errorf("trailing %q in law", toks[pos])
	}
	return e, err
}

// formulaExpr reads one side of a law's equation — applications of
// functions and constructors to variables and literals — as an expression.
func formulaExpr(f *syntax.Formula) (*syntax.Expr, error) {
	switch f.Kind {
	case syntax.FormulaVar:
		return &syntax.Expr{Kind: syntax.ExprIdent, Name: f.Name, Span: f.Span}, nil
	case syntax.FormulaInt:
		return &syntax.Expr{Kind: syntax.ExprLit, Lit: syntax.LitInt, Text: f.Name, Span: f.Span}, nil
	case syntax.FormulaFloat:
		return &syntax.Expr{Kind: syntax.ExprLit, Lit: syntax.LitFloat, Text: f.Name, Span: f.Span}, nil
	case syntax.FormulaString:
		return &syntax.Expr{Kind: syntax.ExprLit, Lit: syntax.LitString, Text: f.Name, Span: f.Span}, nil
	case syntax.FormulaChar:
		return &syntax.Expr{Kind: syntax.ExprLit, Lit: syntax.LitChar, Text: f.Name, Span: f.Span}, nil
	case syntax.FormulaApp:
		args := make([]*syntax.Expr, len(f.Args))
		for i, a := range f.Args {
			x, err := formulaExpr(a)
			if err != nil {
				return nil, err
			}
			args[i] = x
		}
		return &syntax.Expr{Kind: syntax.ExprApp, Fn: &syntax.Expr{Kind: syntax.ExprIdent, Name: f.Name, Span: f.Span}, Args: args, Span: f.Span}, nil
	}
	return nil, fmt.Errorf("%s is not an application of functions to variables", f)
}

// elabLawSides elaborates the sides of a law over data as CORE terms in
// the theorem's parameters (k), for the mid-end to rewrite with.
func (e *elaborator) elabLawSides(d *Decl, k *kenv, f *syntax.Formula) error {
	if f == nil || f.Kind != syntax.FormulaBinary || f.Op != "=" || len(f.Args) != 2 {
		return fmt.Errorf("law %s: the statement is not an equation", d.Name)
	}
	var sides [2]*Term
	for i, side := range f.Args {
		x, err := formulaExpr(side)
		if err != nil {
			return fmt.Errorf("law %s: %v", d.Name, err)
		}
		if sides[i], err = e.inferExpr(k, x); err != nil {
			return fmt.Errorf("law %s: %v", d.Name, err)
		}
	}
	d.LawLHS, d.LawRHS = sides[0], sides[1]
	return nil
}

// checkLawSides checks that a law's CORE sides are its proved statement
// and a rewrite the mid-end may apply: the left side is a call of a
// function, every parameter on the right occurs on the left, each called
// function is total and pure (so evaluating one side for the other
// changes nothing but the result's computation), and the sides denote the
// atoms of the statement goal. A law polymorphic in its erased type
// parameters holds at every type: the mid-end matches them as it matches
// the others (matchLaw) and instantiates the types of the right side.
func (env *proofEnv) checkLawSides(d *Decl, goal *Formula) error {
	params, types := map[string]bool{}, map[string]bool{}
	bind := map[string]*LinExpr{}
	for _, b := range d.Params {
		params[b.Name] = true
		bind[b.Name] = linAtom(b.Name)
		if b.Mult == ir.Erased {
			types[b.Name] = true
		}
	}
	if d.LawLHS.Kind != KApp || len(d.LawLHS.Args) == 0 || d.LawLHS.Args[0].Kind != KVar || params[d.LawLHS.Args[0].Name] {
		return fmt.Errorf("core: law %s: the left side is not a call of a function", d.Name)
	}
	lhsVars, rhsVars := map[string]bool{}, map[string]bool{}
	for _, side := range []struct {
		t    *Term
		vars map[string]bool
	}{{d.LawLHS, lhsVars}, {d.LawRHS, rhsVars}} {
		if err := env.lawTerm(side.t, params, types, side.vars); err != nil {
			return fmt.Errorf("core: law %s: %v", d.Name, err)
		}
	}
	for v := range rhsVars {
		if !lhsVars[v] {
			return fmt.Errorf("core: law %s: %s occurs only on the right side", d.Name, v)
		}
	}
	var vals [2]*LinExpr
	for i, t := range []*Term{d.LawLHS, d.LawRHS} {
		alts, err := env.evalDefinition(t, bind)
		if err != nil || len(alts) != 1 || alts[0].guard != nil {
			return fmt.Errorf("core: law %s: a side is not a term of the statement", d.Name)
		}
		vals[i] = alts[0].val
	}
	got, err := canonText(atomF(vals[0], CompEq, vals[1]))
	if err != nil {
		return err
	}
	want, err := canonText(goal)
	if err != nil {
		return err
	}
	if got != want {
		return fmt.Errorf("core: law %s: its sides %s are not its statement %s", d.Name, got, want)
	}
	return nil
}

// lawTerm checks one side of a law: calls of total pure functions,
// constructors and the parameters, applied to such terms, literals and
// (in erased positions) types: a type parameter of the law, or a closed
// type. vars collects the parameters it uses.
func (env *proofEnv) lawTerm(t *Term, params, types, vars map[string]bool) error {
	switch t.Kind {
	case KVar:
		if params[t.Name] {
			vars[t.Name] = true
			return nil
		}
		if _, ctor := env.k.ctors.Get(t.Name); ctor {
			return nil
		}
		d := env.decls.At(t.Name)
		if d == nil || d.Kind != "fn" || d.isPartial() || len(d.Effect.Labels) != 0 || d.Effect.Tail != "" {
			return fmt.Errorf("%s is not a total pure function", t.Name)
		}
		return nil
	case KLit:
		return nil
	case KApp:
		if len(t.Args) == 0 {
			return fmt.Errorf("%s is an empty application", t)
		}
		head, args := t.Args[0], t.Args[1:]
		if err := env.lawTerm(head, params, types, vars); err != nil {
			return err
		}
		var erased []bool
		if head.Kind == KVar && !params[head.Name] {
			erased = env.erasedArgs(head.Name)
		}
		for i, a := range args {
			if i < len(erased) && erased[i] {
				switch {
				case a.Kind == KVar && types[a.Name]:
					vars[a.Name] = true // matched as a parameter
				case termMentionsAny(a, params):
					return fmt.Errorf("type argument %s depends on a parameter and is not one", a)
				}
				continue
			}
			if err := env.lawTerm(a, params, types, vars); err != nil {
				return err
			}
		}
		return nil
	}
	return fmt.Errorf("%s is not a call, a variable or a literal", t)
}

// maxLawRewrites bounds the laws applied in turn at one node.
const maxLawRewrites = 8

// rewriteWithLaws applies the module's laws over data (LawLHS → LawRHS,
// checked by the kernel with the theorem) to the function bodies,
// innermost calls first, so a chain of calls fuses in one pass.
func rewriteWithLaws(md ModuleData, rep *MidendReport) ModuleData {
	var laws []*Decl
	for i := range md.Decls {
		if d := &md.Decls[i]; d.LawLHS != nil && isLaw(d) {
			laws = append(laws, d)
		}
	}
	if len(laws) == 0 {
		return md
	}
	params := make([]map[string]bool, len(laws))
	for i, l := range laws {
		params[i] = map[string]bool{}
		for _, b := range l.Params {
			params[i][b.Name] = true
		}
	}
	out := md
	copied := false
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "fn" || d.Body == nil {
			continue
		}
		n := 0
		body := applyLaws(d.Body, laws, params, &n)
		if n == 0 {
			continue
		}
		if !copied {
			out.Decls = slices.Clone(md.Decls)
			copied = true
		}
		out.Decls[i].Body = body
		rep.LawsApplied += n
	}
	return out
}

func applyLaws(t *Term, laws []*Decl, params []map[string]bool, n *int) *Term {
	if t == nil {
		return nil
	}
	var args []*Term
	for i, a := range t.Args {
		if na := applyLaws(a, laws, params, n); na != a {
			if args == nil {
				args = slices.Clone(t.Args)
			}
			args[i] = na
		}
	}
	var cases []*Case
	for i, cs := range t.Cases {
		if nb := applyLaws(cs.Body, laws, params, n); nb != cs.Body {
			if cases == nil {
				cases = slices.Clone(t.Cases)
			}
			nc := *cs
			nc.Body = nb
			cases[i] = &nc
		}
	}
	if args != nil || cases != nil {
		c := *t
		if args != nil {
			c.Args = args
		}
		if cases != nil {
			c.Cases = cases
		}
		t = &c
	}
	seen := map[string]bool{t.String(): true}
	for range maxLawRewrites {
		applied := false
		for i, l := range laws {
			sub := map[string]*Term{}
			if matchLaw(l.LawLHS, t, params[i], sub) {
				next := instantiateLaw(l.LawRHS, sub, t.Span)
				key := next.String()
				if seen[key] {
					continue
				}
				seen[key] = true
				t = next
				*n++
				applied = true
				break
			}
		}
		if !applied {
			break
		}
	}
	return t
}

// matchLaw matches a law side against a term: a parameter matches any
// term (the same one at each occurrence), a call matches a call of the
// same function with matching arguments, and anything else (a type
// argument, a literal) matches an equal term.
func matchLaw(p, t *Term, params map[string]bool, sub map[string]*Term) bool {
	if p.Kind == KVar && params[p.Name] {
		if b, ok := sub[p.Name]; ok {
			return alphaEqual(b, t)
		}
		sub[p.Name] = t
		return true
	}
	if p.Kind != KApp {
		return alphaEqual(p, t)
	}
	if t.Kind != KApp || len(p.Args) != len(t.Args) {
		return false
	}
	for i := range p.Args {
		if !matchLaw(p.Args[i], t.Args[i], params, sub) {
			return false
		}
	}
	return true
}

// instantiateLaw is a law side with its parameters replaced, all at once,
// by the matched terms, in the terms and in their types (a polymorphic
// law's type parameters by the types matched); the new nodes take the
// rewritten call's span.
func instantiateLaw(t *Term, sub map[string]*Term, span ir.Span) *Term {
	if t.Kind == KVar {
		if b, ok := sub[t.Name]; ok {
			return b
		}
	}
	ty := substAtOnce(t.Type, sub)
	if t.Kind != KApp {
		if ty == t.Type {
			return t
		}
		c := *t
		c.Type = ty
		return &c
	}
	c := *t
	c.Span, c.Type = span, ty
	c.Args = make([]*Term, len(t.Args))
	for i, a := range t.Args {
		c.Args[i] = instantiateLaw(a, sub, span)
	}
	return &c
}

// substAtOnce replaces the free names of t that sub maps simultaneously
// (each first by a name no term spells, so a replacement mentioning
// another mapped name is left alone); t itself when it mentions none.
func substAtOnce(t *Term, sub map[string]*Term) *Term {
	if t == nil || len(sub) == 0 {
		return t
	}
	free := map[string]bool{}
	freeNames(t, free)
	var names []string
	for n := range sub {
		if free[n] {
			names = append(names, n)
		}
	}
	if len(names) == 0 {
		return t
	}
	slices.Sort(names)
	fresh, back := make(map[string]*Term, len(names)), make(map[string]*Term, len(names))
	for i, n := range names {
		f := "\x00law" + strconv.Itoa(i)
		fresh[n] = &Term{Kind: KVar, Name: f}
		back[f] = sub[n]
	}
	return subst(subst(t, fresh), back)
}
