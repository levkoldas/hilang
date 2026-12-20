package core

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// Quantifiers in the refinement logic (choices.md C8). A quantifier binds
// one integer variable over a range [lo, hi] whose ends are polynomials of
// the context (either may be absent), so `∀ i < n, array_get a i ≥ 0` is
// ∀ %0 ∈ [0, -1 + n], array_get(a,%0) ≥ 0 whatever n is. The variable of a
// quantifier at nesting depth d is %d (canonFormula), so the variables
// bound along a path are distinct and substitution never captures.
//
// Decisions eliminate quantifiers before arithmetic. A proof refutes
// H ∧ ¬φ, in which every quantifier occurs positively once negation is
// pushed inward, and the certificate lists one step per quantifier the
// kernel meets, in a fixed order, which the kernel replays (ground):
//
//   - an existential is opened (step 0): its body holds at a fresh witness
//     constant %kN in its range (Skolemization; a witness name never
//     occurs in a decoded formula), or, over a literal range of at most
//     maxQuantifierInstances values, it is expanded (step 1) into the
//     disjunction of its instances;
//   - a universal is instantiated at the terms its step lists (a list of
//     polynomials): each instance says the term is outside the range or
//     the body holds at it. Instantiation at any term is sound; the prover
//     chooses the terms by E-matching (the applications in the body that
//     mention the variable, matched against the ground applications of the
//     problem), at every value of a small literal range, or by the
//     counterexample-guided loop of the cegis tactic (prover.go).
//
// The existentials outside every universal are opened first, then each
// formula's universals in order, every instance grounded in turn, so the
// witnesses of the goal exist before the universals are instantiated.

// maxQuantifierInstances bounds the values of an expanded literal range
// and the instances of one universal the prover generates.
const maxQuantifierInstances = 64

// maxGroundInstances bounds the instances one grounding creates.
const maxGroundInstances = 4096

// boundName is the variable of a quantifier at nesting depth d.
func boundName(d int) string { return "%" + strconv.Itoa(d) }

// isBoundName reports a quantified variable (%0, %1, …).
func isBoundName(s string) bool { return len(s) > 1 && s[0] == '%' && s[1] >= '0' && s[1] <= '9' }

// skolemName is the n-th witness constant of a grounding.
func skolemName(n int) string { return "%k" + strconv.Itoa(n) }

// mentionsBound reports whether an atom key mentions a quantified
// variable.
func mentionsBound(key string) bool {
	for i := range len(key) - 1 {
		if key[i] == '%' && key[i+1] >= '0' && key[i+1] <= '9' {
			return true
		}
	}
	return false
}

// identByte reports a byte that continues an identifier of the formula
// notation (multi-byte runes are letters there).
func identByte(b byte) bool {
	return b >= 0x80 || b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' || b >= '0' && b <= '9' || strings.IndexByte("_'$?!.:%", b) >= 0
}

// keyMentions reports whether atom key mentions the name x as a whole
// identifier.
func keyMentions(key, x string) bool {
	for i := 0; i < len(key); {
		j := strings.Index(key[i:], x)
		if j < 0 {
			return false
		}
		j += i
		end := j + len(x)
		if (j == 0 || !identByte(key[j-1])) && (end == len(key) || !identByte(key[end])) {
			return true
		}
		i = j + 1
	}
	return false
}

// linMentions reports whether a polynomial mentions the name x.
func linMentions(l *LinExpr, x string) bool {
	if l == nil {
		return false
	}
	for k, c := range l.Coeff {
		if c != 0 && keyMentions(k, x) {
			return true
		}
	}
	return false
}

// shadow is the substitution sub inside a quantifier binding x: an entry
// whose atom or value mentions x does not apply there.
func shadow(sub map[string]*LinExpr, x string) map[string]*LinExpr {
	var out map[string]*LinExpr
	for k, v := range sub {
		if keyMentions(k, x) || linMentions(v, x) {
			if out == nil {
				out = maps.Clone(sub)
			}
			delete(out, k)
		}
	}
	if out == nil {
		return sub
	}
	return out
}

// hasQuantifier reports whether f contains a quantifier.
func hasQuantifier(f *Formula) bool {
	if f == nil {
		return false
	}
	if f.Kind == FormForall || f.Kind == FormExists {
		return true
	}
	for _, a := range f.Args {
		if hasQuantifier(a) {
			return true
		}
	}
	return false
}

// canonAt copies f below depth quantifiers, renaming the variables of ren
// (the enclosing quantifiers' variables) and naming every quantifier's
// variable by its depth.
func canonAt(f *Formula, depth int, ren map[string]*LinExpr) (*Formula, error) {
	if f == nil {
		return nil, nil
	}
	switch f.Kind {
	case FormForall, FormExists:
		if len(f.Args) != 1 {
			return nil, errors.New("core: malformed quantifier")
		}
		c := &Formula{Kind: f.Kind, Var: boundName(depth), Span: f.Span}
		var err error
		if f.Left != nil {
			if c.Left, err = substLin(f.Left, ren); err != nil {
				return nil, err
			}
		}
		if f.Right != nil {
			if c.Right, err = substLin(f.Right, ren); err != nil {
				return nil, err
			}
		}
		inner := make(map[string]*LinExpr, len(ren)+1)
		maps.Copy(inner, ren)
		inner[f.Var] = linAtom(c.Var)
		body, err := canonAt(f.Args[0], depth+1, inner)
		if err != nil {
			return nil, err
		}
		c.Args = []*Formula{body}
		return c, nil
	case FormAnd, FormOr, FormNot:
		c := &Formula{Kind: f.Kind, Span: f.Span, Args: make([]*Formula, len(f.Args))}
		for i, a := range f.Args {
			g, err := canonAt(a, depth, ren)
			if err != nil {
				return nil, err
			}
			c.Args[i] = g
		}
		return c, nil
	}
	return substFormula(f, ren)
}

// checkScopes verifies that a decoded formula is well scoped: each
// quantifier at depth d binds %d, every quantified variable occurs under
// its quantifier, and no witness constant occurs.
func checkScopes(f *Formula, depth int) error {
	check := func(l *LinExpr) error {
		if l == nil {
			return nil
		}
		for k := range l.Coeff {
			if err := checkKeyScope(k, depth); err != nil {
				return err
			}
		}
		return nil
	}
	if err := check(f.Left); err != nil {
		return err
	}
	if err := check(f.Right); err != nil {
		return err
	}
	inner := depth
	if f.Kind == FormForall || f.Kind == FormExists {
		if f.Var != boundName(depth) {
			return fmt.Errorf("core: a quantifier at depth %d binds %s, not %s", depth, f.Var, boundName(depth))
		}
		inner++
	}
	for _, a := range f.Args {
		if err := checkScopes(a, inner); err != nil {
			return err
		}
	}
	return nil
}

func checkKeyScope(key string, depth int) error {
	for i := 0; i < len(key); i++ {
		if key[i] != '%' {
			continue
		}
		j := i + 1
		for j < len(key) && identByte(key[j]) {
			j++
		}
		name := key[i:j]
		if !isBoundName(name) {
			return fmt.Errorf("core: %s is not a name of the formula notation", name)
		}
		n, err := strconv.Atoi(name[1:])
		if err != nil || n >= depth {
			return fmt.Errorf("core: %s occurs outside its quantifier", name)
		}
		i = j - 1
	}
	return nil
}

// certTerm parses a polynomial a certificate names (an instantiation
// term, a congruence atom, a split or a lemma factor): it is ground, so
// it mentions no quantified variable.
func certTerm(text string) (*LinExpr, error) {
	l, err := parseLinText(text)
	if err != nil {
		return nil, err
	}
	for k := range l.Coeff {
		if mentionsBound(k) {
			return nil, fmt.Errorf("core: certificate term %q mentions a quantified variable", text)
		}
	}
	return l, nil
}

// --- Grounding. ---

// stepSource supplies the quantifier steps of a grounding: the kernel
// reads them from a certificate, the prover chooses and records them.
type stepSource interface {
	// exists decides whether an existential is expanded (else opened at a
	// witness).
	exists(q *Formula) (bool, error)
	// forall gives the instantiation terms of a universal.
	forall(q *Formula) ([]*LinExpr, error)
}

type grounder struct {
	src       stepSource
	witnesses int
	instances int
}

// ground eliminates the quantifiers of fs: the existentials outside every
// universal first, then each formula's universals in order.
func (g *grounder) ground(fs []*Formula) ([]*Formula, error) {
	out := make([]*Formula, len(fs))
	for i, f := range fs {
		o, err := g.outer(f)
		if err != nil {
			return nil, err
		}
		out[i] = o
	}
	for i, f := range out {
		o, err := g.full(f)
		if err != nil {
			return nil, err
		}
		out[i] = o
	}
	return out, nil
}

// outer opens the existentials of f outside every universal.
func (g *grounder) outer(f *Formula) (*Formula, error) {
	switch f.Kind {
	case FormAnd, FormOr:
		return g.mapArgs(f, g.outer)
	case FormExists:
		o, err := g.open(f)
		if err != nil {
			return nil, err
		}
		return g.outer(o)
	}
	return f, nil
}

// full eliminates every quantifier of f.
func (g *grounder) full(f *Formula) (*Formula, error) {
	switch f.Kind {
	case FormAnd, FormOr:
		return g.mapArgs(f, g.full)
	case FormExists:
		o, err := g.open(f)
		if err != nil {
			return nil, err
		}
		return g.full(o)
	case FormForall:
		ts, err := g.src.forall(f)
		if err != nil {
			return nil, err
		}
		if g.instances += len(ts); g.instances > maxGroundInstances {
			return nil, errors.New("core: too many quantifier instances")
		}
		parts := make([]*Formula, 0, len(ts))
		for _, t := range ts {
			inst, err := instance(f, t)
			if err != nil {
				return nil, err
			}
			if inst, err = g.full(inst); err != nil {
				return nil, err
			}
			parts = append(parts, inst)
		}
		return conj(parts...), nil
	case FormNot:
		return nil, errors.New("core: negation in a refuted formula")
	}
	return f, nil
}

func (g *grounder) mapArgs(f *Formula, fn func(*Formula) (*Formula, error)) (*Formula, error) {
	var args []*Formula
	for i, a := range f.Args {
		b, err := fn(a)
		if err != nil {
			return nil, err
		}
		if b != a && args == nil {
			args = slices.Clone(f.Args)
		}
		if args != nil {
			args[i] = b
		}
	}
	if args == nil {
		return f, nil
	}
	return &Formula{Kind: f.Kind, Args: args}, nil
}

// open eliminates an existential: the disjunction of its instances over a
// literal range, or its body at a fresh witness in its range.
func (g *grounder) open(q *Formula) (*Formula, error) {
	expand, err := g.src.exists(q)
	if err != nil {
		return nil, err
	}
	if expand {
		lo, hi, ok := literalRange(q)
		if !ok {
			return nil, errors.New("core: only an existential over a literal range of at most 64 values expands")
		}
		if g.instances += int(hi - lo + 1); g.instances > maxGroundInstances {
			return nil, errors.New("core: too many quantifier instances")
		}
		parts := make([]*Formula, 0, hi-lo+1)
		for v := lo; v <= hi; v++ {
			b, err := substFormula(q.Args[0], map[string]*LinExpr{q.Var: linConstant(v)})
			if err != nil {
				return nil, err
			}
			parts = append(parts, b)
		}
		return disj(parts...), nil
	}
	w := linAtom(skolemName(g.witnesses))
	g.witnesses++
	body, err := substFormula(q.Args[0], map[string]*LinExpr{q.Var: w})
	if err != nil {
		return nil, err
	}
	return conj(append(rangeAtoms(q, w), body)...), nil
}

// literalRange is the range of a quantifier whose ends are literals, with
// at most maxQuantifierInstances values.
func literalRange(q *Formula) (lo, hi int64, ok bool) {
	if q.Left == nil || q.Right == nil || !isConstLin(q.Left) || !isConstLin(q.Right) {
		return 0, 0, false
	}
	lo, hi = q.Left.Const, q.Right.Const
	if hi < lo {
		return lo, lo - 1, true
	}
	if n, ok := addInt(hi, -lo); !ok || n >= maxQuantifierInstances {
		return 0, 0, false
	}
	return lo, hi, true
}

// rangeAtoms states that t lies in q's range.
func rangeAtoms(q *Formula, t *LinExpr) []*Formula {
	var out []*Formula
	if q.Left != nil {
		out = append(out, atomF(cloneLin(q.Left), CompLe, cloneLin(t)))
	}
	if q.Right != nil {
		out = append(out, atomF(cloneLin(t), CompLe, cloneLin(q.Right)))
	}
	return out
}

// instance is the instance of universal q at t: t outside the range, or
// the body at t. Range conditions that normalize to constants are decided.
func instance(q *Formula, t *LinExpr) (*Formula, error) {
	body, err := substFormula(q.Args[0], map[string]*LinExpr{q.Var: t})
	if err != nil {
		return nil, err
	}
	parts := []*Formula{}
	for _, r := range rangeAtoms(q, t) {
		if v, known := formulaValue(r); known {
			if !v {
				return &Formula{Kind: FormTrue}, nil
			}
			continue
		}
		parts = append(parts, negateFormula(r))
	}
	return disj(append(parts, body)...), nil
}

// certSteps reads the quantifier steps of a certificate.
type certSteps struct {
	steps []any
	next  int
}

func (s *certSteps) take() (any, error) {
	if s.next >= len(s.steps) {
		return nil, errors.New("core: certificate has too few quantifier steps")
	}
	s.next++
	return s.steps[s.next-1], nil
}

func (s *certSteps) exists(*Formula) (bool, error) {
	v, err := s.take()
	if err != nil {
		return false, err
	}
	switch v {
	case uint64(0):
		return false, nil
	case uint64(1):
		return true, nil
	}
	return false, errors.New("core: an existential step is 0 (witness) or 1 (expansion)")
}

func (s *certSteps) forall(*Formula) ([]*LinExpr, error) {
	v, err := s.take()
	if err != nil {
		return nil, err
	}
	texts, err := textList(v)
	if err != nil {
		return nil, errors.New("core: a universal step lists its instantiation terms")
	}
	out := make([]*LinExpr, len(texts))
	for i, t := range texts {
		if out[i], err = certTerm(t); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// congruence is the instance of functional consistency for two
// applications of the same function: some argument differs, or the values
// are equal.
func congruence(aText, bText string) (*Formula, error) {
	atom := func(text string) (string, string, []string, error) {
		l, err := certTerm(text)
		if err != nil {
			return "", "", nil, err
		}
		k, ok := singleAtom(l)
		if !ok {
			return "", "", nil, fmt.Errorf("core: congruence names %q, which is not an application", text)
		}
		head, args, ok := splitApp(k)
		if !ok {
			return "", "", nil, fmt.Errorf("core: congruence names %q, which is not an application", text)
		}
		return k, head, args, nil
	}
	a, ha, as, err := atom(aText)
	if err != nil {
		return nil, err
	}
	b, hb, bs, err := atom(bText)
	if err != nil {
		return nil, err
	}
	if ha != hb || len(as) != len(bs) || a == b {
		return nil, fmt.Errorf("core: congruence needs two applications of one function, not %s and %s", a, b)
	}
	parts := make([]*Formula, 0, len(as)+1)
	for i := range as {
		if as[i] == bs[i] {
			continue
		}
		x, err := parseLinText(as[i])
		if err != nil {
			return nil, err
		}
		y, err := parseLinText(bs[i])
		if err != nil {
			return nil, err
		}
		parts = append(parts, atomF(x, CompNe, y))
	}
	return disj(append(parts, atomF(linAtom(a), CompEq, linAtom(b)))...), nil
}

// --- Choosing instances (proof search). ---

// groundApps lists the ground applications of fs, sorted.
func groundApps(fs []*Formula) []string {
	atoms := map[string]bool{}
	for _, f := range fs {
		formulaAtoms(f, atoms)
	}
	out := make([]string, 0, len(atoms))
	for k := range atoms {
		if _, _, ok := splitApp(k); ok {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// appArgs parses the arguments of application atoms, memoized.
type appArgs map[string][]*LinExpr

func (m appArgs) of(key string) (string, []*LinExpr, bool) {
	head, texts, ok := splitApp(key)
	if !ok {
		return "", nil, false
	}
	if args, ok := m[key]; ok {
		return head, args, args != nil
	}
	args := make([]*LinExpr, len(texts))
	for i, t := range texts {
		l, err := parseLinText(t)
		if err != nil {
			m[key] = nil
			return "", nil, false
		}
		args[i] = l
	}
	m[key] = args
	return head, args, true
}

// triggerTerms matches the applications of q's body that mention its
// variable against the ground applications pool: a match solves an
// argument a·x + r (a = ±1) against the ground argument g at x = a·(g − r),
// and every argument that mentions x must give the same term while the
// ground ones must be equal.
func triggerTerms(q *Formula, pool []string, parsed appArgs) []*LinExpr {
	keys := map[string]bool{}
	var walk func(f *Formula)
	walk = func(f *Formula) {
		for _, l := range []*LinExpr{f.Left, f.Right} {
			if l != nil {
				for k := range l.Coeff {
					collectApps(k, keys)
				}
			}
		}
		for _, a := range f.Args {
			walk(a)
		}
	}
	walk(q.Args[0])
	patterns := make([]string, 0, len(keys))
	for k := range keys {
		if keyMentions(k, q.Var) {
			patterns = append(patterns, k)
		}
	}
	sort.Strings(patterns)
	seen := map[string]bool{}
	var out []*LinExpr
	for _, p := range patterns {
		ph, pargs, ok := parsed.of(p)
		if !ok {
			continue
		}
		for _, g := range pool {
			gh, gargs, ok := parsed.of(g)
			if !ok || gh != ph || len(gargs) != len(pargs) {
				continue
			}
			t, ok := matchArgs(pargs, gargs, q.Var)
			if !ok {
				continue
			}
			if s := t.String(); !seen[s] {
				seen[s] = true
				out = append(out, t)
				if len(out) >= maxQuantifierInstances {
					return out
				}
			}
		}
	}
	return out
}

// collectApps adds the application atoms of key, nested ones included.
func collectApps(key string, out map[string]bool) {
	if fs := monomialFactors(key); len(fs) > 1 {
		for _, x := range fs {
			collectApps(x, out)
		}
		return
	}
	_, args, ok := splitApp(key)
	if !ok {
		return
	}
	out[key] = true
	for _, a := range args {
		if l, err := parseLinText(a); err == nil {
			for k := range l.Coeff {
				collectApps(k, out)
			}
		}
	}
}

func matchArgs(pargs, gargs []*LinExpr, x string) (*LinExpr, bool) {
	var t *LinExpr
	for i, p := range pargs {
		g := gargs[i]
		a := p.Coeff[x]
		if a == 0 {
			if linMentionsBound(p) {
				continue // another quantifier's variable: any value
			}
			if p.String() != g.String() {
				return nil, false
			}
			continue
		}
		if a != 1 && a != -1 {
			return nil, false
		}
		r := cloneLin(p)
		delete(r.Coeff, x)
		if linMentionsBound(r) {
			return nil, false
		}
		v, err := linSub(g, r)
		if err != nil {
			return nil, false
		}
		if a == -1 && negateLin(v) != nil {
			return nil, false
		}
		if t != nil && t.String() != v.String() {
			return nil, false
		}
		t = v
	}
	return t, t != nil
}

func linMentionsBound(l *LinExpr) bool {
	for k, c := range l.Coeff {
		if c != 0 && mentionsBound(k) {
			return true
		}
	}
	return false
}
