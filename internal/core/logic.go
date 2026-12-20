package core

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// The refinement logic is integer arithmetic over atoms, closed under the
// connectives and bounded or unbounded quantifiers over the integers
// (quantifier.go). An atom is a variable (`x`), an uninterpreted
// application (`f(1 + x,y)`, whose arguments are canonical polynomials) or
// a monomial: a product of two or more variables or applications joined by
// `*` in sorted order (`n*x`, `fact(-1 + n)*n`). A LinExpr maps atoms to
// integer coefficients, so it is a polynomial whose nonlinear monomials the
// linear decision procedures treat as opaque variables — a relaxation, so a
// refutation of the relaxation refutes the original. Every operation on
// coefficients is checked: an int64 overflow is an error, never a wrapped
// value.

var errOverflow = errors.New("core: integer overflow in a refinement formula")

func addInt(a, b int64) (int64, bool) {
	r := a + b
	return r, (a^r)&(b^r) >= 0
}

func mulInt(a, b int64) (int64, bool) {
	if mulOverflows(a, b) {
		return 0, false
	}
	return a * b, true
}

// formatInt renders n so that the formula parser reads it back: the
// literal 9223372036854775808 does not fit in an int64.
func formatInt(n int64) string {
	if n == math.MinInt64 {
		return "-9223372036854775807 - 1"
	}
	return strconv.FormatInt(n, 10)
}

// addLinChecked adds scale·src to dst, dropping cancelled atoms.
func addLinChecked(dst, src *LinExpr, scale int64) error {
	if src == nil {
		return nil
	}
	k, ok := mulInt(src.Const, scale)
	if !ok {
		return errOverflow
	}
	if dst.Const, ok = addInt(dst.Const, k); !ok {
		return errOverflow
	}
	if len(src.Coeff) != 0 && dst.Coeff == nil {
		dst.Coeff = make(map[string]int64, len(src.Coeff))
	}
	for name, c := range src.Coeff {
		v, ok := mulInt(c, scale)
		if !ok {
			return errOverflow
		}
		if v, ok = addInt(dst.Coeff[name], v); !ok {
			return errOverflow
		}
		if v == 0 {
			delete(dst.Coeff, name)
		} else {
			dst.Coeff[name] = v
		}
	}
	return nil
}

// linSub returns a − b.
func linSub(a, b *LinExpr) (*LinExpr, error) {
	out := cloneLin(a)
	if out == nil {
		out = &LinExpr{}
	}
	return out, addLinChecked(out, b, -1)
}

func linConstant(n int64) *LinExpr { return &LinExpr{Const: n} }

func linAtom(name string) *LinExpr {
	return &LinExpr{Coeff: map[string]int64{name: 1}}
}

// isConstLin reports whether l has no atom with a nonzero coefficient.
func isConstLin(l *LinExpr) bool {
	for _, c := range l.Coeff {
		if c != 0 {
			return false
		}
	}
	return true
}

// singleAtom returns the atom of l when l is exactly 1·atom.
func singleAtom(l *LinExpr) (string, bool) {
	if l == nil || l.Const != 0 {
		return "", false
	}
	name, found := "", false
	for k, c := range l.Coeff {
		if c == 0 {
			continue
		}
		if found || c != 1 {
			return "", false
		}
		name, found = k, true
	}
	return name, found
}

// monomialFactors splits a monomial key at its top-level `*`.
func monomialFactors(key string) []string {
	var out []string
	depth, start := 0, 0
	for i := range len(key) {
		switch key[i] {
		case '(':
			depth++
		case ')':
			depth--
		case '*':
			if depth == 0 {
				out = append(out, key[start:i])
				start = i + 1
			}
		}
	}
	return append(out, key[start:])
}

func mulKey(a, b string) string {
	f := append(monomialFactors(a), monomialFactors(b)...)
	sort.Strings(f)
	return strings.Join(f, "*")
}

// mulLin multiplies two polynomials.
func mulLin(a, b *LinExpr) (*LinExpr, error) {
	out := &LinExpr{Coeff: map[string]int64{}}
	var ok bool
	if out.Const, ok = mulInt(a.Const, b.Const); !ok {
		return nil, errOverflow
	}
	add := func(key string, x, y int64) error {
		v, ok := mulInt(x, y)
		if !ok {
			return errOverflow
		}
		if v, ok = addInt(out.Coeff[key], v); !ok {
			return errOverflow
		}
		if v == 0 {
			delete(out.Coeff, key)
		} else {
			out.Coeff[key] = v
		}
		return nil
	}
	for k, c := range a.Coeff {
		if err := add(k, c, b.Const); err != nil {
			return nil, err
		}
	}
	for k, c := range b.Coeff {
		if err := add(k, c, a.Const); err != nil {
			return nil, err
		}
	}
	for ka, ca := range a.Coeff {
		for kb, cb := range b.Coeff {
			if err := add(mulKey(ka, kb), ca, cb); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// splitApp splits an application atom `f(a,b)` into its head and argument
// texts; ok is false for variables and monomials.
func splitApp(key string) (head string, args []string, ok bool) {
	open := strings.IndexByte(key, '(')
	if open <= 0 || !strings.HasSuffix(key, ")") || len(monomialFactors(key)) != 1 {
		return "", nil, false
	}
	head, inner := key[:open], key[open+1:len(key)-1]
	if inner == "" {
		return head, nil, true
	}
	depth, start := 0, 0
	for i := range len(inner) {
		switch inner[i] {
		case '(':
			depth++
		case ')':
			depth--
		case ',':
			if depth == 0 {
				args = append(args, inner[start:i])
				start = i + 1
			}
		}
	}
	return head, append(args, inner[start:]), true
}

// linArgs parses an application's argument texts (splitApp).
func linArgs(texts []string) ([]*LinExpr, error) {
	args := make([]*LinExpr, len(texts))
	for i, t := range texts {
		l, err := parseLinText(t)
		if err != nil {
			return nil, err
		}
		args[i] = l
	}
	return args, nil
}

func appKey(head string, args []*LinExpr) string {
	parts := make([]string, len(args))
	for i, a := range args {
		parts[i] = a.String()
	}
	return head + "(" + strings.Join(parts, ",") + ")"
}

// atomVars adds the variables an atom is built from (not application
// heads) to out.
func atomVars(key string, out map[string]bool) {
	if f := monomialFactors(key); len(f) > 1 {
		for _, x := range f {
			atomVars(x, out)
		}
		return
	}
	if _, args, ok := splitApp(key); ok {
		for _, a := range args {
			l, err := parseLinText(a)
			if err != nil {
				continue
			}
			for k := range l.Coeff {
				atomVars(k, out)
			}
		}
		return
	}
	if !isBoundName(key) && !isStringAtom(key) {
		out[key] = true
	}
}

// formulaVars collects the variables of a formula.
func formulaVars(f *Formula, out map[string]bool) {
	if f == nil {
		return
	}
	for _, l := range []*LinExpr{f.Left, f.Right} {
		if l == nil {
			continue
		}
		for k, c := range l.Coeff {
			if c != 0 {
				atomVars(k, out)
			}
		}
	}
	for _, a := range f.Args {
		formulaVars(a, out)
	}
}

// formulaAtoms collects every ground atom key of a formula, including the
// atoms nested in application arguments and monomial factors; an atom that
// mentions a quantified variable is not ground, but its ground parts are.
func formulaAtoms(f *Formula, out map[string]bool) {
	if f == nil {
		return
	}
	var visit func(key string)
	visit = func(key string) {
		if out[key] {
			return
		}
		if !mentionsBound(key) {
			out[key] = true
		}
		if fs := monomialFactors(key); len(fs) > 1 {
			for _, x := range fs {
				visit(x)
			}
			return
		}
		if _, args, ok := splitApp(key); ok {
			for _, a := range args {
				if l, err := parseLinText(a); err == nil {
					for k := range l.Coeff {
						visit(k)
					}
				}
			}
		}
	}
	for _, l := range []*LinExpr{f.Left, f.Right} {
		if l != nil {
			for k, c := range l.Coeff {
				if c != 0 {
					visit(k)
				}
			}
		}
	}
	for _, a := range f.Args {
		formulaAtoms(a, out)
	}
}

// substKey replaces the atoms of key that sub maps, descending into
// monomial factors and application arguments.
func substKey(key string, sub map[string]*LinExpr) (*LinExpr, error) {
	if r, ok := sub[key]; ok {
		return cloneLin(r), nil
	}
	if fs := monomialFactors(key); len(fs) > 1 {
		out := linConstant(1)
		for _, x := range fs {
			r, err := substKey(x, sub)
			if err != nil {
				return nil, err
			}
			if out, err = mulLin(out, r); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	if head, args, ok := splitApp(key); ok {
		changed := false
		ls := make([]*LinExpr, len(args))
		for i, a := range args {
			l, err := parseLinText(a)
			if err != nil {
				return nil, err
			}
			r, err := substLin(l, sub)
			if err != nil {
				return nil, err
			}
			ls[i] = r
			changed = changed || r.String() != a
		}
		if !changed {
			return linAtom(key), nil
		}
		nk := appKey(head, ls)
		if r, ok := sub[nk]; ok {
			return cloneLin(r), nil
		}
		if isFloatHead(head) {
			return floatApp(head, ls...), nil
		}
		return linAtom(nk), nil
	}
	return linAtom(key), nil
}

// substLin substitutes atoms of a polynomial.
func substLin(l *LinExpr, sub map[string]*LinExpr) (*LinExpr, error) {
	out := &LinExpr{Const: l.Const}
	for k, c := range l.Coeff {
		if c == 0 {
			continue
		}
		r, err := substKey(k, sub)
		if err != nil {
			return nil, err
		}
		if err := addLinChecked(out, r, c); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// substFormula substitutes atoms throughout a formula. The result carries
// no source text, so it renders canonically. Inside a quantifier the
// substitution leaves its variable alone: an entry whose atom or value
// mentions the variable is not applied there.
func substFormula(f *Formula, sub map[string]*LinExpr) (*Formula, error) {
	if f == nil {
		return nil, nil
	}
	c := &Formula{Kind: f.Kind, Comp: f.Comp, Span: f.Span}
	switch f.Kind {
	case FormAtom:
		if f.Left == nil || f.Right == nil {
			return nil, errors.New("core: malformed atom")
		}
		var err error
		if c.Left, err = substLin(f.Left, sub); err != nil {
			return nil, err
		}
		if c.Right, err = substLin(f.Right, sub); err != nil {
			return nil, err
		}
	case FormAnd, FormOr, FormNot:
		c.Args = make([]*Formula, len(f.Args))
		for i, a := range f.Args {
			g, err := substFormula(a, sub)
			if err != nil {
				return nil, err
			}
			c.Args[i] = g
		}
	case FormForall, FormExists:
		if len(f.Args) != 1 {
			return nil, errors.New("core: malformed quantifier")
		}
		c.Var = f.Var
		var err error
		if f.Left != nil {
			if c.Left, err = substLin(f.Left, sub); err != nil {
				return nil, err
			}
		}
		if f.Right != nil {
			if c.Right, err = substLin(f.Right, sub); err != nil {
				return nil, err
			}
		}
		body, err := substFormula(f.Args[0], shadow(sub, f.Var))
		if err != nil {
			return nil, err
		}
		c.Args = []*Formula{body}
	}
	return c, nil
}

// canonFormula drops source spellings and names each quantified variable
// by its depth, so a formula renders the same way wherever it is derived.
func canonFormula(f *Formula) (*Formula, error) { return canonAt(f, 0, nil) }

// canonText renders a formula canonically.
func canonText(f *Formula) (string, error) {
	c, err := canonFormula(f)
	if err != nil {
		return "", err
	}
	return c.String(), nil
}

// atomDiff normalizes an atom to d ⋈ 0 with ⋈ ∈ {≤, =, ≠}: strict
// comparisons are tightened over ℤ and ≥ is flipped.
func atomDiff(f *Formula) (*LinExpr, CompOp, error) {
	switch f.Comp {
	case CompLe, CompLt, CompEq, CompNe:
		d, err := linSub(f.Left, f.Right)
		if err != nil {
			return nil, 0, err
		}
		if f.Comp == CompLt {
			if d.Const, err = incConst(d.Const); err != nil {
				return nil, 0, err
			}
			return d, CompLe, nil
		}
		return d, f.Comp, nil
	case CompGe, CompGt:
		d, err := linSub(f.Right, f.Left)
		if err != nil {
			return nil, 0, err
		}
		if f.Comp == CompGt {
			if d.Const, err = incConst(d.Const); err != nil {
				return nil, 0, err
			}
		}
		return d, CompLe, nil
	}
	return nil, 0, fmt.Errorf("core: unknown comparison %d", f.Comp)
}

func incConst(c int64) (int64, error) {
	r, ok := addInt(c, 1)
	if !ok {
		return 0, errOverflow
	}
	return r, nil
}

// formulaKey is a canonical key: formulas with equal keys are the same
// proposition up to arithmetic normalization of their atoms and the names
// of their quantified variables.
func formulaKey(f *Formula) string {
	if hasQuantifier(f) {
		c, err := canonFormula(f)
		if err != nil {
			return "!" + f.String()
		}
		f = c
	}
	return keyOf(f)
}

func keyOf(f *Formula) string {
	if f == nil {
		return "⊤"
	}
	switch f.Kind {
	case FormTrue:
		return "⊤"
	case FormFalse:
		return "⊥"
	case FormNot:
		if len(f.Args) == 1 {
			return "¬(" + keyOf(f.Args[0]) + ")"
		}
	case FormAnd, FormOr:
		op := "∧("
		if f.Kind == FormOr {
			op = "∨("
		}
		parts := make([]string, len(f.Args))
		for i, a := range f.Args {
			parts[i] = keyOf(a)
		}
		return op + strings.Join(parts, ";") + ")"
	case FormForall, FormExists:
		if len(f.Args) == 1 {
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
			return q + f.Var + "[" + lo + "," + hi + "](" + keyOf(f.Args[0]) + ")"
		}
	case FormAtom:
		d, comp, err := atomDiff(f)
		if err != nil {
			return "!" + f.String()
		}
		if comp != CompLe && leadingNegative(d) {
			if err := negateLin(d); err != nil {
				return "!" + f.String()
			}
		}
		return comp.String() + "0:" + d.String()
	}
	return "!" + f.String()
}

// leadingNegative reports whether the first atom (in key order) has a
// negative coefficient, or the constant is negative when there is none.
func leadingNegative(d *LinExpr) bool {
	keys := sortedKeys(d.Coeff)
	if len(keys) == 0 {
		return d.Const < 0
	}
	return d.Coeff[keys[0]] < 0
}

func sortedKeys(m map[string]int64) []string {
	keys := make([]string, 0, len(m))
	for k, c := range m {
		if c != 0 {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	return keys
}

func negateLin(l *LinExpr) error {
	var ok bool
	if l.Const, ok = mulInt(l.Const, -1); !ok {
		return errOverflow
	}
	for k, c := range l.Coeff {
		if l.Coeff[k], ok = mulInt(c, -1); !ok {
			return errOverflow
		}
	}
	return nil
}

// formulaValue evaluates a formula whose atoms normalize to constants;
// known is false when some atom still depends on an atom.
func formulaValue(f *Formula) (value, known bool) {
	if f == nil {
		return true, true
	}
	switch f.Kind {
	case FormTrue:
		return true, true
	case FormFalse:
		return false, true
	case FormNot:
		if len(f.Args) != 1 {
			return false, false
		}
		v, k := formulaValue(f.Args[0])
		return !v, k
	case FormForall, FormExists:
		if len(f.Args) != 1 {
			return false, false
		}
		forall := f.Kind == FormForall
		if v, k := formulaValue(f.Args[0]); k && v == forall {
			return v, true // a body true everywhere (∀) or nowhere (∃)
		}
		if f.Left != nil && f.Right != nil && isConstLin(f.Left) && isConstLin(f.Right) && f.Left.Const > f.Right.Const {
			return forall, true // an empty range
		}
		return false, false
	case FormAnd, FormOr:
		and := f.Kind == FormAnd
		allKnown := true
		for _, a := range f.Args {
			v, k := formulaValue(a)
			if k && v != and {
				return !and, true
			}
			allKnown = allKnown && k
		}
		return and, allKnown
	case FormAtom:
		d, comp, err := atomDiff(f)
		if err != nil {
			return false, false
		}
		if !isConstLin(d) {
			// x - x is constant; any other atom difference is unknown
			// unless the relation is reflexive and d is zero.
			return false, false
		}
		switch comp {
		case CompLe:
			return d.Const <= 0, true
		case CompEq:
			return d.Const == 0, true
		case CompNe:
			return d.Const != 0, true
		}
	}
	return false, false
}

// trivial reports whether arithmetic normalization alone proves f.
func trivial(f *Formula) bool {
	v, k := formulaValue(f)
	return k && v
}

// flipFormula returns the atom with its sides exchanged (a ⋈ b ↦ b ⋈' a).
func flipComp(c CompOp) CompOp {
	switch c {
	case CompLe:
		return CompGe
	case CompLt:
		return CompGt
	case CompGe:
		return CompLe
	case CompGt:
		return CompLt
	}
	return c
}

// rangeFacts states that each named Int atom lies in [−2^63, 2^63).
func rangeFacts(names []string) []string {
	out := make([]string, 0, 2*len(names))
	for _, n := range names {
		lo := &Formula{Kind: FormAtom, Comp: CompLe,
			Left: &LinExpr{Const: math.MinInt64, Coeff: map[string]int64{n: -1}}, Right: &LinExpr{}}
		hi := &Formula{Kind: FormAtom, Comp: CompLe,
			Left: &LinExpr{Const: -math.MaxInt64, Coeff: map[string]int64{n: 1}}, Right: &LinExpr{}}
		out = append(out, lo.String(), hi.String())
	}
	return out
}

// conj builds a conjunction, flattening trivial cases.
func conj(fs ...*Formula) *Formula {
	var args []*Formula
	for _, f := range fs {
		if f == nil || f.Kind == FormTrue {
			continue
		}
		args = append(args, f)
	}
	switch len(args) {
	case 0:
		return &Formula{Kind: FormTrue}
	case 1:
		return args[0]
	}
	return &Formula{Kind: FormAnd, Args: args}
}

func disj(fs ...*Formula) *Formula {
	var args []*Formula
	for _, f := range fs {
		if f == nil || f.Kind == FormFalse {
			continue
		}
		if f.Kind == FormTrue {
			return &Formula{Kind: FormTrue}
		}
		args = append(args, f)
	}
	switch len(args) {
	case 0:
		return &Formula{Kind: FormFalse}
	case 1:
		return args[0]
	}
	return &Formula{Kind: FormOr, Args: args}
}

func atomF(l *LinExpr, c CompOp, r *LinExpr) *Formula {
	return &Formula{Kind: FormAtom, Comp: c, Left: l, Right: r}
}
