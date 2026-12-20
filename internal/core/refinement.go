package core

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// The kernel stores propositions — obligation goals and hypotheses,
// certificate environments, the claims of proof terms — in their canonical
// rendering (Formula.String of a canonFormula, choices.md C7), which is
// what certificates are bound to. decodeFormula is the inverse of that
// rendering: it accepts exactly the canonical notation (∧ ∨ ¬, the
// comparisons ≤ < = ≠ ≥ >, + - * over integer literals and atoms, and
// quantifiers (∀ %d ∈ [lo, hi], φ) with -∞ or ∞ for an absent end) and is
// never given source text; source formulas reach the kernel as syntax
// trees (formula.go). A decoded formula is well scoped (checkScopes), and
// its Float operations on literals are evaluated (floats.go floatApp).
func decodeFormula(text string) (*Formula, error) {
	p := &formulaParser{src: text}
	p.next()
	f, err := p.or()
	if err != nil {
		return nil, err
	}
	if p.tok.kind != tokEOF {
		return nil, fmt.Errorf("core: trailing formula input %q", p.tok.text)
	}
	if err := checkScopes(f, 0); err != nil {
		return nil, err
	}
	return f, nil
}

type tokenKind uint8

const (
	tokEOF tokenKind = iota
	tokIdent
	tokNum
	tokOp
	tokLParen
	tokRParen
)

type formulaToken struct {
	kind tokenKind
	text string
}

type formulaParser struct {
	src string
	pos int
	tok formulaToken
}

var formulaOps = []string{"∨", "∧", "¬", "≤", "≥", "≠", "<", ">", "=", "+", "-", "*", ","}

func (p *formulaParser) next() {
	for p.pos < len(p.src) {
		r, size := utf8.DecodeRuneInString(p.src[p.pos:])
		if unicode.IsSpace(r) {
			p.pos += size
			continue
		}
		break
	}
	if p.pos >= len(p.src) {
		p.tok = formulaToken{kind: tokEOF}
		return
	}
	r, size := utf8.DecodeRuneInString(p.src[p.pos:])
	switch {
	case r == '(':
		p.pos++
		p.tok = formulaToken{kind: tokLParen, text: "("}
	case r == ')':
		p.pos++
		p.tok = formulaToken{kind: tokRParen, text: ")"}
	case unicode.IsDigit(r):
		start := p.pos
		for p.pos < len(p.src) {
			r, n := utf8.DecodeRuneInString(p.src[p.pos:])
			if !unicode.IsDigit(r) && r != 'x' && r != 'b' && !(r >= 'a' && r <= 'f') {
				break
			}
			p.pos += n
		}
		p.tok = formulaToken{kind: tokNum, text: p.src[start:p.pos]}
	case unicode.IsLetter(r) || r == '_' || r == '$' || r == '%':
		start := p.pos
		p.pos += size // the start, which a quantified variable's % does not continue
		for p.pos < len(p.src) {
			r, n := utf8.DecodeRuneInString(p.src[p.pos:])
			if unicode.IsLetter(r) || unicode.IsDigit(r) || strings.ContainsRune("_'$?!.:", r) {
				p.pos += n
				continue
			}
			break
		}
		p.tok = formulaToken{kind: tokIdent, text: p.src[start:p.pos]}
	default:
		for _, op := range formulaOps {
			if strings.HasPrefix(p.src[p.pos:], op) {
				p.pos += len(op)
				p.tok = formulaToken{kind: tokOp, text: op}
				return
			}
		}
		p.pos += size
		p.tok = formulaToken{kind: tokOp, text: string(r)}
	}
}

func (p *formulaParser) eat(text string) bool {
	if p.tok.text == text {
		p.next()
		return true
	}
	return false
}

// or parses a disjunction; a chain a ∨ b ∨ c is one disjunction of its
// operands, as Formula.String renders one (a nested one is parenthesized).
func (p *formulaParser) or() (*Formula, error) {
	left, err := p.and()
	if err != nil {
		return nil, err
	}
	if !(p.tok.kind == tokOp && p.tok.text == "∨") {
		return left, nil
	}
	f := &Formula{Kind: FormOr, Args: []*Formula{left}}
	for p.tok.kind == tokOp && p.tok.text == "∨" {
		p.next()
		right, err := p.and()
		if err != nil {
			return nil, err
		}
		f.Args = append(f.Args, right)
	}
	return f, nil
}

// and parses a conjunction, a chain as one conjunction like or.
func (p *formulaParser) and() (*Formula, error) {
	left, err := p.unary()
	if err != nil {
		return nil, err
	}
	if !(p.tok.kind == tokOp && p.tok.text == "∧") {
		return left, nil
	}
	f := &Formula{Kind: FormAnd, Args: []*Formula{left}}
	for p.tok.kind == tokOp && p.tok.text == "∧" {
		p.next()
		right, err := p.unary()
		if err != nil {
			return nil, err
		}
		f.Args = append(f.Args, right)
	}
	return f, nil
}

func (p *formulaParser) unary() (*Formula, error) {
	if p.tok.kind == tokOp && p.tok.text == "¬" {
		p.next()
		f, err := p.unary()
		if err != nil {
			return nil, err
		}
		return negateFormula(f), nil
	}
	if p.tok.kind == tokLParen {
		// "(" opens either a formula group or a parenthesized arithmetic
		// term (`(x + y) - y = x`); try the group and fall back to an atom
		// when it does not parse or arithmetic/comparison follows it.
		pos, tok := p.pos, p.tok
		p.next()
		f, err := p.or()
		if err == nil && p.eat(")") && !(p.tok.kind == tokOp && isArithOrComparison(p.tok.text)) {
			return f, nil
		}
		p.pos, p.tok = pos, tok
		return p.atom()
	}
	if p.tok.kind == tokOp && (p.tok.text == "∀" || p.tok.text == "∃") {
		return p.quantifier()
	}
	if p.tok.kind == tokIdent {
		switch p.tok.text {
		case "true":
			p.next()
			return &Formula{Kind: FormTrue}, nil
		case "false":
			p.next()
			return &Formula{Kind: FormFalse}, nil
		}
	}
	return p.atom()
}

// quantifier parses `∀ x ∈ [lo, hi], φ` (∃ alike), with -∞ or ∞ for an
// absent end; the body extends as far as possible.
func (p *formulaParser) quantifier() (*Formula, error) {
	q := &Formula{Kind: FormForall}
	if p.tok.text == "∃" {
		q.Kind = FormExists
	}
	p.next()
	if p.tok.kind != tokIdent {
		return nil, fmt.Errorf("core: expected the quantified variable, found %q", p.tok.text)
	}
	q.Var = p.tok.text
	p.next()
	if !p.eat("∈") || !p.eat("[") {
		return nil, errors.New("core: a quantifier ranges over [lo, hi]")
	}
	end := func(infinite string) (*LinExpr, error) {
		if infinite == "-∞" && p.tok.text == "-" && strings.HasPrefix(strings.TrimLeft(p.src[p.pos:], " "), "∞") {
			p.next()
		}
		if p.eat("∞") {
			return nil, nil
		}
		l := &LinExpr{}
		return l, p.lin(l, 1)
	}
	var err error
	if q.Left, err = end("-∞"); err != nil {
		return nil, err
	}
	if !p.eat(",") {
		return nil, errors.New("core: a quantifier ranges over [lo, hi]")
	}
	if q.Right, err = end("∞"); err != nil {
		return nil, err
	}
	if !p.eat("]") || !p.eat(",") {
		return nil, errors.New("core: a quantifier ranges over [lo, hi]")
	}
	body, err := p.or()
	if err != nil {
		return nil, err
	}
	q.Args = []*Formula{body}
	return q, nil
}

func (p *formulaParser) atom() (*Formula, error) {
	var left, right LinExpr
	if err := p.lin(&left, 1); err != nil {
		return nil, err
	}
	if p.tok.kind != tokOp {
		return nil, fmt.Errorf("core: expected comparison, found %q", p.tok.text)
	}
	opText := p.tok.text
	comp, ok := canonicalComparison(opText)
	if !ok {
		return nil, fmt.Errorf("core: unsupported comparison %q", opText)
	}
	p.next()
	if err := p.lin(&right, 1); err != nil {
		return nil, err
	}
	// Keep the operands and the atom in one allocation, after parsing
	// succeeds: parenthesized arithmetic can speculatively try an atom.
	a := &struct {
		formula     Formula
		left, right LinExpr
	}{left: left, right: right}
	a.formula = Formula{Kind: FormAtom, Comp: comp, Left: &a.left, Right: &a.right}
	return &a.formula, nil
}

func isArithOrComparison(op string) bool {
	if _, ok := canonicalComparison(op); ok {
		return true
	}
	return op == "+" || op == "-" || op == "*"
}

// canonicalComparison maps the canonical rendering of a comparison.
func canonicalComparison(op string) (CompOp, bool) {
	for c := CompLe; c <= CompGt; c++ {
		if c.String() == op {
			return c, true
		}
	}
	return 0, false
}

// comparisonOf maps a comparison operator of the source logic (`≡` is
// equality too).
func comparisonOf(op string) (CompOp, bool) {
	if op == "≡" {
		return CompEq, true
	}
	return canonicalComparison(op)
}

// lin accumulates sign·(sum of products) into dst.
func (p *formulaParser) lin(dst *LinExpr, scale int64) error {
	if err := p.linTerm(dst, scale); err != nil {
		return err
	}
	for p.tok.kind == tokOp && (p.tok.text == "+" || p.tok.text == "-") {
		sign := scale
		if p.tok.text == "-" {
			sign = -sign
		}
		p.next()
		if err := p.linTerm(dst, sign); err != nil {
			return err
		}
	}
	return nil
}

// linTerm parses a signed product of factors. Products of atoms are
// monomials (see logic.go).
func (p *formulaParser) linTerm(dst *LinExpr, sign int64) error {
	for p.tok.kind == tokOp && p.tok.text == "-" {
		sign = -sign
		p.next()
	}
	prod, err := p.factor()
	if err != nil {
		return err
	}
	for p.tok.kind == tokOp && p.tok.text == "*" {
		p.next()
		f, err := p.factor()
		if err != nil {
			return err
		}
		if prod, err = mulLin(prod, f); err != nil {
			return err
		}
	}
	return addLinChecked(dst, prod, sign)
}

func (p *formulaParser) factor() (*LinExpr, error) {
	switch {
	case p.tok.kind == tokLParen:
		p.next()
		inner := &LinExpr{}
		if err := p.lin(inner, 1); err != nil {
			return nil, err
		}
		if !p.eat(")") {
			return nil, errors.New("core: missing closing parenthesis in arithmetic expression")
		}
		return inner, nil
	case p.tok.kind == tokNum:
		n, err := parseNum(p.tok.text)
		if err != nil {
			return nil, err
		}
		p.next()
		return linConstant(n), nil
	case p.tok.kind == tokOp && p.tok.text == "-":
		p.next()
		f, err := p.factor()
		if err != nil {
			return nil, err
		}
		return f, negateLin(f)
	}
	return p.atomTerm()
}

// atomTerm parses a variable or an application f(a, …) whose arguments
// are polynomials; the application's key renders them canonically. An
// application of a Float operation is evaluated as floatApp evaluates it.
func (p *formulaParser) atomTerm() (*LinExpr, error) {
	if p.tok.kind != tokIdent {
		return nil, fmt.Errorf("core: expected arithmetic atom, found %q", p.tok.text)
	}
	name := p.tok.text
	p.next()
	if p.tok.kind != tokLParen {
		return linAtom(name), nil
	}
	p.next()
	var args []*LinExpr
	if p.tok.kind != tokRParen {
		for {
			a := &LinExpr{}
			if err := p.lin(a, 1); err != nil {
				return nil, err
			}
			args = append(args, a)
			if p.tok.kind == tokOp && p.tok.text == "," {
				p.next()
				continue
			}
			break
		}
	}
	if !p.eat(")") {
		return nil, errors.New("core: unclosed application in formula")
	}
	if isFloatHead(name) {
		return floatApp(name, args...), nil
	}
	return linAtom(appKey(name, args)), nil
}

func parseNum(s string) (int64, error) {
	var n int64
	var err error
	switch {
	case strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "0X"):
		n, err = strconv.ParseInt(s[2:], 16, 64)
	case strings.HasPrefix(s, "0b") || strings.HasPrefix(s, "0B"):
		n, err = strconv.ParseInt(s[2:], 2, 64)
	default:
		n, err = strconv.ParseInt(s, 10, 64)
	}
	if err != nil {
		return 0, fmt.Errorf("core: integer literal %q is not a 64-bit integer", s)
	}
	return n, nil
}

func negateFormula(f *Formula) *Formula {
	if f == nil {
		return &Formula{Kind: FormTrue}
	}
	switch f.Kind {
	case FormTrue:
		return &Formula{Kind: FormFalse}
	case FormFalse:
		return &Formula{Kind: FormTrue}
	case FormNot:
		return f.Args[0]
	case FormAnd:
		args := make([]*Formula, 0, len(f.Args))
		for _, a := range f.Args {
			args = append(args, negateFormula(a))
		}
		return &Formula{Kind: FormOr, Args: args}
	case FormOr:
		args := make([]*Formula, 0, len(f.Args))
		for _, a := range f.Args {
			args = append(args, negateFormula(a))
		}
		return &Formula{Kind: FormAnd, Args: args}
	case FormForall, FormExists:
		kind := FormExists
		if f.Kind == FormExists {
			kind = FormForall
		}
		return &Formula{Kind: kind, Var: f.Var, Left: f.Left, Right: f.Right, Args: []*Formula{negateFormula(f.Args[0])}, Span: f.Span}
	default:
		var comp CompOp
		switch f.Comp {
		case CompLe:
			comp = CompGt
		case CompLt:
			comp = CompGe
		case CompEq:
			comp = CompNe
		case CompNe:
			comp = CompEq
		case CompGe:
			comp = CompLt
		case CompGt:
			comp = CompLe
		}
		out := *f
		out.Comp = comp
		out.Text = "" // the source spelling is the unnegated atom's
		return &out
	}
}

const refinementRowBudget = 4096

// atomRows turns an atom other than a disequality into rows Σ c·a + c₀ ≤ 0
// in exact arithmetic (a row's constant may lie outside int64:
// x < −9223372036854775807 is x + 2^63 ≤ 0); an equality gives two rows.
// A strict comparison is tightened over ℤ (a < b is a − b + 1 ≤ 0).
func atomRows(f *Formula) ([]*irow, error) {
	if f.Left == nil || f.Right == nil {
		return nil, errors.New("core: malformed atom")
	}
	d := bigRow(f.Left) // left − right
	sub := bigRow(f.Right)
	for k, x := range sub.coef {
		v := new(big.Int).Sub(bigCoef(d, k), x)
		if v.Sign() == 0 {
			delete(d.coef, k)
		} else {
			d.coef[k] = v
		}
	}
	d.c = new(big.Int).Sub(d.c, sub.c)
	one := big.NewInt(1)
	switch f.Comp {
	case CompLe:
		return []*irow{d}, nil
	case CompLt:
		d.c.Add(d.c, one)
		return []*irow{d}, nil
	case CompGe:
		return []*irow{negRow(d)}, nil
	case CompGt:
		r := negRow(d)
		r.c.Add(r.c, one)
		return []*irow{r}, nil
	case CompEq:
		return []*irow{d, negRow(d)}, nil
	}
	return nil, fmt.Errorf("core: unsupported atom comparison %d", f.Comp)
}

func bigCoef(r *irow, k string) *big.Int {
	if v, ok := r.coef[k]; ok {
		return v
	}
	return new(big.Int)
}

func negRow(r *irow) *irow {
	out := &irow{coef: make(map[string]*big.Int, len(r.coef)), c: new(big.Int).Neg(r.c)}
	for k, v := range r.coef {
		out.coef[k] = new(big.Int).Neg(v)
	}
	return out
}

func gcd64(a, b int64) int64 {
	for b != 0 {
		a, b = b, a%b
	}
	return abs64(a)
}

func abs64(a int64) int64 {
	if a < 0 {
		return -a
	}
	return a
}

func mulOverflows(a, b int64) bool {
	if a == 0 || b == 0 {
		return false
	}
	c := a * b
	return c/b != a || (a == -1 && b == math.MinInt64) || (b == -1 && a == math.MinInt64)
}

// An fmTerm indexes either a variable in a row's coefficient vector or
// an input inequality in its witness. Both vectors are sorted and sparse.
type fmTerm struct {
	index  int
	weight int64
}

// A row is constant + coefficients ≤ 0. Its coefficients and then its
// nonnegative witness occupy [start, split) and [split, end) in the arena.
// Offsets stay valid when the arena grows.
type fmRow struct {
	constant          int64
	start, split, end int
}

type fmWorkspace struct {
	terms                    []fmTerm
	rows, positive, negative []fmRow
	names                    []string
	ids                      map[string]int
	order                    []int
}

var fmWorkspaces = sync.Pool{New: func() any { return new(fmWorkspace) }}

func (w *fmWorkspace) release() {
	// Don't retain storage from unusually large proofs. The only
	// references into inputs are variable names.
	if cap(w.terms) > 1<<15 || cap(w.rows) > refinementRowBudget ||
		cap(w.positive) > refinementRowBudget || cap(w.negative) > refinementRowBudget ||
		cap(w.names) > 512 {
		return
	}
	clear(w.names)
	w.names = w.names[:0]
	clear(w.ids)
	fmWorkspaces.Put(w)
}

// addScaled computes sum + x·scale, checking both operations separately.
func addScaled(sum, x, scale int64) (int64, bool) {
	if scale != 1 && mulOverflows(x, scale) {
		return 0, false
	}
	product := x * scale
	result := sum + product
	return result, (sum^result)&(product^result) >= 0
}

// appendFMTerms merges two ordered sparse vectors. Check each product
// and sum before discarding zero terms, including a cancelled pivot.
func appendFMTerms(out, a []fmTerm, k int64, b []fmTerm, m int64) ([]fmTerm, bool) {
	if n := len(out) + len(a) + len(b); n > cap(out) {
		next := make([]fmTerm, len(out), max(n, 2*cap(out)))
		copy(next, out)
		out = next
	}
	for len(a) != 0 || len(b) != 0 {
		var term fmTerm
		var ok bool
		switch {
		case len(b) == 0 || len(a) != 0 && a[0].index < b[0].index:
			term, a = a[0], a[1:]
			term.weight, ok = addScaled(0, term.weight, k)
		case len(a) == 0 || b[0].index < a[0].index:
			term, b = b[0], b[1:]
			term.weight, ok = addScaled(0, term.weight, m)
		default:
			term = a[0]
			term.weight, ok = addScaled(0, term.weight, k)
			if ok {
				term.weight, ok = addScaled(term.weight, b[0].weight, m)
			}
			a, b = a[1:], b[1:]
		}
		if !ok {
			return out, false
		}
		if term.weight != 0 {
			out = append(out, term)
		}
	}
	return out, true
}

func (w *fmWorkspace) combine(a fmRow, k int64, b fmRow, m int64) (fmRow, bool) {
	constant, ok := addScaled(0, a.constant, k)
	if !ok {
		return fmRow{}, false
	}
	constant, ok = addScaled(constant, b.constant, m)
	if !ok {
		return fmRow{}, false
	}
	start := len(w.terms)
	w.terms, ok = appendFMTerms(w.terms, w.terms[a.start:a.split], k, w.terms[b.start:b.split], m)
	if !ok {
		return fmRow{}, false
	}
	split := len(w.terms)
	w.terms, ok = appendFMTerms(w.terms, w.terms[a.split:a.end], k, w.terms[b.split:b.end], m)
	if !ok {
		return fmRow{}, false
	}

	// Divide the coefficients, constant and witness by their common
	// factor. Once it reaches one no further terms can reduce it.
	terms := w.terms[start:]
	g := abs64(constant)
	for _, term := range terms {
		if g == 1 {
			break
		}
		g = gcd64(g, abs64(term.weight))
	}
	if g > 1 {
		constant /= g
		for i := range terms {
			terms[i].weight /= g
		}
	}
	return fmRow{constant: constant, start: start, split: split, end: len(w.terms)}, true
}

// startCase packs the input rows, assigning provisional IDs on a single
// scan of their maps, then renumbers them in lexicographic pivot order.
// A non-nil result is the first contradictory input's witness.
func (w *fmWorkspace) startCase(inputs []*LinExpr) []fmTerm {
	w.terms, w.rows = w.terms[:0], w.rows[:0]
	if n := len(inputs); cap(w.terms) < n {
		w.terms = make([]fmTerm, 0, n)
	}
	if n := len(inputs); cap(w.rows) < n {
		w.rows = make([]fmRow, 0, n)
	}
	clear(w.names)
	w.names = w.names[:0]
	clear(w.ids)
	if w.ids == nil {
		w.ids = make(map[string]int)
	}
	for i, in := range inputs {
		start := len(w.terms)
		for name, c := range in.Coeff {
			if c == 0 {
				continue
			}
			id, ok := w.ids[name]
			if !ok {
				id = len(w.names)
				w.ids[name] = id
				w.names = append(w.names, name)
			}
			w.terms = append(w.terms, fmTerm{index: id, weight: c})
		}
		split := len(w.terms)
		w.terms = append(w.terms, fmTerm{index: i, weight: 1})
		if start == split && in.Const > 0 {
			return w.terms[split:]
		}
		w.rows = append(w.rows, fmRow{constant: in.Const, start: start, split: split, end: split + 1})
	}
	sort.Strings(w.names)
	if n := len(w.names); cap(w.order) < n {
		w.order = make([]int, n)
	} else {
		w.order = w.order[:n]
	}
	for i, name := range w.names {
		w.order[w.ids[name]] = i
	}
	for _, r := range w.rows {
		coeff := w.terms[r.start:r.split]
		for i := range coeff {
			coeff[i].index = w.order[coeff[i].index]
		}
		switch len(coeff) {
		case 0, 1:
		case 2:
			if coeff[0].index > coeff[1].index {
				coeff[0], coeff[1] = coeff[1], coeff[0]
			}
		default:
			slices.SortFunc(coeff, func(a, b fmTerm) int { return a.index - b.index })
		}
	}
	return nil
}

// compact reclaims dead rows between pivots. Live rows remain in arena
// order, so moving a row down can't overwrite a later row.
func (w *fmWorkspace) compact() {
	off := 0
	for i := range w.rows {
		r := &w.rows[i]
		if delta := r.start - off; delta != 0 {
			copy(w.terms[off:], w.terms[r.start:r.end])
			r.start, r.split, r.end = off, r.split-delta, r.end-delta
		}
		off = r.end
	}
	w.terms = w.terms[:off]
}

// refute searches for a Farkas refutation by Fourier–Motzkin elimination
// (Dantzig & Eaves 1973). It visits each pivot and positive/negative row
// pair in order. A positive constant ≤ 0 refutes the system over ℚ and
// thus over ℤ. The witness lasts until the next case or workspace release.
func (w *fmWorkspace) refute(inputs []*LinExpr, budget int) ([]fmTerm, error) {
	if witness := w.startCase(inputs); witness != nil {
		return witness, nil
	}
	dead := 0
	for pivot := range w.names {
		pos, neg := w.positive[:0], w.negative[:0]
		keep := w.rows[:0]
		for _, r := range w.rows {
			// Earlier pivots are gone, so only the first nonzero
			// coefficient can belong to this pivot.
			if r.start == r.split || w.terms[r.start].index != pivot {
				keep = append(keep, r)
				continue
			}
			dead += r.end - r.start
			if w.terms[r.start].weight > 0 {
				pos = append(pos, r)
			} else {
				neg = append(neg, r)
			}
		}
		w.positive, w.negative = pos, neg
		w.rows = keep
		for _, p := range pos {
			m := w.terms[p.start].weight
			for _, n := range neg {
				r, ok := w.combine(p, -w.terms[n.start].weight, n, m)
				if !ok {
					return nil, errors.New("core: coefficient overflow in elimination")
				}
				if r.start == r.split && r.constant > 0 {
					return w.terms[r.split:r.end], nil
				}
				w.rows = append(w.rows, r)
				if len(w.rows) > budget {
					return nil, errors.New("core: proof budget exhausted")
				}
			}
		}
		if dead >= 256 && dead >= len(w.terms)/2 {
			w.compact()
			dead = 0
		}
	}
	return nil, errors.New("core: obligation not refutable in linear arithmetic")
}
