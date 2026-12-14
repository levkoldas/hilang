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
// comparisons ≤ < = ≠ ≥ >, + - * over integer literals and atoms) and is
// never given source text; source formulas reach the kernel as syntax
// trees (formula.go).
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
	case unicode.IsLetter(r) || r == '_' || r == '$':
		start := p.pos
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

func (p *formulaParser) or() (*Formula, error) {
	left, err := p.and()
	if err != nil {
		return nil, err
	}
	for p.tok.kind == tokOp && p.tok.text == "∨" {
		p.next()
		right, err := p.and()
		if err != nil {
			return nil, err
		}
		left = &Formula{Kind: FormOr, Args: []*Formula{left, right}}
	}
	return left, nil
}

func (p *formulaParser) and() (*Formula, error) {
	left, err := p.unary()
	if err != nil {
		return nil, err
	}
	for p.tok.kind == tokOp && p.tok.text == "∧" {
		p.next()
		right, err := p.unary()
		if err != nil {
			return nil, err
		}
		left = &Formula{Kind: FormAnd, Args: []*Formula{left, right}}
	}
	return left, nil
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
	name, err := p.atomName()
	if err != nil {
		return nil, err
	}
	return linAtom(name), nil
}

// atomName parses a variable or an application f(a, …) whose arguments
// are polynomials; the application's key renders them canonically.
func (p *formulaParser) atomName() (string, error) {
	if p.tok.kind != tokIdent {
		return "", fmt.Errorf("core: expected arithmetic atom, found %q", p.tok.text)
	}
	name := p.tok.text
	p.next()
	if p.tok.kind != tokLParen {
		return name, nil
	}
	p.next()
	var args []*LinExpr
	if p.tok.kind != tokRParen {
		for {
			a := &LinExpr{}
			if err := p.lin(a, 1); err != nil {
				return "", err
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
		return "", errors.New("core: unclosed application in formula")
	}
	return appKey(name, args), nil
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
		return &out
	}
}

// maxBranches bounds the disjunctive normal form of a negated goal; a
// goal whose refutation would need more cases is not decided in-process.
const maxBranches = 64

const refinementRowBudget = 4096

// dnfPlan counts cases before expanding them. Nodes are in preorder, so
// end skips a subtree and cases selects a disjunct without building
// intermediate Cartesian products.
type dnfPlan []dnfNode

type dnfNode struct {
	left, right *LinExpr
	row, alt    *irow // the normalized row(s), exact
	end         int
	cases       uint8 // at most maxBranches
	kind        LogicOp
	comp        CompOp
	normalized  bool
}

func (p dnfPlan) add(f *Formula) (dnfPlan, error) {
	i := len(p)
	p = append(p, dnfNode{kind: f.Kind, comp: f.Comp, left: f.Left, right: f.Right})
	count := 1
	switch f.Kind {
	case FormFalse:
		count = 0
	case FormAnd, FormOr:
		if f.Kind == FormOr {
			count = 0
		}
		for _, a := range f.Args {
			child := len(p)
			var err error
			p, err = p.add(a)
			if err != nil {
				return nil, err
			}
			n := int(p[child].cases)
			if f.Kind == FormOr {
				count += n
			} else {
				count *= n
				if count > maxBranches {
					return nil, errors.New("core: formula has too many disjunctive cases")
				}
			}
		}
	}
	if count > maxBranches {
		return nil, errors.New("core: formula has too many disjunctive cases")
	}
	p[i].end, p[i].cases = len(p), uint8(count)
	return p, nil
}

// branch appends the atoms in case k in certificate order.
func (p dnfPlan) branch(dst []int, n, k int) []int {
	v := &p[n]
	switch v.kind {
	case FormTrue, FormFalse:
	case FormOr:
		for j := n + 1; j < v.end; j = p[j].end {
			c := int(p[j].cases)
			if k < c {
				return p.branch(dst, j, k)
			}
			k -= c
		}
	case FormAnd:
		// Earlier operands vary more slowly. Every child in a
		// reachable conjunction has a nonzero case count.
		stride := int(v.cases)
		for j := n + 1; j < v.end; j = p[j].end {
			if c := int(p[j].cases); c == 1 {
				dst = p.branch(dst, j, 0)
			} else {
				stride /= c
				dst = p.branch(dst, j, k/stride)
				k %= stride
			}
		}
	default:
		dst = append(dst, n)
	}
	return dst
}

// normalize turns an atom into rows Σ c·a + c₀ ≤ 0 in exact arithmetic
// (a row's constant may lie outside int64: x < −9223372036854775807 is
// x + 2^63 ≤ 0). Each row is immutable and shared by every case
// containing the atom: an equality gives two rows, a disequality one of
// two alternatives.
func (n *dnfNode) normalize() error {
	if n.left == nil || n.right == nil {
		return errors.New("core: malformed atom")
	}
	d := bigRow(n.left) // left − right
	sub := bigRow(n.right)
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
	switch n.comp {
	case CompLe:
		n.row = d
	case CompLt:
		d.c.Add(d.c, one)
		n.row = d
	case CompGe:
		n.row = negRow(d)
	case CompGt:
		r := negRow(d)
		r.c.Add(r.c, one)
		n.row = r
	case CompEq:
		n.row, n.alt = d, negRow(d)
	case CompNe:
		// d + 1 ≤ 0 or −d + 1 ≤ 0
		a, b := negRow(negRow(d)), negRow(d)
		a.c.Add(a.c, one)
		b.c.Add(b.c, one)
		n.row, n.alt = a, b
	default:
		return fmt.Errorf("core: unsupported atom comparison %d", n.comp)
	}
	n.normalized = true
	return nil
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

// appendCases resolves disequalities and lays out only the final rows.
// An equality contributes both inequalities; a disequality selects one.
func (p dnfPlan) appendCases(cases [][]*irow, atoms []int) ([][]*irow, error) {
	choices, width := 1, len(atoms)
	for _, i := range atoms {
		n := &p[i]
		if !n.normalized {
			if err := n.normalize(); err != nil {
				return nil, err
			}
		}
		if n.comp == CompNe {
			choices *= 2
			if choices > maxBranches {
				return nil, errors.New("core: refinement branch limit exceeded")
			}
		} else if n.alt != nil {
			width++
		}
	}
	if choices > maxBranches-len(cases) {
		return nil, errors.New("core: goal splits into too many cases")
	}
	flat := make([]*irow, width*choices)
	for j := range choices {
		rows := flat[j*width : j*width : (j+1)*width]
		stride := choices
		for _, i := range atoms {
			n := &p[i]
			if n.comp == CompNe {
				stride >>= 1
				if j&stride != 0 {
					rows = append(rows, n.alt)
				} else {
					rows = append(rows, n.row)
				}
			} else {
				rows = append(rows, n.row)
				if n.alt != nil {
					rows = append(rows, n.alt)
				}
			}
		}
		cases = append(cases, rows)
	}
	return cases, nil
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
