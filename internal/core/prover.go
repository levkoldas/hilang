package core

import (
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/big"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/cbor"
	"hilang/internal/hash"
	"hilang/internal/presburger"
)

// Arithmetic certificates (version 4).
//
// A goal φ under hypotheses H is proved by refuting H ∧ ¬φ. The kernel
// derives the refuted formulas from the goal and hypotheses it is given
// (with the range of every Float ordinal they mention, floats.go); a
// certificate supplies only the choices a search made:
//
//	steps   the quantifier steps that ground H ∧ ¬φ (quantifier.go);
//	cong    pairs of applications [f(s̄), f(t̄)] of one function, each
//	        adding its functional-consistency instance
//	        s̄ ≠ t̄ ∨ f(s̄) = f(t̄) (the search chooses them by theory
//	        combination, below);
//	lemmas  product facts [u, v, U, V]: u·v ≥ 0 once the trees U and V
//	        refute the ground facts with u < 0 and with v < 0; with v
//	        empty, u·u ≥ 0, which needs no premise. These are the McCormick
//	        and sign facts about products of bounded quantities;
//	tree    the refutation of the ground facts, congruences and lemmas.
//
// A case of a refutation is a conjunction of rows r ≡ Σ cᵢ·aᵢ + c ≤ 0 over
// atoms (a strict comparison tightened over ℤ, an equality two rows) and
// the disjunctions still open (a disequality a ≠ b is a < b ∨ a > b). A
// tree refutes a case; the kernel replays it in exact (big integer)
// arithmetic:
//
//	[0, [[i, λ]…]]          Farkas: Σ λ·row_i has no atom and a positive
//	                        constant (λ > 0), so the rows are contradictory
//	                        over ℚ and hence over ℤ.
//	[1, [[i, λ]…], t]       Cut (Chvátal–Gomory): r = Σ λ·row_i; dividing
//	                        r's atom coefficients by their gcd g and
//	                        rounding the constant up, ⌈c/g⌉, keeps every
//	                        integer solution. The cut is appended as the
//	                        next row and t refutes the extended case.
//	[2, e, t₁, t₂]          Split: every integer satisfies e ≤ 0 or
//	                        −e + 1 ≤ 0; t₁ and t₂ refute the case extended
//	                        by each row.
//	[3, d, [t₁…tₙ]]         Case split on the d-th open disjunction: tⱼ
//	                        refutes the case without it and with its j-th
//	                        disjunct.
//
// The search splits disjunctions lazily (DPLL): it refutes the rows alone
// first, splits a disjunction whose disjuncts the rows close at once but
// for one before any other, and drops a split whose first case's
// refutation does not use what the case added (backjumping), so a
// hypothesis the proof does not need costs nothing however many
// disjunctions it has. Cuts and splits make the refutations
// integer-complete for the problems the Omega test decides
// (internal/presburger), which the search consults to stop on a
// satisfiable case; the Omega test itself is never trusted.
//
// Applications are uninterpreted functions of their arguments, combined
// with the arithmetic by model-based theory combination (de Moura and
// Bjørner, "Model-based theory combination", SMT 2007), a Nelson–Oppen
// procedure for the non-convex integers: a case the arithmetic cannot
// refute is given an integer model, completed over the applications it
// leaves free (equal arguments, equal values), and checked for functional
// consistency. Two applications of one function whose arguments the model
// equates but whose values it separates add their congruence instance to
// the case, which the search then refutes on: the arithmetic decides the
// argument disequalities (arithmetic equalities feed congruence) and the
// equality of the values joins the rows (congruence equalities feed
// arithmetic). A case no instance is violated in is satisfiable over the
// integers with uninterpreted functions. The instances become the
// certificate's cong pairs; the kernel builds each fact from its pair.

const (
	certVersion    = 4
	certSolver     = "hilang-omega-v4"
	certChecker    = "hilang-kernel-v4"
	maxTreeNodes   = 1 << 14
	maxSplitDepth  = 24
	intRowBudget   = 2048
	maxLemmaProbes = 64
	// maxRelationalBounds bounds the rows productLemmas tries per factor.
	maxRelationalBounds = 4
	maxCongruences      = 256
	maxCEGISRounds      = 8
	maxCEGISTerms       = 8
	groundRounds        = 3
)

// errNotValid reports a goal the Omega test refutes: some integer point
// satisfies the hypotheses and violates the goal.
var errNotValid = errors.New("core: the goal is false for some integers satisfying the hypotheses")

// errInstances reports a satisfiable case of a problem with universals:
// the instances tried do not refute it, more might.
var errInstances = errors.New("core: the quantifier instances tried leave a case some integers satisfy")

// errBudget reports a search that ran out of its proof_budget.
var errBudget = errors.New("core: proof budget exhausted")

// errRational reports a case the rationals satisfy.
var errRational = errors.New("core: no refutation over the rationals (linarith does not use integrality)")

// decision selects a decision procedure; the arithmetic tactics
// (tactics.go) are its modes.
type decision uint8

const (
	// decideRational: Farkas refutations over ℚ (linarith). Strict
	// comparisons of integers are tightened as they are normalized;
	// nothing else uses integrality.
	decideRational decision = iota
	// decideInteger: complete for linear integer arithmetic (omega):
	// Chvátal–Gomory cuts, integer splits and the Omega test. Universals
	// are not instantiated; monomials are opaque.
	decideInteger
	// decideFull: decideInteger with quantifier instantiation by
	// E-matching, functional congruence and product lemmas (the automatic
	// procedure, and smt's certificates).
	decideFull
	// decideCEGIS: decideFull with counterexample-guided instantiation
	// (cegis).
	decideCEGIS
)

// proveOpts configures a search.
type proveOpts struct {
	mode decision
	// budget counts the search steps left (proof_budget); nil bounds the
	// search by the fixed limits alone.
	budget *int
}

// --- Rows. ---

type irow struct {
	coef map[string]*big.Int
	c    *big.Int
	from []ipar // the cut's combination; nil for a row of the case
	id   string // key, once computed
}

type ipar struct {
	row *irow
	w   int64
}

func bigRow(l *LinExpr) *irow {
	r := &irow{coef: map[string]*big.Int{}, c: big.NewInt(l.Const)}
	for k, c := range l.Coeff {
		if c != 0 {
			r.coef[k] = big.NewInt(c)
		}
	}
	return r
}

func (r *irow) contradiction() bool { return len(r.coef) == 0 && r.c.Sign() > 0 }

// key identifies a row by its content.
func (r *irow) key() string {
	if r.id != "" {
		return r.id
	}
	keys := make([]string, 0, len(r.coef))
	for k := range r.coef {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range keys {
		b.WriteString(r.coef[k].String())
		b.WriteByte('*')
		b.WriteString(k)
		b.WriteByte(' ')
	}
	b.WriteString(r.c.String())
	r.id = b.String()
	return r.id
}

// tighten divides the atom coefficients by their gcd and rounds the
// constant up: the Chvátal–Gomory cut of a row over ℤ.
func tighten(coef map[string]*big.Int, c *big.Int) *big.Int {
	g := new(big.Int)
	for _, x := range coef {
		g.GCD(nil, nil, g, new(big.Int).Abs(x))
	}
	if g.Sign() == 0 || g.Cmp(big.NewInt(1)) == 0 {
		return c
	}
	for k, x := range coef {
		coef[k] = new(big.Int).Quo(x, g)
	}
	// ⌈c/g⌉ for g > 0.
	q, m := new(big.Int).DivMod(c, g, new(big.Int))
	if m.Sign() != 0 {
		q.Add(q, big.NewInt(1))
	}
	return q
}

// combineRows forms λ₁·a + λ₂·b and tightens it.
func combineRows(a *irow, wa int64, b *irow, wb int64) *irow {
	r := &irow{coef: map[string]*big.Int{}, from: []ipar{{a, wa}, {b, wb}}}
	x, y := big.NewInt(wa), big.NewInt(wb)
	for k, v := range a.coef {
		r.coef[k] = new(big.Int).Mul(v, x)
	}
	for k, v := range b.coef {
		s := new(big.Int).Mul(v, y)
		if cur, ok := r.coef[k]; ok {
			s.Add(s, cur)
		}
		if s.Sign() == 0 {
			delete(r.coef, k)
		} else {
			r.coef[k] = s
		}
	}
	c := new(big.Int).Mul(a.c, x)
	c.Add(c, new(big.Int).Mul(b.c, y))
	r.c = tighten(r.coef, c)
	return r
}

// smallRows converts rows whose numbers fit in int64.
func smallRows(rows []*irow) ([]*LinExpr, bool) {
	out, exact := clampedRows(rows)
	if !exact {
		return nil, false
	}
	return out, true
}

// clampedRows converts rows, a number beyond int64 clamped to ±(2⁶³ − 1):
// exact reports that none was. A clamped row has a number beyond
// moderateLimit, so the relaxations of theory combination drop it
// (moderate), while it still names its applications to them.
func clampedRows(rows []*irow) (out []*LinExpr, exact bool) {
	exact = true
	clamp := func(v *big.Int) int64 {
		if v.IsInt64() {
			return v.Int64()
		}
		exact = false
		if v.Sign() > 0 {
			return math.MaxInt64
		}
		return -math.MaxInt64
	}
	out = make([]*LinExpr, len(rows))
	for i, r := range rows {
		l := &LinExpr{Const: clamp(r.c), Coeff: make(map[string]int64, len(r.coef))}
		for k, v := range r.coef {
			l.Coeff[k] = clamp(v)
		}
		out[i] = l
	}
	return out, exact
}

func hasMonomial(rows []*LinExpr) bool {
	for _, r := range rows {
		for k := range r.Coeff {
			if len(monomialFactors(k)) > 1 {
				return true
			}
		}
	}
	return false
}

// omegaSatisfiable decides a case over ℤ with the Omega test.
func omegaSatisfiable(rows []*LinExpr) (bool, error) {
	ids := map[string]int{}
	for _, r := range rows {
		for _, k := range sortedKeys(r.Coeff) {
			if _, ok := ids[k]; !ok {
				ids[k] = len(ids)
			}
		}
	}
	p := presburger.Problem{Vars: len(ids)}
	for _, r := range rows {
		con := presburger.Constraint{Coef: make([]int64, len(ids))}
		// Σ c·x + c₀ ≤ 0  ⇔  −Σ c·x − c₀ ≥ 0
		for k, c := range r.Coeff {
			if c == 0 {
				continue
			}
			if c == math.MinInt64 {
				return false, errOverflow
			}
			con.Coef[ids[k]] = -c
		}
		if r.Const == math.MinInt64 {
			return false, errOverflow
		}
		con.Const = -r.Const
		p.Cons = append(p.Cons, con)
	}
	return p.Satisfiable()
}

// --- Cases. ---

// pending is a disjunction a case has yet to split.
type pending struct {
	alts []*Formula
	id   string
}

func (e *pending) key() string {
	if e.id == "" {
		keys := make([]string, len(e.alts))
		for i, a := range e.alts {
			keys[i] = formulaKey(a)
		}
		e.id = strings.Join(keys, "|")
	}
	return e.id
}

// rstate is a case: its rows and its open disjunctions. Extending a case
// never changes the case it extends.
type rstate struct {
	rows []*irow
	pend []*pending
}

// stateOf is the case asserting fs.
func stateOf(fs []*Formula) (rstate, error) {
	var s rstate
	var err error
	for _, f := range fs {
		if s, err = s.assume(f); err != nil {
			return s, err
		}
	}
	return s, nil
}

func (s rstate) withRow(r *irow) rstate {
	return rstate{rows: append(slices.Clip(s.rows), r), pend: s.pend}
}

func (s rstate) withPend(alts []*Formula) rstate {
	return rstate{rows: s.rows, pend: append(slices.Clip(s.pend), &pending{alts: alts})}
}

// assume extends the case by a quantifier-free formula: atoms become rows,
// disjunctions open.
func (s rstate) assume(f *Formula) (rstate, error) {
	switch f.Kind {
	case FormTrue:
		return s, nil
	case FormFalse:
		return s.withRow(&irow{coef: map[string]*big.Int{}, c: big.NewInt(1)}), nil
	case FormNot:
		if len(f.Args) == 1 {
			return s.assume(negateFormula(f.Args[0]))
		}
	case FormAtom:
		if f.Comp == CompNe {
			if f.Left == nil || f.Right == nil {
				return s, errors.New("core: malformed atom")
			}
			return s.withPend([]*Formula{atomF(f.Left, CompLt, f.Right), atomF(f.Left, CompGt, f.Right)}), nil
		}
		rows, err := atomRows(f)
		if err != nil {
			return s, err
		}
		s.rows = append(slices.Clip(s.rows), rows...)
		return s, nil
	case FormAnd:
		var err error
		for _, a := range f.Args {
			if s, err = s.assume(a); err != nil {
				return s, err
			}
		}
		return s, nil
	case FormOr:
		switch len(f.Args) {
		case 0:
			return s.assume(&Formula{Kind: FormFalse})
		case 1:
			return s.assume(f.Args[0])
		}
		return s.withPend(f.Args), nil
	}
	return s, fmt.Errorf("core: %s is not a quantifier-free formula", f)
}

// caseOf is case j of the d-th open disjunction of s.
func (s rstate) caseOf(d, j int) (rstate, error) {
	e := s.pend[d]
	pend := make([]*pending, 0, len(s.pend)-1)
	pend = append(append(pend, s.pend[:d]...), s.pend[d+1:]...)
	return rstate{rows: s.rows, pend: pend}.assume(e.alts[j])
}

// --- Refutation trees (proof search). ---

const (
	nodeFarkas uint8 = iota
	nodeCut
	nodeSplit
	nodeCase
)

// ptree is a refutation as the search builds it; rows are referenced by
// content, so a subtree refutes every case that has its rows.
type ptree struct {
	kind  uint8
	pairs []ipar   // Farkas and cut: Σ w·row
	row   *irow    // cut: the tightened combination; split: e ≤ 0
	alt   *irow    // split: −e + 1 ≤ 0
	split *LinExpr // split: e
	pend  string   // case split: the disjunction's key
	kids  []*ptree
}

type search struct {
	mode   decision
	budget *int
	nodes  int
	// universal records that a grounding met a universal: a satisfiable
	// case then is not a counterexample.
	universal bool
	// literal records an existential over a literal range.
	literal bool
	// satRows are the rows of the first case found satisfiable.
	satRows []*irow
	// ground and universals are the last grounding's formulas and the
	// universals it met (cegis evaluates them in a model).
	ground     []*Formula
	universals []*Formula
	// combine enables theory combination in the cases refute reaches;
	// cong are the congruence pairs it added, in order, and congSeen
	// their keys, congActive those added on the way to the case refute
	// is in.
	combine    bool
	cong       [][2]string
	congSeen   map[string]bool
	congActive map[string]bool
}

// step counts one search step against the bounds.
func (q *search) step() error {
	if q.nodes++; q.nodes > maxTreeNodes {
		return errors.New("core: the refutation search exceeds its bound")
	}
	if q.budget != nil {
		if *q.budget <= 0 {
			return errBudget
		}
		*q.budget--
	}
	return nil
}

// farkasTree refutes rows over ℚ by Fourier–Motzkin elimination, when
// their numbers fit in int64.
func farkasTree(rows []*irow) *ptree {
	small, ok := smallRows(rows)
	if !ok {
		return nil
	}
	work := fmWorkspaces.Get().(*fmWorkspace)
	defer work.release()
	witness, err := work.refute(small, refinementRowBudget)
	if err != nil {
		return nil
	}
	pairs := make([]ipar, len(witness))
	for i, t := range witness {
		pairs[i] = ipar{rows[t.index], t.weight}
	}
	return &ptree{kind: nodeFarkas, pairs: pairs}
}

// refute finds a refutation of the case s.
func (q *search) refute(s rstate) (*ptree, error) {
	if err := q.step(); err != nil {
		return nil, err
	}
	if t := farkasTree(s.rows); t != nil {
		return t, nil
	}
	if len(s.pend) == 0 {
		return q.leaf(s)
	}
	d := q.pick(s)
	e := s.pend[d]
	node := &ptree{kind: nodeCase, pend: e.key()}
	for j := range e.alts {
		c, err := s.caseOf(d, j)
		if err != nil {
			return nil, err
		}
		t, err := q.refute(c)
		if err != nil {
			return nil, err
		}
		if !usesCase(t, s, c) {
			return t, nil // the disjunction is irrelevant: backjump
		}
		node.kids = append(node.kids, t)
	}
	return node, nil
}

// pick chooses the disjunction to split: the first with the fewest
// disjuncts. Choosing costs no refutation attempt; backjumping (refute)
// discards the splits a refutation turns out not to need.
func (q *search) pick(s rstate) int {
	best := 0
	for d, e := range s.pend {
		if len(e.alts) < len(s.pend[best].alts) {
			best = d
		}
	}
	return best
}

// usesCase reports whether a refutation of case c of s draws on what the
// case added to s (conservatively, by content).
func usesCase(t *ptree, s, c rstate) bool {
	have := make(map[string]bool, len(s.rows))
	for _, r := range s.rows {
		have[r.key()] = true
	}
	added := map[string]bool{}
	for _, r := range c.rows[len(s.rows):] {
		if !have[r.key()] {
			added[r.key()] = true
		}
	}
	open := make(map[string]bool, len(s.pend))
	for _, e := range s.pend {
		open[e.key()] = true
	}
	addedPend := map[string]bool{}
	for _, e := range c.pend {
		if !open[e.key()] {
			addedPend[e.key()] = true
		}
	}
	if len(added) == 0 && len(addedPend) == 0 {
		return false
	}
	var walk func(t *ptree) bool
	walk = func(t *ptree) bool {
		for _, p := range t.pairs {
			if added[p.row.key()] {
				return true
			}
		}
		if t.kind == nodeCase && addedPend[t.pend] {
			return true
		}
		return slices.ContainsFunc(t.kids, walk)
	}
	return walk(t)
}

// leaf refutes a case without open disjunctions: over ℚ the Farkas
// attempt failed; over ℤ the Omega test stops a satisfiable case, else
// cuts and splits search for a refutation. Under theory combination a
// case the Omega test does not refute (satisfiable, or beyond it: with
// monomials, or numbers it overflows on, int64's included) whose model
// violates functional consistency is refuted with the congruences it
// violates instead.
func (q *search) leaf(s rstate) (*ptree, error) {
	if q.mode == decideRational {
		return nil, errRational
	}
	rows, budget := s.rows, maxTreeNodes
	small, exact := clampedRows(s.rows)
	if exact {
		sat, decided := false, false
		if !hasMonomial(small) {
			var err error
			sat, err = omegaSatisfiable(small)
			decided = err == nil
		}
		if sat || !decided {
			if t, combined, err := q.combineCase(s, small, true); combined || err != nil {
				return t, err
			}
		}
		if sat {
			if q.satRows == nil {
				q.satRows = s.rows
			}
			if q.universal {
				return nil, errInstances
			}
			return nil, errNotValid
		}
		if !decided && !hasMonomial(small) {
			// The Omega test overflows on the large numbers of range facts
			// (x ≤ 2⁶³ − 1); without them it decides the rest. Rows it
			// refutes are refuted alone; rows it satisfies leave the large
			// facts to refute them, by a short search.
			keep := moderate(small)
			sub := make([]*LinExpr, len(keep))
			for i, k := range keep {
				sub[i] = small[k]
			}
			if msat, err := omegaSatisfiable(sub); err == nil {
				if msat {
					budget = maxRangeNodes
				} else {
					rows = make([]*irow, len(keep))
					for i, k := range keep {
						rows[i] = s.rows[k]
					}
				}
			}
		}
	}
	is := &isearch{budget: budget, q: q}
	t, ok := is.node(rows, maxSplitDepth)
	if !ok {
		if is.err != nil {
			return nil, is.err
		}
		if !exact {
			// Numbers beyond int64 keep the case from the Omega test; the
			// search may still need the congruences of its applications.
			if t, combined, err := q.combineCase(s, small, false); combined || err != nil {
				return t, err
			}
		}
		if q.satRows == nil {
			q.satRows = s.rows
		}
		return nil, errors.New("core: no integer refutation within the search budget")
	}
	return t, nil
}

// combineCase extends the case s by the congruence instances an integer
// model of its rows violates and refutes the extension; rows are s's,
// exact unless clamped (clampedRows). combined is false when theory
// combination is off, the rows have no model or the model violates no
// instance not already added on the way to s (whose model may stray from
// rows it relaxes).
func (q *search) combineCase(s rstate, rows []*LinExpr, exact bool) (t *ptree, combined bool, err error) {
	if !q.combine {
		return nil, false, nil
	}
	var added []string
	for _, pr := range congruenceViolations(rows, exact) {
		key := pr[0] + "\x00" + pr[1]
		if q.congActive[key] {
			continue
		}
		if !q.congSeen[key] {
			if len(q.cong) == maxCongruences {
				continue
			}
			q.congSeen[key] = true
			q.cong = append(q.cong, pr)
		}
		f, err := congruence(pr[0], pr[1])
		if err != nil {
			return nil, false, err
		}
		if s, err = s.assume(f); err != nil {
			return nil, false, err
		}
		added = append(added, key)
	}
	if len(added) == 0 {
		return nil, false, nil
	}
	for _, k := range added {
		q.congActive[k] = true
	}
	t, err = q.refute(s)
	for _, k := range added {
		delete(q.congActive, k)
	}
	return t, true, err
}

// congruenceViolations are the pairs of applications in rows, of one
// function, whose arguments an integer model of the rows equates and
// whose values it separates. The model is completed over the atoms the
// arguments mention and the rows do not: an application with the
// arguments of one already valued takes its value, any other atom a fresh
// value beyond every value so far. Rows the Omega test overflows on (the
// Int range facts, typically), and all rows when some are clamped (not
// exact), are relaxed by dropping the rows with large numbers; the
// relaxation's model then proposes every pair whose arguments it
// equates, as the values it gives need not be the dropped rows'.
func congruenceViolations(rows []*LinExpr, exact bool) [][2]string {
	parsed := appArgs{}
	var apps []string
	heads := map[string]int{}
	shared := false
	for _, r := range rows {
		for k := range r.Coeff {
			if _, done := parsed[k]; done {
				continue
			}
			head, args, ok := parsed.of(k)
			if !ok {
				continue
			}
			apps = append(apps, k)
			g := head + "/" + strconv.Itoa(len(args))
			heads[g]++
			shared = shared || heads[g] > 1
		}
	}
	if !shared {
		return nil
	}
	var model map[string]int64
	ok := false
	if exact {
		model, ok = omegaModel(rows)
	}
	relaxed := !ok
	if relaxed {
		if model, ok = omegaModel(moderateRows(rows)); !ok {
			return nil
		}
	}
	m := &congModel{vals: model, forced: maps.Clone(model), byArgs: map[string]string{}, parsed: parsed}
	for _, v := range model {
		if v == math.MinInt64 {
			return nil
		}
		m.fresh = max(m.fresh, v, -v)
	}
	// Inner applications are shorter than the ones they occur in, so
	// every application of the rows is registered before an argument
	// containing it is completed.
	slices.SortFunc(apps, func(a, b string) int {
		if c := len(a) - len(b); c != 0 {
			return c
		}
		return strings.Compare(a, b)
	})
	var out [][2]string
	for _, a := range apps {
		_, forced := m.forced[a]
		if !forced && !relaxed {
			continue // valued by the completion, where an argument needs it
		}
		head, args, _ := parsed.of(a)
		sig, ok := m.signature(head, args)
		if !ok {
			continue
		}
		other, seen := m.byArgs[sig]
		switch {
		case !seen:
			m.byArgs[sig] = a
		case other == a:
		case relaxed:
			// The relaxation's values do not separate applications the
			// rows it dropped may need equal: every pair it equates the
			// arguments of is a candidate.
			out = append(out, [2]string{other, a})
		default:
			if _, ok := m.forced[other]; !ok {
				m.byArgs[sig] = a
			} else if m.vals[other] != m.vals[a] {
				out = append(out, [2]string{other, a})
			}
		}
	}
	return out
}

// moderateLimit bounds the numbers of the rows moderate keeps, and
// maxRangeNodes the search for a refutation that needs the others.
const (
	moderateLimit = 1 << 40
	maxRangeNodes = 64
)

// moderate lists the rows whose numbers are below moderateLimit.
func moderate(rows []*LinExpr) []int {
	small := func(v int64) bool { return v > -moderateLimit && v < moderateLimit }
	var out []int
	for i, r := range rows {
		keep := small(r.Const)
		for _, c := range r.Coeff {
			keep = keep && small(c)
		}
		if keep {
			out = append(out, i)
		}
	}
	return out
}

// moderateRows are the rows moderate lists.
func moderateRows(rows []*LinExpr) []*LinExpr {
	keep := moderate(rows)
	out := make([]*LinExpr, len(keep))
	for i, k := range keep {
		out[i] = rows[k]
	}
	return out
}

// congModel is an integer model of a case's rows completed over the
// atoms its applications' arguments mention.
type congModel struct {
	vals   map[string]int64  // every valued atom
	forced map[string]int64  // the atoms the rows value
	byArgs map[string]string // function and argument values → application
	parsed appArgs
	fresh  int64 // the largest magnitude valued so far
}

// freshGap separates the fresh values of a completion.
const freshGap = 1 << 20

// next is a fresh value.
func (m *congModel) next() (int64, bool) {
	v, ok := addInt(m.fresh, freshGap)
	if ok {
		m.fresh = v
	}
	return v, ok
}

// value is the value of an atom, completing the model.
func (m *congModel) value(key string) (int64, bool) {
	if v, ok := m.vals[key]; ok {
		return v, true
	}
	if fs := monomialFactors(key); len(fs) > 1 {
		p := int64(1)
		for _, f := range fs {
			x, ok := m.value(f)
			if !ok {
				return 0, false
			}
			if p, ok = mulInt(p, x); !ok {
				return 0, false
			}
		}
		m.vals[key] = p
		return p, true
	}
	if head, args, ok := m.parsed.of(key); ok {
		sig, ok := m.signature(head, args)
		if !ok {
			return 0, false
		}
		if other, ok := m.byArgs[sig]; ok {
			m.vals[key] = m.vals[other]
			return m.vals[key], true
		}
		v, ok := m.next()
		if !ok {
			return 0, false
		}
		m.vals[key], m.byArgs[sig] = v, key
		return v, true
	}
	v, ok := m.next()
	if !ok {
		return 0, false
	}
	m.vals[key] = v
	return v, true
}

// signature identifies a function and the values of its arguments.
func (m *congModel) signature(head string, args []*LinExpr) (string, bool) {
	var b strings.Builder
	b.WriteString(head)
	for _, a := range args {
		v := a.Const
		for _, k := range sortedKeys(a.Coeff) {
			c := a.Coeff[k]
			x, ok := m.value(k)
			if !ok {
				return "", false
			}
			if x, ok = mulInt(c, x); !ok {
				return "", false
			}
			if v, ok = addInt(v, x); !ok {
				return "", false
			}
		}
		b.WriteByte(',')
		b.WriteString(strconv.FormatInt(v, 10))
	}
	return b.String(), true
}

// --- Integer search: Fourier–Motzkin with cuts, and splits. ---

type isearch struct {
	budget int
	q      *search
	err    error
}

// node refutes the rows base.
func (s *isearch) node(base []*irow, depth int) (*ptree, bool) {
	if s.budget--; s.budget < 0 {
		return nil, false
	}
	if err := s.q.step(); err != nil {
		s.err = err
		return nil, false
	}
	if contra := fmTightened(base, ""); contra != nil {
		return emitTree(base, contra), true
	}
	if depth == 0 {
		return nil, false
	}
	x, mid, contra, ok := chooseSplit(base)
	if contra != nil {
		return emitTree(base, contra), true
	}
	if !ok || !mid.IsInt64() || mid.Int64() == math.MinInt64 {
		return nil, false
	}
	le := &irow{coef: map[string]*big.Int{x: big.NewInt(1)}, c: new(big.Int).Neg(mid)}
	ge := &irow{coef: map[string]*big.Int{x: big.NewInt(-1)}, c: new(big.Int).Add(mid, big.NewInt(1))}
	left, ok := s.node(append(slices.Clone(base), le), depth-1)
	if !ok {
		return nil, false
	}
	right, ok := s.node(append(slices.Clone(base), ge), depth-1)
	if !ok {
		return nil, false
	}
	e := &LinExpr{Const: -mid.Int64(), Coeff: map[string]int64{x: 1}}
	return &ptree{kind: nodeSplit, split: e, row: le, alt: ge, kids: []*ptree{left, right}}, true
}

// fmTightened eliminates every atom except keep by Fourier–Motzkin with
// cuts. It returns a contradictory derived row, or nil.
func fmTightened(base []*irow, keep string) *irow {
	if f, contra, ok := loadFMSmall(base); ok {
		if f == nil {
			return contra
		}
		contra, _, _, ok := f.eliminate(keep)
		f.release()
		if ok {
			return contra
		}
	}
	rows, _ := fmProject(base, keep)
	for _, r := range rows {
		if r.contradiction() {
			return r
		}
	}
	return nil
}

func fmProject(base []*irow, keep string) ([]*irow, bool) {
	rows := make([]*irow, 0, len(base))
	seen := map[string]bool{}
	for _, r := range base {
		cr := r
		coef := make(map[string]*big.Int, len(r.coef))
		for k, v := range r.coef {
			coef[k] = v
		}
		if c := tighten(coef, r.c); c != r.c {
			cr = &irow{coef: coef, c: c, from: []ipar{{r, 1}}}
		}
		if cr.contradiction() {
			return []*irow{cr}, true
		}
		if len(cr.coef) == 0 {
			continue
		}
		if k := cr.key(); !seen[k] {
			seen[k] = true
			rows = append(rows, cr)
		}
	}
	for {
		// Pick the atom with the fewest pairs.
		count := map[string][2]int{}
		for _, r := range rows {
			for k, v := range r.coef {
				if k == keep {
					continue
				}
				n := count[k]
				if v.Sign() > 0 {
					n[0]++
				} else {
					n[1]++
				}
				count[k] = n
			}
		}
		if len(count) == 0 {
			return rows, false
		}
		names := make([]string, 0, len(count))
		for k := range count {
			names = append(names, k)
		}
		sort.Strings(names)
		x, best := "", -1
		for _, k := range names {
			n := count[k]
			if p := n[0] * n[1]; best < 0 || p < best {
				x, best = k, p
			}
		}
		var pos, neg, next []*irow
		for _, r := range rows {
			switch v := r.coef[x]; {
			case v == nil:
				next = append(next, r)
			case v.Sign() > 0:
				pos = append(pos, r)
			default:
				neg = append(neg, r)
			}
		}
		for _, p := range pos {
			for _, n := range neg {
				a, b := p.coef[x], new(big.Int).Neg(n.coef[x])
				g := new(big.Int).GCD(nil, nil, a, b)
				wa, wb := new(big.Int).Quo(b, g), new(big.Int).Quo(a, g)
				if !wa.IsInt64() || !wb.IsInt64() {
					continue
				}
				r := combineRows(p, wa.Int64(), n, wb.Int64())
				if r.contradiction() {
					return []*irow{r}, true
				}
				if len(r.coef) == 0 {
					continue
				}
				if k := r.key(); !seen[k] {
					seen[k] = true
					next = append(next, r)
				}
				if len(next) > intRowBudget {
					return nil, false
				}
			}
		}
		rows = next
	}
}

// projectBounds is the integer range the rows give x alone (nil ends are
// unbounded); contra reports rows that are contradictory already.
func projectBounds(base []*irow, x string) (lo, hi *big.Int, contra *irow) {
	rows, isContra := fmProject(base, x)
	if isContra {
		return nil, nil, rows[0]
	}
	for _, r := range rows {
		a := r.coef[x]
		if a == nil || len(r.coef) != 1 {
			continue
		}
		lo, hi = narrowBounds(lo, hi, a, r.c)
	}
	return lo, hi, nil
}

// projectBounds is projectBounds of the case f loaded; ok is false when
// a number leaves int64.
func (f *fmSmall) projectBounds(x string) (lo, hi *big.Int, contra *irow, ok bool) {
	contra, left, _, ok := f.eliminate(x)
	if !ok || contra != nil {
		return nil, nil, contra, ok
	}
	at, _ := slices.BinarySearch(f.names, x)
	for _, r := range left {
		if v := f.words(r); f.rows[r].nnz == 1 && v[at] != 0 {
			lo, hi = narrowBounds(lo, hi, big.NewInt(v[at]), f.constant(v).big())
		}
	}
	return lo, hi, nil, true
}

// narrowBounds narrows [lo, hi] by the row a·x + c ≤ 0.
func narrowBounds(lo, hi, a, c *big.Int) (*big.Int, *big.Int) {
	if a.Sign() > 0 { // a·x + c ≤ 0 ⇒ x ≤ ⌊−c/a⌋
		b := floorDivBig(new(big.Int).Neg(c), a)
		if hi == nil || b.Cmp(hi) < 0 {
			hi = b
		}
	} else { // x ≥ ⌈c/|a|⌉
		b := ceilDivBig(c, new(big.Int).Neg(a))
		if lo == nil || b.Cmp(lo) > 0 {
			lo = b
		}
	}
	return lo, hi
}

// chooseSplit projects the rows on each atom and picks the one with the
// narrowest finite range, split at its midpoint. A projection that is
// itself contradictory is returned as contra.
func chooseSplit(base []*irow) (string, *big.Int, *irow, bool) {
	names := map[string]bool{}
	for _, r := range base {
		for k := range r.coef {
			names[k] = true
		}
	}
	keys := make([]string, 0, len(names))
	for k := range names {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var bestX string
	var bestLo, bestHi, width *big.Int
	var small *fmSmall
	if len(keys) > 0 {
		f, contra, ok := loadFMSmall(base)
		if ok && f == nil {
			return "", nil, contra, false
		}
		if small = f; f != nil {
			defer f.release()
		}
	}
	for _, x := range keys {
		var lo, hi *big.Int
		var contra *irow
		ok := false
		if small != nil {
			lo, hi, contra, ok = small.projectBounds(x)
		}
		if !ok {
			lo, hi, contra = projectBounds(base, x)
		}
		if contra != nil {
			return "", nil, contra, false
		}
		if lo == nil || hi == nil || lo.Cmp(hi) >= 0 {
			continue
		}
		w := new(big.Int).Sub(hi, lo)
		if width == nil || w.Cmp(width) < 0 {
			bestX, bestLo, bestHi, width = x, lo, hi, w
		}
	}
	if width == nil {
		return "", nil, nil, false
	}
	mid := new(big.Int).Add(bestLo, bestHi)
	mid = floorDivBig(mid, big.NewInt(2))
	return bestX, mid, nil, true
}

func floorDivBig(a, b *big.Int) *big.Int {
	q, m := new(big.Int).QuoRem(a, b, new(big.Int))
	if m.Sign() != 0 && (m.Sign() < 0) != (b.Sign() < 0) {
		q.Sub(q, big.NewInt(1))
	}
	return q
}

func ceilDivBig(a, b *big.Int) *big.Int {
	return new(big.Int).Neg(floorDivBig(new(big.Int).Neg(a), b))
}

// emitTree turns a derived contradiction into cut nodes over base.
func emitTree(base []*irow, contra *irow) *ptree {
	inBase := make(map[*irow]bool, len(base))
	for _, r := range base {
		inBase[r] = true
	}
	var order []*irow
	done := map[*irow]bool{}
	var visit func(r *irow)
	visit = func(r *irow) {
		if inBase[r] || done[r] {
			return
		}
		for _, p := range r.from {
			visit(p.row)
		}
		done[r] = true
		order = append(order, r)
	}
	visit(contra)
	node := &ptree{kind: nodeFarkas, pairs: []ipar{{contra, 1}}}
	for i := len(order) - 1; i >= 0; i-- {
		r := order[i]
		node = &ptree{kind: nodeCut, pairs: r.from, row: r, kids: []*ptree{node}}
	}
	return node
}

// --- Encoding. ---

// encodeTree renders t as the certificate tree refuting the case s.
func encodeTree(t *ptree, s rstate) (any, error) {
	switch t.kind {
	case nodeFarkas:
		pairs, err := encodePairs(t.pairs, s.rows)
		if err != nil {
			return nil, err
		}
		return []any{uint64(0), pairs}, nil
	case nodeCut:
		pairs, err := encodePairs(t.pairs, s.rows)
		if err != nil {
			return nil, err
		}
		kid, err := encodeTree(t.kids[0], s.withRow(t.row))
		if err != nil {
			return nil, err
		}
		return []any{uint64(1), pairs, kid}, nil
	case nodeSplit:
		a, err := encodeTree(t.kids[0], s.withRow(t.row))
		if err != nil {
			return nil, err
		}
		b, err := encodeTree(t.kids[1], s.withRow(t.alt))
		if err != nil {
			return nil, err
		}
		return []any{uint64(2), t.split.String(), a, b}, nil
	case nodeCase:
		d := slices.IndexFunc(s.pend, func(e *pending) bool { return e.key() == t.pend })
		if d < 0 {
			return nil, errors.New("core: internal error: a case split on a disjunction the case does not have")
		}
		kids := make([]any, len(t.kids))
		for j, k := range t.kids {
			c, err := s.caseOf(d, j)
			if err != nil {
				return nil, err
			}
			if kids[j], err = encodeTree(k, c); err != nil {
				return nil, err
			}
		}
		return []any{uint64(3), uint64(d), kids}, nil
	}
	return nil, errors.New("core: internal error: unknown refutation node")
}

func encodePairs(pairs []ipar, rows []*irow) ([]any, error) {
	index := make(map[string]int, len(rows))
	for i := len(rows) - 1; i >= 0; i-- {
		index[rows[i].key()] = i
	}
	out := make([]any, len(pairs))
	for i, p := range pairs {
		j, ok := index[p.row.key()]
		if !ok {
			return nil, errors.New("core: internal error: a refutation row the case does not have")
		}
		out[i] = []any{uint64(j), p.w}
	}
	return out, nil
}

// --- Proof search. ---

// refutation is the list of formulas a proof of goal under hyps refutes:
// the hypotheses and the negated goal, then the ranges of the Float
// ordinals they mention (floats.go).
func refutation(goal string, hyps []string) ([]*Formula, error) {
	out := make([]*Formula, 0, len(hyps)+1)
	floats := strings.Contains(goal, floatOrd+"(")
	for _, h := range hyps {
		f, err := decodeFormula(h)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
		floats = floats || strings.Contains(h, floatOrd+"(")
	}
	g, err := decodeFormula(goal)
	if err != nil {
		return nil, err
	}
	out = append(out, negateFormula(g))
	if floats {
		out = append(out, floatFacts(out)...)
	}
	return out, nil
}

// proof is the content of a certificate.
type proof struct {
	steps, cong, lemmas []any
	tree                any
}

// attemptCfg selects what one attempt adds to the ground facts.
type attemptCfg struct {
	lemmas, expand bool
	// relational adds product lemmas over the case's linear rows that
	// bound a factor by other atoms (productLemmas).
	relational bool
	// extra are instantiation terms of universals (by key) beyond
	// E-matching's (cegis).
	extra map[string][]*LinExpr
}

// proveFormula produces a certificate payload for goal under hyps.
func proveFormula(goal string, hyps []string, opts proveOpts) ([]byte, error) {
	problem, err := refutation(goal, hyps)
	if err != nil {
		return nil, err
	}
	q := &search{mode: opts.mode, budget: opts.budget}
	p, err := q.prove(problem)
	if err != nil {
		return nil, err
	}
	return cbor.Encode(map[string]any{
		"version": uint64(certVersion), "goal": goal, "hyps": append([]string{}, hyps...),
		"steps": p.steps, "cong": p.cong, "lemmas": p.lemmas, "tree": p.tree,
	}), nil
}

// prove refutes problem, under theory combination (decideFull), adding
// product lemmas and literal expansions as each fails, then
// counterexample-guided instances (decideCEGIS), and last product lemmas
// over the linear rows that bound a factor by other atoms.
func (q *search) prove(problem []*Formula) (*proof, error) {
	cfg := attemptCfg{}
	p, err := q.attempt(problem, cfg)
	if err == nil || q.mode < decideFull {
		return p, err
	}
	for _, next := range []attemptCfg{{lemmas: true}, {lemmas: true, expand: true}} {
		if errors.Is(err, errBudget) {
			return nil, err
		}
		if next.expand && !q.literal || !next.expand && !groundHasMonomial(q.ground) {
			continue
		}
		cfg = next
		if p, err = q.attempt(problem, cfg); err == nil {
			return p, nil
		}
	}
	if q.mode == decideCEGIS && !errors.Is(err, errBudget) {
		if p, err = q.cegis(problem, cfg, err); err == nil {
			return p, nil
		}
	}
	if errors.Is(err, errBudget) || !groundHasMonomial(q.ground) {
		return nil, err
	}
	if p, rerr := q.attempt(problem, attemptCfg{lemmas: true, relational: true}); rerr == nil {
		return p, nil
	}
	return nil, err
}

// attempt grounds the problem and refutes it. The congruences theory
// combination adds join the ground facts in the certificate, so the
// refutation trees are encoded against the case the kernel builds from
// both.
func (q *search) attempt(problem []*Formula, cfg attemptCfg) (*proof, error) {
	q.nodes, q.satRows = 0, nil
	q.cong, q.congSeen, q.congActive = nil, map[string]bool{}, map[string]bool{}
	ground, steps, err := q.groundProblem(problem, cfg)
	if err != nil {
		return nil, err
	}
	base, err := stateOf(ground)
	if err != nil {
		return nil, err
	}
	var lemmas []productLemma
	if cfg.lemmas {
		if lemmas, base, err = q.productLemmas(ground, base, cfg.relational); err != nil {
			return nil, err
		}
	}
	q.combine = q.mode >= decideFull
	t, err := q.refute(base)
	q.combine = false
	if err != nil {
		return nil, err
	}
	facts := slices.Clip(ground)
	cong := make([]any, len(q.cong))
	for i, pr := range q.cong {
		f, err := congruence(pr[0], pr[1])
		if err != nil {
			return nil, err
		}
		facts = append(facts, f)
		cong[i] = []any{pr[0], pr[1]}
	}
	if base, err = stateOf(facts); err != nil {
		return nil, err
	}
	encoded, state, err := encodeLemmas(lemmas, base)
	if err != nil {
		return nil, err
	}
	tree, err := encodeTree(t, state)
	if err != nil {
		return nil, err
	}
	return &proof{steps: steps, cong: cong, lemmas: encoded, tree: tree}, nil
}

// groundProblem eliminates the problem's quantifiers, re-matching the
// universals against the applications the previous round produced.
func (q *search) groundProblem(problem []*Formula, cfg attemptCfg) ([]*Formula, []any, error) {
	if !slices.ContainsFunc(problem, hasQuantifier) {
		q.ground, q.universals = problem, nil
		return problem, []any{}, nil
	}
	pool := groundApps(problem)
	parsed := appArgs{}
	var out []*Formula
	var src *proverSteps
	for range groundRounds {
		src = &proverSteps{q: q, pool: pool, parsed: parsed, cfg: cfg, steps: []any{}}
		g := &grounder{src: src}
		var err error
		if out, err = g.ground(problem); err != nil {
			return nil, nil, err
		}
		next := groundApps(out)
		if q.mode < decideFull || len(src.universals) == 0 || slices.Equal(next, pool) {
			break
		}
		pool = next
	}
	q.ground, q.universals = out, src.universals
	return out, src.steps, nil
}

// proverSteps chooses the quantifier steps of a search.
type proverSteps struct {
	q          *search
	pool       []string
	parsed     appArgs
	cfg        attemptCfg
	steps      []any
	universals []*Formula
}

func (p *proverSteps) exists(e *Formula) (bool, error) {
	_, _, literal := literalRange(e)
	p.q.literal = p.q.literal || literal
	expand := p.cfg.expand && literal
	if expand {
		p.steps = append(p.steps, uint64(1))
	} else {
		p.steps = append(p.steps, uint64(0))
	}
	return expand, nil
}

func (p *proverSteps) forall(u *Formula) ([]*LinExpr, error) {
	p.q.universal = true
	p.universals = append(p.universals, u)
	var ts []*LinExpr
	if p.q.mode >= decideFull {
		if lo, hi, ok := literalRange(u); ok {
			for v := lo; v <= hi; v++ {
				ts = append(ts, linConstant(v))
			}
		} else {
			ts = triggerTerms(u, p.pool, p.parsed)
		}
		if extra := p.cfg.extra[formulaKey(u)]; len(extra) > 0 {
			seen := make(map[string]bool, len(ts))
			for _, t := range ts {
				seen[t.String()] = true
			}
			for _, t := range extra {
				if !seen[t.String()] {
					ts = append(ts, t)
				}
			}
		}
	}
	texts := make([]any, len(ts))
	for i, t := range ts {
		texts[i] = t.String()
	}
	p.steps = append(p.steps, texts)
	return ts, nil
}

// --- Nonlinear lemmas. ---

func groundHasMonomial(fs []*Formula) bool {
	return len(groundMonomials(fs)) > 0
}

// groundMonomials are the degree-2 monomials of fs, by key.
func groundMonomials(fs []*Formula) map[string][2]string {
	monos := map[string][2]string{}
	var walk func(f *Formula)
	walk = func(f *Formula) {
		for _, l := range []*LinExpr{f.Left, f.Right} {
			if l == nil {
				continue
			}
			for k, c := range l.Coeff {
				if fs := monomialFactors(k); c != 0 && len(fs) == 2 {
					monos[k] = [2]string{fs[0], fs[1]}
				}
			}
		}
		for _, a := range f.Args {
			walk(a)
		}
	}
	for _, f := range fs {
		walk(f)
	}
	return monos
}

// productLemma is a product fact u·v ≥ 0 with the refutations tu and tv
// of the ground facts with u < 0 and with v < 0; v is nil for u·u ≥ 0,
// which needs neither.
type productLemma struct {
	u, v   *LinExpr
	tu, tv *ptree
	fact   *Formula
}

// productLemmas instantiates product facts for the degree-2 monomials of
// the ground facts: (x − l)(y − m) ≥ 0 and its upper-bound variants for
// bounds l, m of the factors the facts prove, and x·x ≥ 0. It returns the
// lemmas and the case extended by their facts.
func (q *search) productLemmas(ground []*Formula, base rstate, relational bool) ([]productLemma, rstate, error) {
	monos := groundMonomials(ground)
	if len(monos) == 0 {
		return nil, base, nil
	}
	consts := map[int64]bool{0: true, 1: true, -1: true}
	for _, f := range ground {
		collectConstants(f, consts)
	}
	candidates := make([]int64, 0, len(consts))
	for c := range consts {
		candidates = append(candidates, c)
	}
	slices.Sort(candidates)
	probes := 0
	var failure error
	bound := func(x string, lower bool) (*LinExpr, *ptree, bool) {
		// The tightest candidate bound the facts prove.
		order := slices.Clone(candidates)
		if lower {
			slices.Reverse(order)
		}
		for _, c := range order {
			if probes++; probes > maxLemmaProbes || failure != nil {
				return nil, nil, false
			}
			u := linAtom(x) // x − c ≥ 0, or c − x ≥ 0
			if lower {
				if c == math.MinInt64 {
					continue
				}
				u.Const = -c
			} else if negateLin(u) == nil {
				u.Const = c
			} else {
				continue
			}
			s, err := base.assume(atomF(u, CompLt, &LinExpr{}))
			if err != nil {
				continue
			}
			t, err := q.refute(s)
			if errors.Is(err, errBudget) {
				failure = err
				return nil, nil, false
			}
			if err != nil {
				continue
			}
			return u, t, true
		}
		return nil, nil, false
	}
	keys := make([]string, 0, len(monos))
	for k := range monos {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var lemmas []productLemma
	add := func(u *LinExpr, tu *ptree, v *LinExpr, tv *ptree) {
		var p *LinExpr
		var err error
		if v == nil {
			p, err = mulLin(u, u)
		} else {
			p, err = mulLin(u, v)
		}
		if err != nil {
			return
		}
		lemmas = append(lemmas, productLemma{u: u, v: v, tu: tu, tv: tv, fact: atomF(p, CompGe, &LinExpr{})})
	}
	type b struct {
		l *LinExpr
		t *ptree
	}
	// bounding are the nonnegative linear rows of the case that bound x
	// by other atoms (x < n as n − x − 1 ≥ 0), each refuted below 0 by
	// the row itself: a product with a bound of the other factor bounds
	// the monomial by monomials of the bound (row·n ≤ n·n − n).
	bounding := func(x string) []b {
		var out []b
		for _, r := range base.rows {
			if len(out) == maxRelationalBounds {
				break
			}
			c, ok := r.coef[x]
			if !ok || len(r.coef) < 2 || c.CmpAbs(big.NewInt(1)) != 0 || !r.c.IsInt64() {
				continue
			}
			u := &LinExpr{Coeff: map[string]int64{}, Const: -r.c.Int64()}
			fits := true
			for k, v := range r.coef {
				if !v.IsInt64() || v.Int64() == math.MinInt64 || len(monomialFactors(k)) != 1 {
					fits = false
					break
				}
				u.Coeff[k] = -v.Int64()
			}
			if !fits || u.Const == math.MinInt64 {
				continue
			}
			if probes++; probes > maxLemmaProbes {
				break
			}
			s, err := base.assume(atomF(u, CompLt, &LinExpr{}))
			if err != nil {
				continue
			}
			t, err := q.refute(s)
			if errors.Is(err, errBudget) {
				failure = err
				break
			}
			if err == nil {
				out = append(out, b{u, t})
			}
		}
		return out
	}
	for _, k := range keys {
		fs := monos[k]
		if fs[0] == fs[1] {
			add(linAtom(fs[0]), nil, nil, nil)
		}
		var xs, ys []b
		for _, lower := range []bool{true, false} {
			if u, t, ok := bound(fs[0], lower); ok {
				xs = append(xs, b{u, t})
			}
			if fs[1] != fs[0] {
				if v, t, ok := bound(fs[1], lower); ok {
					ys = append(ys, b{v, t})
				}
			}
		}
		if fs[0] == fs[1] {
			ys = xs
		}
		for _, x := range xs {
			for _, y := range ys {
				add(x.l, x.t, y.l, y.t)
			}
		}
		if relational && fs[0] != fs[1] {
			for _, x := range bounding(fs[0]) {
				for _, y := range ys {
					add(x.l, x.t, y.l, y.t)
				}
			}
			for _, y := range bounding(fs[1]) {
				for _, x := range xs {
					add(x.l, x.t, y.l, y.t)
				}
			}
		}
	}
	if failure != nil {
		return nil, base, failure
	}
	var err error
	for _, l := range lemmas {
		if base, err = base.assume(l.fact); err != nil {
			return nil, base, err
		}
	}
	return lemmas, base, nil
}

// encodeLemmas renders the lemmas against the ground case base the kernel
// replays them on and returns the case extended by their facts.
func encodeLemmas(lemmas []productLemma, base rstate) ([]any, rstate, error) {
	out := make([]any, len(lemmas))
	state := base
	for i, l := range lemmas {
		vText, pu, pv := "", any([]any{}), any([]any{})
		if l.v != nil {
			vText = l.v.String()
			for j, x := range []struct {
				l *LinExpr
				t *ptree
				p *any
			}{{l.u, l.tu, &pu}, {l.v, l.tv, &pv}} {
				s, err := base.assume(atomF(x.l, CompLt, &LinExpr{}))
				if err != nil {
					return nil, base, err
				}
				if *x.p, err = encodeTree(x.t, s); err != nil {
					return nil, base, fmt.Errorf("core: lemma premise %d: %w", j, err)
				}
			}
		}
		out[i] = []any{l.u.String(), vText, pu, pv}
		var err error
		if state, err = state.assume(l.fact); err != nil {
			return nil, base, err
		}
	}
	return out, state, nil
}

func collectConstants(f *Formula, out map[int64]bool) {
	if f.Kind == FormAtom {
		for _, l := range []*LinExpr{f.Left, f.Right} {
			if l != nil && len(l.Coeff) <= 1 && len(out) < 16 {
				out[l.Const] = true
				if l.Const != math.MinInt64 {
					out[-l.Const] = true
				}
			}
		}
	}
	for _, a := range f.Args {
		collectConstants(a, out)
	}
}

// --- Counterexample-guided instantiation (cegis). ---

// cegis instantiates the universals at the terms a model of a satisfiable
// case violates, until the problem is refuted, no universal is violated
// (the model is a counterexample) or the rounds run out: model-based
// quantifier instantiation (Ge and de Moura, "Complete instantiation for
// quantified formulas in satisfiability modulo theories", CAV 2009).
func (q *search) cegis(problem []*Formula, cfg attemptCfg, err error) (*proof, error) {
	cfg.extra = map[string][]*LinExpr{}
	for range maxCEGISRounds {
		if errors.Is(err, errBudget) || q.satRows == nil {
			return nil, err
		}
		small, ok := smallRows(q.satRows)
		if !ok {
			return nil, err
		}
		model, ok := omegaModel(small)
		if !ok {
			return nil, err
		}
		if !q.instantiateAt(model, cfg.extra) {
			return nil, fmt.Errorf("core: counterexample: %s", formatModel(model))
		}
		var p *proof
		if p, err = q.attempt(problem, cfg); err == nil {
			return p, nil
		}
	}
	return nil, err
}

// instantiateAt adds, for each universal of the last grounding, the
// candidate terms whose instances the model does not satisfy: the ground
// arguments of applications, the variables, and the values of a small
// range in the model. It reports whether it added any.
func (q *search) instantiateAt(model map[string]int64, extra map[string][]*LinExpr) bool {
	var cands []*LinExpr
	seen := map[string]bool{}
	addCand := func(t *LinExpr) {
		if s := t.String(); !seen[s] {
			seen[s] = true
			cands = append(cands, t)
		}
	}
	parsed := appArgs{}
	for _, a := range groundApps(q.ground) {
		if _, args, ok := parsed.of(a); ok {
			for _, x := range args {
				addCand(x)
			}
		}
	}
	for _, k := range slices.Sorted(maps.Keys(model)) {
		if _, _, ok := splitApp(k); !ok && len(monomialFactors(k)) == 1 {
			addCand(linAtom(k))
		}
	}
	added := false
	for _, u := range q.universals {
		key := formulaKey(u)
		have := map[string]bool{}
		for _, t := range extra[key] {
			have[t.String()] = true
		}
		terms := slices.Clone(cands)
		if u.Left != nil && u.Right != nil {
			lo, okLo := evalLin(u.Left, model)
			hi, okHi := evalLin(u.Right, model)
			if okLo && okHi && hi-lo < maxQuantifierInstances {
				for v := lo; v <= hi; v++ {
					terms = append(terms, linConstant(v))
				}
			}
		}
		n := 0
		for _, t := range terms {
			if have[t.String()] {
				continue
			}
			inst, err := instance(u, t)
			if err != nil {
				continue
			}
			if v, known := evalFormula(inst, model); known && v {
				continue
			}
			have[t.String()] = true
			extra[key] = append(extra[key], t)
			added = true
			if n++; n == maxCEGISTerms {
				break
			}
		}
	}
	return added
}

// evalLin evaluates a polynomial in a model of its atoms.
func evalLin(l *LinExpr, model map[string]int64) (int64, bool) {
	v := l.Const
	for k, c := range l.Coeff {
		if c == 0 {
			continue
		}
		x, ok := model[k]
		if !ok {
			return 0, false
		}
		p, ok := mulInt(c, x)
		if !ok {
			return 0, false
		}
		if v, ok = addInt(v, p); !ok {
			return 0, false
		}
	}
	return v, true
}

// evalFormula evaluates a quantifier-free formula in a model, three-valued.
func evalFormula(f *Formula, model map[string]int64) (value, known bool) {
	switch f.Kind {
	case FormTrue:
		return true, true
	case FormFalse:
		return false, true
	case FormAtom:
		d, comp, err := atomDiff(f)
		if err != nil {
			return false, false
		}
		v, ok := evalLin(d, model)
		if !ok {
			return false, false
		}
		switch comp {
		case CompLe:
			return v <= 0, true
		case CompEq:
			return v == 0, true
		case CompNe:
			return v != 0, true
		}
	case FormAnd, FormOr:
		and := f.Kind == FormAnd
		all := true
		for _, a := range f.Args {
			v, k := evalFormula(a, model)
			if k && v != and {
				return !and, true
			}
			all = all && k
		}
		return and, all
	}
	return false, false
}

func formatModel(model map[string]int64) string {
	keys := slices.Sorted(maps.Keys(model))
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = k + " = " + formatInt(model[k])
	}
	return strings.Join(parts, ", ")
}

// omegaModel finds an integer point of satisfiable rows: each atom in
// turn is fixed at a value its projection allows and the Omega test keeps
// satisfiable.
func omegaModel(rows []*LinExpr) (map[string]int64, bool) {
	names := map[string]bool{}
	for _, r := range rows {
		for k := range r.Coeff {
			names[k] = true
		}
	}
	cur := slices.Clone(rows)
	model := map[string]int64{}
	for _, x := range slices.Sorted(maps.Keys(names)) {
		bigs := make([]*irow, len(cur))
		for i, r := range cur {
			bigs[i] = bigRow(r)
		}
		lo, hi, contra := projectBounds(bigs, x)
		if contra != nil {
			return nil, false
		}
		clamp := func(v *big.Int) (int64, bool) {
			if lo != nil && v.Cmp(lo) < 0 {
				v = lo
			}
			if hi != nil && v.Cmp(hi) > 0 {
				v = hi
			}
			return v.Int64(), v.IsInt64()
		}
		start, ok := clamp(new(big.Int))
		if !ok {
			return nil, false
		}
		found := false
		for i := range int64(2 * maxQuantifierInstances) {
			// start, start+1, start−1, start+2, …
			off := (i + 1) / 2
			if i%2 == 0 {
				off = -off
			}
			v, ok := addInt(start, off)
			if !ok || v == math.MinInt64 || lo != nil && big.NewInt(v).Cmp(lo) < 0 || hi != nil && big.NewInt(v).Cmp(hi) > 0 {
				continue
			}
			test := append(slices.Clip(cur),
				&LinExpr{Const: -v, Coeff: map[string]int64{x: 1}}, &LinExpr{Const: v, Coeff: map[string]int64{x: -1}})
			if sat, err := omegaSatisfiable(test); err == nil && sat {
				cur, model[x], found = test, v, true
				break
			}
		}
		if !found {
			return nil, false
		}
	}
	return model, true
}

// --- Replay. ---

// replayCertificate re-checks a version-4 payload: it must prove exactly
// goal from exactly hyps. The kernel derives the refuted formulas, grounds
// them by the certificate's quantifier steps, builds every congruence and
// lemma fact itself and replays the refutation.
func replayCertificate(payload []byte, goal string, hyps []string) error {
	v, err := cbor.Decode(payload)
	if err != nil {
		return fmt.Errorf("core: certificate payload: %w", err)
	}
	m, ok := v.(map[string]any)
	if !ok {
		return errors.New("core: certificate payload is not a map")
	}
	if ver, _ := m["version"].(uint64); ver != certVersion {
		return errors.New("core: unsupported certificate proof version")
	}
	if g, _ := m["goal"].(string); g != goal {
		return fmt.Errorf("core: certificate proves %q, not %q", g, goal)
	}
	embedded, err := textList(m["hyps"])
	if err != nil {
		return err
	}
	if !slices.Equal(embedded, hyps) {
		return errors.New("core: certificate hypotheses differ from the obligation's")
	}
	problem, err := refutation(goal, hyps)
	if err != nil {
		return err
	}
	steps, ok := m["steps"].([]any)
	if !ok {
		return errors.New("core: certificate quantifier steps are malformed")
	}
	src := &certSteps{steps: steps}
	ground, err := (&grounder{src: src}).ground(problem)
	if err != nil {
		return err
	}
	if src.next != len(steps) {
		return errors.New("core: certificate has quantifier steps no quantifier takes")
	}
	facts := slices.Clip(ground)
	cong, ok := m["cong"].([]any)
	if !ok || len(cong) > maxCongruences {
		return errors.New("core: certificate congruences are malformed")
	}
	for _, c := range cong {
		pair, err := textList(c)
		if err != nil || len(pair) != 2 {
			return errors.New("core: a congruence names two applications")
		}
		f, err := congruence(pair[0], pair[1])
		if err != nil {
			return err
		}
		facts = append(facts, f)
	}
	base, err := stateOf(facts)
	if err != nil {
		return err
	}
	budget := maxTreeNodes * 4
	lemmas, ok := m["lemmas"].([]any)
	if !ok {
		return errors.New("core: certificate lemmas are malformed")
	}
	state := base
	for _, l := range lemmas {
		fact, err := replayLemma(l, base, &budget)
		if err != nil {
			return err
		}
		if state, err = state.assume(fact); err != nil {
			return err
		}
	}
	return replayTree(m["tree"], state, &budget)
}

// certificateHyps reads the hypotheses a certificate payload assumes.
func certificateHyps(payload []byte) ([]string, error) {
	v, err := cbor.Decode(payload)
	if err != nil {
		return nil, fmt.Errorf("core: certificate payload: %w", err)
	}
	m, ok := v.(map[string]any)
	if !ok {
		return nil, errors.New("core: certificate payload is not a map")
	}
	return textList(m["hyps"])
}

func textList(v any) ([]string, error) {
	items, ok := v.([]any)
	if !ok {
		return nil, errors.New("core: certificate list is malformed")
	}
	out := make([]string, len(items))
	for i, it := range items {
		s, ok := it.(string)
		if !ok {
			return nil, errors.New("core: certificate text is malformed")
		}
		out[i] = s
	}
	return out, nil
}

// replayLemma checks a product lemma against the ground case base and
// returns its fact.
func replayLemma(l any, base rstate, budget *int) (*Formula, error) {
	parts, ok := l.([]any)
	if !ok || len(parts) != 4 {
		return nil, errors.New("core: malformed lemma")
	}
	uText, ok1 := parts[0].(string)
	vText, ok2 := parts[1].(string)
	if !ok1 || !ok2 {
		return nil, errors.New("core: malformed lemma")
	}
	u, err := certTerm(uText)
	if err != nil {
		return nil, err
	}
	var p *LinExpr
	if vText == "" {
		if p, err = mulLin(u, u); err != nil {
			return nil, err
		}
	} else {
		v, err := certTerm(vText)
		if err != nil {
			return nil, err
		}
		for i, x := range []*LinExpr{u, v} {
			s, err := base.assume(atomF(x, CompLt, &LinExpr{}))
			if err != nil {
				return nil, err
			}
			if err := replayTree(parts[2+i], s, budget); err != nil {
				return nil, fmt.Errorf("core: lemma premise %s ≥ 0: %w", x, err)
			}
		}
		if p, err = mulLin(u, v); err != nil {
			return nil, err
		}
	}
	return atomF(p, CompGe, &LinExpr{}), nil
}

// replayTree checks that the tree v refutes the case s.
func replayTree(v any, s rstate, budget *int) error {
	if *budget--; *budget < 0 {
		return errors.New("core: refutation tree too large")
	}
	node, ok := v.([]any)
	if !ok || len(node) == 0 {
		return errors.New("core: malformed refutation node")
	}
	kind, _ := node[0].(uint64)
	switch {
	case kind == 0 && len(node) == 2:
		sum, err := combination(node[1], s.rows)
		if err != nil {
			return err
		}
		if !sum.contradiction() {
			return errors.New("core: refutation does not derive a contradiction")
		}
		return nil
	case kind == 1 && len(node) == 3:
		sum, err := combination(node[1], s.rows)
		if err != nil {
			return err
		}
		sum.c = tighten(sum.coef, sum.c)
		return replayTree(node[2], s.withRow(sum), budget)
	case kind == 2 && len(node) == 4:
		text, ok := node[1].(string)
		if !ok {
			return errors.New("core: malformed split")
		}
		e, err := certTerm(text)
		if err != nil {
			return err
		}
		le := bigRow(e)
		ge := bigRow(e)
		for k, x := range ge.coef {
			ge.coef[k] = new(big.Int).Neg(x)
		}
		ge.c = new(big.Int).Sub(big.NewInt(1), le.c)
		if err := replayTree(node[2], s.withRow(le), budget); err != nil {
			return err
		}
		return replayTree(node[3], s.withRow(ge), budget)
	case kind == 3 && len(node) == 3:
		d, ok := node[1].(uint64)
		if !ok || d >= uint64(len(s.pend)) {
			return errors.New("core: case split on a disjunction the case does not have")
		}
		kids, ok := node[2].([]any)
		if !ok || len(kids) != len(s.pend[d].alts) {
			return errors.New("core: a case split refutes every disjunct")
		}
		for j, k := range kids {
			c, err := s.caseOf(int(d), j)
			if err != nil {
				return err
			}
			if err := replayTree(k, c, budget); err != nil {
				return err
			}
		}
		return nil
	}
	return errors.New("core: unknown refutation node")
}

// combination evaluates Σ λ·row_i for positive multipliers.
func combination(v any, rows []*irow) (*irow, error) {
	pairs, ok := v.([]any)
	if !ok || len(pairs) == 0 {
		return nil, errors.New("core: malformed multipliers")
	}
	sum := &irow{coef: map[string]*big.Int{}, c: new(big.Int)}
	for _, p := range pairs {
		pair, ok := p.([]any)
		if !ok || len(pair) != 2 {
			return nil, errors.New("core: malformed multiplier")
		}
		i, ok := pair[0].(uint64)
		if !ok || i >= uint64(len(rows)) {
			return nil, errors.New("core: refutation multiplier out of range")
		}
		var w *big.Int
		switch x := pair[1].(type) {
		case uint64:
			w = new(big.Int).SetUint64(x)
		case int64:
			w = big.NewInt(x)
		}
		if w == nil || w.Sign() <= 0 {
			return nil, errors.New("core: refutation multiplier out of range")
		}
		r := rows[i]
		for k, x := range r.coef {
			s := new(big.Int).Mul(x, w)
			if cur, ok := sum.coef[k]; ok {
				s.Add(s, cur)
			}
			if s.Sign() == 0 {
				delete(sum.coef, k)
			} else {
				sum.coef[k] = s
			}
		}
		sum.c.Add(sum.c, new(big.Int).Mul(r.c, w))
	}
	return sum, nil
}

// --- Entry points. ---

// proves decides an internal rewrite or representation query: a proof is
// searched and replayed, never assumed. The answer is a deterministic
// function of the query, which this process computed itself, so it is
// remembered for the process: the kernel's replays of simp steps (which
// decide atoms under their context) re-ask the same queries every time a
// module is re-checked.
func proves(goal string, hyps []string) bool {
	_, ok := provedPayload(goal, hyps)
	return ok
}

// provedPayload is proves with the replayed certificate payload of the
// proof, which certification records (certify_admission.go).
func provedPayload(goal string, hyps []string) ([]byte, bool) {
	key := queryKey(goal, hyps)
	if v, ok := decided.Load(key); ok {
		p := v.([]byte)
		return p, p != nil
	}
	payload, err := proveFormula(goal, hyps, proveOpts{mode: decideFull})
	if err != nil || replayCertificate(payload, goal, hyps) != nil {
		payload = nil
	}
	decided.Store(key, payload)
	return payload, payload != nil
}

// decided remembers the answers of proves in this process: the replayed
// payload of a proof, nil where there is none.
var decided sync.Map // queryKey → []byte

func queryKey(goal string, hyps []string) hash.Hash {
	key := binary.AppendUvarint(nil, uint64(len(goal)))
	key = append(key, goal...)
	for _, h := range hyps {
		key = binary.AppendUvarint(key, uint64(len(h)))
		key = append(key, h...)
	}
	return hash.Bytes(key)
}

// certify proves goal under hyps by the automatic procedure (certifyWith).
func certify(goal string, hyps, ints []string, source hash.Hash) (*Certificate, []string, error) {
	return certifyWith(goal, hyps, ints, source, proveOpts{mode: decideFull})
}

// certifyWith proves goal under hyps and, failing that, under hyps and
// the Int range facts of the atoms in ints; it returns the replayed
// certificate and the hypotheses it was proved under.
func certifyWith(goal string, hyps, ints []string, source hash.Hash, opts proveOpts) (*Certificate, []string, error) {
	payload, err := proveFormula(goal, hyps, opts)
	used := hyps
	if err != nil && len(ints) != 0 && !errors.Is(err, errBudget) {
		withRange := append(slices.Clone(hyps), rangeFacts(ints)...)
		if p, err2 := proveFormula(goal, withRange, opts); err2 == nil {
			payload, used, err = p, withRange, nil
		}
	}
	if err != nil {
		return nil, nil, err
	}
	if err := replayCertificate(payload, goal, used); err != nil {
		return nil, nil, fmt.Errorf("core: certificate does not replay: %w", err)
	}
	return newCertificate(goal, used, payload, source), used, nil
}

func newCertificate(goal string, hyps []string, payload []byte, source hash.Hash) *Certificate {
	env := cbor.Encode(map[string]any{"goal": goal, "hyps": append([]string{}, hyps...)})
	return &Certificate{
		Version: 1, Source: source, Goal: hash.Bytes([]byte(goal)),
		Solver: certSolver, Proof: payload, Checker: certChecker,
		EnvDigest: hash.Bytes(env),
	}
}

// renamed is the certificate with the declarations its propositions and
// terms name renamed (renameProof: an import qualifies the names of the
// module it imports), its goal and environment digests recomputed. The
// payload names atoms by their text, so it is restated in the names of
// the proof that records it; the rest (rows, multipliers, case indices) is
// structural and unchanged. Renaming adds no trust: the kernel replays the
// renamed certificate against the goal and hypotheses it derives from the
// renamed declaration. A payload that does not decode is kept as it is,
// for the replay to reject.
func (c *Certificate) renamed(ren map[string]string, bound map[string]bool) *Certificate {
	v, err := cbor.Decode(c.Proof)
	if err != nil {
		return c
	}
	m, ok := v.(map[string]any)
	if !ok {
		return c
	}
	term := func(x any) any {
		s, ok := x.(string)
		if !ok || s == "" {
			return x
		}
		l, err := parseLinText(s)
		if err != nil {
			return x
		}
		return renameLin(l, ren, bound).String()
	}
	terms := func(x any) any {
		items, ok := x.([]any)
		if !ok {
			return x
		}
		out := make([]any, len(items))
		for i, it := range items {
			out[i] = term(it)
		}
		return out
	}
	var tree func(x any) any
	tree = func(x any) any {
		node, ok := x.([]any)
		if !ok || len(node) == 0 {
			return x
		}
		out := slices.Clone(node)
		kind, _ := node[0].(uint64)
		switch {
		case kind == 1 && len(node) == 3:
			out[2] = tree(node[2])
		case kind == 2 && len(node) == 4:
			out[1], out[2], out[3] = term(node[1]), tree(node[2]), tree(node[3])
		case kind == 3 && len(node) == 3:
			if kids, ok := node[2].([]any); ok {
				nk := make([]any, len(kids))
				for i, k := range kids {
					nk[i] = tree(k)
				}
				out[2] = nk
			}
		}
		return out
	}
	// Every term of the payload is built from the atoms of its goal and
	// hypotheses: when renaming leaves those as they are, it leaves the
	// certificate as it is.
	old, _ := m["goal"].(string)
	goal := renameText(old, ren, bound)
	same := goal == old
	hyps, err := textList(m["hyps"])
	if err != nil {
		return c
	}
	for i, h := range hyps {
		hyps[i] = renameText(h, ren, bound)
		same = same && hyps[i] == h
	}
	if same {
		return c
	}
	out := maps.Clone(m)
	out["goal"], out["hyps"] = goal, hyps
	if steps, ok := m["steps"].([]any); ok {
		ns := make([]any, len(steps))
		for i, s := range steps {
			ns[i] = terms(s)
		}
		out["steps"] = ns
	}
	if cong, ok := m["cong"].([]any); ok {
		nc := make([]any, len(cong))
		for i, pair := range cong {
			nc[i] = terms(pair)
		}
		out["cong"] = nc
	}
	if lemmas, ok := m["lemmas"].([]any); ok {
		nl := make([]any, len(lemmas))
		for i, l := range lemmas {
			parts, ok := l.([]any)
			if !ok || len(parts) != 4 {
				nl[i] = l
				continue
			}
			nl[i] = []any{term(parts[0]), term(parts[1]), tree(parts[2]), tree(parts[3])}
		}
		out["lemmas"] = nl
	}
	out["tree"] = tree(m["tree"])
	r := *c
	r.Proof = cbor.Encode(out)
	r.Goal = hash.Bytes([]byte(goal))
	r.EnvDigest = hash.Bytes(cbor.Encode(map[string]any{"goal": goal, "hyps": hyps}))
	return &r
}

// verifyCertificate re-checks a certificate record against the goal and
// hypotheses the kernel derived.
func verifyCertificate(c *Certificate, goal string, hyps []string) error {
	if c == nil {
		return errors.New("core: missing certificate")
	}
	cc := c.Cert()
	if err := cc.Verify(hash.Bytes([]byte(goal))); err != nil {
		return err
	}
	env := cbor.Encode(map[string]any{"goal": goal, "hyps": append([]string{}, hyps...)})
	if c.EnvDigest != hash.Bytes(env) {
		return errors.New("core: certificate environment digest does not match its hypotheses")
	}
	return replayCertificate(c.Proof, goal, hyps)
}
