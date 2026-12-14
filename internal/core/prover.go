package core

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"slices"
	"sort"
	"strings"

	"hilang/internal/cbor"
	"hilang/internal/hash"
	"hilang/internal/presburger"
)

// Arithmetic certificates (version 3).
//
// A goal φ under hypotheses H is proved by refuting H ∧ L ∧ ¬φ, where L are
// nonlinear lemma instances, case by case over the disjunctive normal form.
// Each case is a conjunction of rows r ≡ Σ cᵢ·aᵢ + c ≤ 0 over atoms, and
// is refuted by a tree the kernel replays in exact (big integer)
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
//
// Cuts and splits make the refutations integer-complete for the problems
// the Omega test decides (internal/presburger), which the prover consults
// to stop early on a satisfiable case; the Omega test itself is never
// trusted. A lemma [u, v, U, V] contributes u·v ≥ 0 (polynomial product)
// once the trees U and V refute H ∧ u < 0 and H ∧ v < 0; with v empty it is
// the square u·u ≥ 0 and needs no premise. These are the McCormick and
// sign facts about products of bounded quantities.

const (
	certVersion    = 3
	certSolver     = "hilang-omega-v3"
	certChecker    = "hilang-kernel-v3"
	maxTreeNodes   = 1 << 14
	maxSplitDepth  = 24
	intRowBudget   = 2048
	maxLemmaProbes = 64
)

// errNotValid reports a goal the Omega test refutes: some integer point
// satisfies the hypotheses and violates the goal.
var errNotValid = errors.New("core: the goal is false for some integers satisfying the hypotheses")

// refutationCases splits hyps ∧ ¬goal into conjunctions of rows (≤ 0); a
// proof refutes every case.
func refutationCases(goal string, hyps []string) ([][]*irow, error) {
	goalFormula, err := decodeFormula(goal)
	if err != nil {
		return nil, err
	}
	premise := &Formula{Kind: FormAnd, Args: make([]*Formula, 0, len(hyps)+1)}
	for _, a := range hyps {
		f, err := decodeFormula(a)
		if err != nil {
			return nil, err
		}
		premise.Args = append(premise.Args, f)
	}
	premise.Args = append(premise.Args, negateFormula(goalFormula))
	var inlinePlan [16]dnfNode
	plan, err := dnfPlan(inlinePlan[:0]).add(premise)
	if err != nil {
		return nil, err
	}
	count := int(plan[0].cases)
	cases := make([][]*irow, 0, count)
	var inlineAtoms [16]int
	atoms := inlineAtoms[:0]
	for k := range count {
		atoms = plan.branch(atoms[:0], 0, k)
		if cases, err = plan.appendCases(cases, atoms); err != nil {
			return nil, err
		}
	}
	return cases, nil
}

// proveFormula produces a version-3 certificate payload for goal under
// hyps.
func proveFormula(goal string, hyps []string) ([]byte, error) {
	trees, err := proveCases(goal, hyps)
	var lemmas []any
	if err != nil {
		// The Omega test treats a monomial as an independent variable,
		// so a satisfiable relaxation does not refute nonlinear goals.
		var facts []string
		lemmas, facts = nonlinearLemmas(goal, hyps)
		if len(lemmas) != 0 {
			if t, err2 := proveCases(goal, append(slices.Clone(hyps), facts...)); err2 == nil {
				trees, err = t, nil
			}
		}
	}
	if err != nil {
		return nil, err
	}
	if lemmas == nil {
		lemmas = []any{}
	}
	return cbor.Encode(map[string]any{
		"version": uint64(certVersion), "goal": goal, "hyps": append([]string{}, hyps...),
		"lemmas": lemmas, "cases": trees,
	}), nil
}

// proveCases refutes each case of hyps ∧ ¬goal.
func proveCases(goal string, hyps []string) ([]any, error) {
	cases, err := refutationCases(goal, hyps)
	if err != nil {
		return nil, err
	}
	trees := make([]any, 0, len(cases))
	for _, rows := range cases {
		t, err := refuteCase(rows)
		if err != nil {
			return nil, err
		}
		trees = append(trees, t)
	}
	return trees, nil
}

// refuteCase finds a refutation tree for one conjunction of rows: the
// fixed-width Fourier–Motzkin elimination when the rows fit in int64,
// else (or when it fails) the exact integer search.
func refuteCase(rows []*irow) (any, error) {
	if small, ok := smallRows(rows); ok {
		work := fmWorkspaces.Get().(*fmWorkspace)
		witness, err := work.refute(small, refinementRowBudget)
		if err == nil {
			pairs := make([]any, len(witness))
			for i, t := range witness {
				pairs[i] = []any{uint64(t.index), t.weight}
			}
			work.release()
			return []any{uint64(0), pairs}, nil
		}
		work.release()
		if !hasMonomial(small) {
			if sat, err := omegaSatisfiable(small); err == nil && sat {
				return nil, errNotValid
			}
		}
	}
	s := &isearch{budget: maxTreeNodes}
	t, ok := s.node(rows, maxSplitDepth)
	if !ok {
		return nil, errors.New("core: no integer refutation within the search budget")
	}
	return t, nil
}

// smallRows converts rows whose numbers fit in int64.
func smallRows(rows []*irow) ([]*LinExpr, bool) {
	out := make([]*LinExpr, len(rows))
	for i, r := range rows {
		if !r.c.IsInt64() {
			return nil, false
		}
		l := &LinExpr{Const: r.c.Int64(), Coeff: make(map[string]int64, len(r.coef))}
		for k, v := range r.coef {
			if !v.IsInt64() {
				return nil, false
			}
			l.Coeff[k] = v.Int64()
		}
		out[i] = l
	}
	return out, true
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

// --- Integer search: Fourier–Motzkin with cuts, and splits. ---

type irow struct {
	coef map[string]*big.Int
	c    *big.Int
	from []ipar // the cut's combination; nil for a row of the node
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

func (r *irow) key() string {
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
	return b.String()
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

type isearch struct{ budget int }

// node refutes base (whose rows are the tree's current rows, in order).
func (s *isearch) node(base []*irow, depth int) (any, bool) {
	if s.budget--; s.budget < 0 {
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
	if !ok {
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
	if !mid.IsInt64() {
		return nil, false
	}
	e := &LinExpr{Const: -mid.Int64(), Coeff: map[string]int64{x: 1}}
	if mid.Int64() == math.MinInt64 {
		return nil, false
	}
	return []any{uint64(2), e.String(), left, right}, true
}

// fmTightened eliminates every atom except keep by Fourier–Motzkin with
// cuts. It returns a contradictory derived row, or nil; with keep set,
// the rows left over constrain keep alone (see projectBounds).
func fmTightened(base []*irow, keep string) *irow {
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
	for _, x := range keys {
		rows, contra := fmProject(base, x)
		if contra {
			return "", nil, rows[0], false
		}
		var lo, hi *big.Int
		for _, r := range rows {
			a := r.coef[x]
			if a == nil || len(r.coef) != 1 {
				continue
			}
			if a.Sign() > 0 { // a·x + c ≤ 0 ⇒ x ≤ ⌊−c/a⌋
				b := floorDivBig(new(big.Int).Neg(r.c), a)
				if hi == nil || b.Cmp(hi) < 0 {
					hi = b
				}
			} else { // x ≥ ⌈c/|a|⌉
				b := ceilDivBig(r.c, new(big.Int).Neg(a))
				if lo == nil || b.Cmp(lo) > 0 {
					lo = b
				}
			}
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
func emitTree(base []*irow, contra *irow) any {
	index := make(map[*irow]int, len(base))
	for i, r := range base {
		index[r] = i
	}
	var order []*irow
	var visit func(r *irow)
	visit = func(r *irow) {
		if _, ok := index[r]; ok {
			return
		}
		for _, p := range r.from {
			visit(p.row)
		}
		index[r] = len(base) + len(order)
		order = append(order, r)
	}
	visit(contra)
	var node any = []any{uint64(0), []any{[]any{uint64(index[contra]), int64(1)}}}
	for i := len(order) - 1; i >= 0; i-- {
		r := order[i]
		pairs := make([]any, len(r.from))
		for j, p := range r.from {
			pairs[j] = []any{uint64(index[p.row]), p.w}
		}
		node = []any{uint64(1), pairs, node}
	}
	return node
}

// --- Nonlinear lemmas. ---

// nonlinearLemmas instantiates product facts for the degree-2 monomials
// of the problem: (x − l)(y − m) ≥ 0 and its upper-bound variants for
// bounds l, m of the factors that the hypotheses prove, and x·x ≥ 0.
func nonlinearLemmas(goal string, hyps []string) ([]any, []string) {
	monos := map[string][2]string{}
	collect := func(text string) {
		f, err := decodeFormula(text)
		if err != nil {
			return
		}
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
		walk(f)
	}
	collect(goal)
	for _, h := range hyps {
		collect(h)
	}
	if len(monos) == 0 {
		return nil, nil
	}
	consts := map[int64]bool{0: true, 1: true, -1: true}
	for _, h := range append([]string{goal}, hyps...) {
		if f, err := decodeFormula(h); err == nil {
			collectConstants(f, consts)
		}
	}
	candidates := make([]int64, 0, len(consts))
	for c := range consts {
		candidates = append(candidates, c)
	}
	slices.Sort(candidates)
	probes := 0
	bound := func(x string, lower bool) (*LinExpr, any, bool) {
		// The tightest candidate bound the hypotheses prove.
		order := slices.Clone(candidates)
		if lower {
			slices.Reverse(order)
		}
		for _, c := range order {
			if probes++; probes > maxLemmaProbes {
				return nil, nil, false
			}
			u := linAtom(x) // x − c ≥ 0, or c − x ≥ 0
			if lower {
				u.Const = -c
			} else if negateLin(u) == nil {
				u.Const = c
			} else {
				continue
			}
			trees, err := proveCases(atomF(u, CompGe, &LinExpr{}).String(), hyps)
			if err == nil {
				return u, trees, true
			}
		}
		return nil, nil, false
	}
	keys := make([]string, 0, len(monos))
	for k := range monos {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var lemmas []any
	var facts []string
	add := func(u *LinExpr, pu any, v *LinExpr, pv any) {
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
		vText := ""
		if v != nil {
			vText = v.String()
		} else {
			pv = []any{}
		}
		lemmas = append(lemmas, []any{u.String(), vText, pu, pv})
		facts = append(facts, atomF(p, CompGe, &LinExpr{}).String())
	}
	for _, k := range keys {
		fs := monos[k]
		if fs[0] == fs[1] {
			add(linAtom(fs[0]), []any{}, nil, nil)
		}
		type b struct {
			l *LinExpr
			p any
		}
		var xs, ys []b
		for _, lower := range []bool{true, false} {
			if u, p, ok := bound(fs[0], lower); ok {
				xs = append(xs, b{u, p})
			}
			if fs[1] != fs[0] {
				if v, p, ok := bound(fs[1], lower); ok {
					ys = append(ys, b{v, p})
				}
			}
		}
		if fs[0] == fs[1] {
			ys = xs
		}
		for _, x := range xs {
			for _, y := range ys {
				add(x.l, x.p, y.l, y.p)
			}
		}
	}
	return lemmas, facts
}

func collectConstants(f *Formula, out map[int64]bool) {
	if f.Kind == FormAtom {
		for _, l := range []*LinExpr{f.Left, f.Right} {
			if l != nil && len(l.Coeff) <= 1 && len(out) < 16 {
				out[l.Const] = true
				out[-l.Const] = true
			}
		}
	}
	for _, a := range f.Args {
		collectConstants(a, out)
	}
}

// --- Replay. ---

// replayCertificate re-checks a version-3 payload: it must prove exactly
// goal from exactly hyps. Every case of the negated goal is derived here,
// independently of the certificate.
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
	budget := maxTreeNodes * 4
	lemmas, _ := m["lemmas"].([]any)
	facts := slices.Clone(hyps)
	for _, l := range lemmas {
		fact, err := replayLemma(l, hyps, &budget)
		if err != nil {
			return err
		}
		facts = append(facts, fact)
	}
	return replayCases(m["cases"], goal, facts, &budget)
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

func replayLemma(l any, hyps []string, budget *int) (string, error) {
	parts, ok := l.([]any)
	if !ok || len(parts) != 4 {
		return "", errors.New("core: malformed lemma")
	}
	uText, ok1 := parts[0].(string)
	vText, ok2 := parts[1].(string)
	if !ok1 || !ok2 {
		return "", errors.New("core: malformed lemma")
	}
	u, err := parseLinText(uText)
	if err != nil {
		return "", err
	}
	var p *LinExpr
	if vText == "" {
		if p, err = mulLin(u, u); err != nil {
			return "", err
		}
	} else {
		v, err := parseLinText(vText)
		if err != nil {
			return "", err
		}
		for i, x := range []*LinExpr{u, v} {
			premise := atomF(x, CompGe, &LinExpr{}).String()
			if err := replayCases(parts[2+i], premise, hyps, budget); err != nil {
				return "", fmt.Errorf("core: lemma premise %s: %w", premise, err)
			}
		}
		if p, err = mulLin(u, v); err != nil {
			return "", err
		}
	}
	return atomF(p, CompGe, &LinExpr{}).String(), nil
}

func replayCases(v any, goal string, hyps []string, budget *int) error {
	trees, ok := v.([]any)
	if !ok {
		return errors.New("core: malformed refutation list")
	}
	cases, err := refutationCases(goal, hyps)
	if err != nil {
		return err
	}
	if len(trees) != len(cases) {
		return fmt.Errorf("core: certificate refutes %d of %d cases", len(trees), len(cases))
	}
	for i, rows := range cases {
		if err := replayTree(trees[i], rows, budget); err != nil {
			return err
		}
	}
	return nil
}

func replayTree(v any, rows []*irow, budget *int) error {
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
		sum, err := combination(node[1], rows)
		if err != nil {
			return err
		}
		if !sum.contradiction() {
			return errors.New("core: refutation does not derive a contradiction")
		}
		return nil
	case kind == 1 && len(node) == 3:
		sum, err := combination(node[1], rows)
		if err != nil {
			return err
		}
		sum.c = tighten(sum.coef, sum.c)
		return replayTree(node[2], append(slices.Clip(rows), sum), budget)
	case kind == 2 && len(node) == 4:
		text, ok := node[1].(string)
		if !ok {
			return errors.New("core: malformed split")
		}
		e, err := parseLinText(text)
		if err != nil {
			return err
		}
		le := bigRow(e)
		ge := bigRow(e)
		for k, x := range ge.coef {
			ge.coef[k] = new(big.Int).Neg(x)
		}
		ge.c = new(big.Int).Sub(big.NewInt(1), le.c)
		if err := replayTree(node[2], append(slices.Clip(rows), le), budget); err != nil {
			return err
		}
		return replayTree(node[3], append(slices.Clip(rows), ge), budget)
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
// searched and replayed, never assumed.
func proves(goal string, hyps []string) bool {
	payload, err := proveFormula(goal, hyps)
	return err == nil && replayCertificate(payload, goal, hyps) == nil
}

// certify proves goal under hyps and, failing that, under hyps and the
// Int range facts of the atoms in ints; it returns the certificate and the
// hypotheses it was proved under.
func certify(goal string, hyps, ints []string, source hash.Hash) (*Certificate, []string, error) {
	payload, err := proveFormula(goal, hyps)
	used := hyps
	if err != nil && len(ints) != 0 {
		withRange := append(slices.Clone(hyps), rangeFacts(ints)...)
		if p, err2 := proveFormula(goal, withRange); err2 == nil {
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
