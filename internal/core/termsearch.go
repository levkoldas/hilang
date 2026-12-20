package core

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/hash"
	"hilang/internal/syntax"
)

// Termination measure search — the untrusted half of the de Bruijn split
// whose checking half is termination.go.
//
// The kernel checks a termination certificate: each function's measure,
// recorded as its `decreases` metric (the parameter that shrinks
// structurally, optionally followed by the linear metric that breaks its
// ties, or a linear metric). This file finds one. A candidate is accepted
// only when the kernel's own checks (checkAssignment and what it calls)
// accept it, and the kernel checks the recorded certificate again on
// admission, so a bug in the search can reject a program but never admit
// a non-terminating one. The elaborator records the measures it finds
// (certifyTermination); the kernel proposes one with this search only for
// a function whose module carries none.
//
// Candidates, in order, for a function without a metric:
//
//   - each inductive parameter, descending structurally;
//   - each Int or Nat parameter n, each difference q − p of two of them
//     (an index counting up to a bound) and array_len a − i (an index
//     counting up to an array's length), as linear metrics;
//   - each inductive or array parameter descending structurally with one
//     of those linear metrics breaking its ties (an array walked by index
//     while its elements recurse).
//
// A mutually recursive group searches the assignments of such candidates
// to its members (all structural or all linear) in odometer order, the
// tie-breaking ones only when no plain assignment works.

const maxMeasureAssignments = 4096

// proposeMeasures finds measures for d's recursion group (a member with a
// metric keeps it) that checkAssignment accepts; the error explains why
// none does.
func proposeMeasures(k *kenv, d *Decl, group []*Decl, calls [][]recCall, ctxs []*pctx, source hash.Hash, dp *decreaseProofs) (map[string]measure, error) {
	if len(group) == 1 {
		m, err := proposeMeasure(k, d, calls[0], ctxs[0], source, dp)
		if err != nil {
			return nil, err
		}
		return map[string]measure{d.Name: m}, nil
	}
	var names []string
	cands := make([][]measure, len(group))
	lexCands := make([][]measure, len(group))
	for i, g := range group {
		names = append(names, g.Name)
		if g.Metric != nil {
			cands[i] = []measure{certifiedMeasure(k, g)}
			lexCands[i] = cands[i]
			continue
		}
		for j, b := range g.Params {
			if isInductive(k, b.Type) {
				cands[i] = append(cands[i], measure{structural: true, pos: j, metric: &Term{Kind: KVar, Name: b.Name}})
			}
		}
		for _, p := range intParams(g) {
			cands[i] = append(cands[i], measure{metric: &Term{Kind: KVar, Name: p}})
		}
		if len(cands[i]) == 0 && !slices.ContainsFunc(g.Params, func(b *Binding) bool { return isStructural(k, b.Type) }) {
			return nil, typeError(g.Span, "termination of the mutually recursive functions %s not proved: %s has no candidate measure (give it a decreases metric)",
				strings.Join(names, ", "), g.Name)
		}
		lin := linearCandidates(g)
		for j, b := range g.Params {
			if !isStructural(k, b.Type) {
				continue
			}
			v := &Term{Kind: KVar, Name: b.Name}
			lexCands[i] = append(lexCands[i], measure{structural: true, pos: j, metric: v})
			for _, lex := range lin {
				lexCands[i] = append(lexCands[i], measure{structural: true, pos: j, metric: tupleOf([]*Term{v, lex}), lex: lex})
			}
		}
	}
	// search tries the assignments of cands in odometer order.
	search := func(cands [][]measure) (map[string]measure, error) {
		for _, c := range cands {
			if len(c) == 0 {
				return nil, nil
			}
		}
		choice := make([]int, len(group))
		var last error
		for range maxMeasureAssignments {
			assign := make(map[string]measure, len(group))
			for i, g := range group {
				assign[g.Name] = cands[i][choice[i]]
			}
			_, err := checkAssignment(group, assign, calls, ctxs, source, dp)
			if err == nil {
				return assign, nil
			}
			last = err
			// Next assignment (odometer order).
			i := 0
			for ; i < len(choice); i++ {
				choice[i]++
				if choice[i] < len(cands[i]) {
					break
				}
				choice[i] = 0
			}
			if i == len(choice) {
				break
			}
		}
		return nil, last
	}
	assign, last := search(cands)
	if assign == nil {
		var lexLast error
		if assign, lexLast = search(lexCands); last == nil {
			last = lexLast
		}
	}
	if assign != nil {
		return assign, nil
	}
	return nil, typeError(d.Span, "termination of the mutually recursive functions %s not proved: no choice of measures decreases at every call between them (last tried: %v)",
		strings.Join(names, ", "), last)
}

// proposeMeasure finds the measure of a function recursive by itself.
func proposeMeasure(k *kenv, d *Decl, calls []recCall, ctx *pctx, source hash.Hash, dp *decreaseProofs) (measure, error) {
	self := func(m measure) func(*Decl) measure { return func(*Decl) measure { return m } }
	// structural tries the structural measure m: its obligations, if any,
	// are proved like a metric's decrease.
	structural := func(m measure) error {
		goals, err := structuralGoals(d, m, self(m), calls, ctx)
		if err != nil || len(goals) == 0 {
			return err
		}
		return dp.prove(d, goals, source)
	}
	metricOf := func(m *Term) func(*Decl) *Term { return func(*Decl) *Term { return m } }
	var reasons []string
	for i, b := range d.Params {
		if !isInductive(k, b.Type) {
			continue
		}
		m := measure{structural: true, pos: i, metric: &Term{Kind: KVar, Name: b.Name}}
		err := structural(m)
		if err == nil {
			return m, nil
		}
		reasons = append(reasons, structuralReason(b.Name, err))
	}
	candidates := linearCandidates(d)
	for _, metric := range candidates {
		err := linearDecrease(d, metricOf(metric), calls, ctx, source, dp)
		if err == nil {
			return measure{metric: metric}, nil
		}
		reasons = append(reasons, fmt.Sprintf("%s: %v", metric, err))
	}
	// Structural descent on an array parameter, or on any structural
	// parameter with a linear metric breaking ties.
	for i, b := range d.Params {
		if !isStructural(k, b.Type) {
			continue
		}
		var last error
		for _, lex := range append([]*Term{nil}, candidates...) {
			if lex == nil && isInductive(k, b.Type) {
				continue // tried above
			}
			m := measure{structural: true, pos: i, metric: &Term{Kind: KVar, Name: b.Name}, lex: lex}
			if lex != nil {
				m.metric = tupleOf([]*Term{m.metric, lex})
			}
			if last = structural(m); last == nil {
				return m, nil
			}
		}
		if last != nil {
			reasons = append(reasons, fmt.Sprintf("%s, ties broken by a linear metric: %v", b.Name, last))
		}
	}
	if len(reasons) == 0 {
		return measure{}, typeError(d.Span, "recursive function %s has no termination metric", d.Name)
	}
	return measure{}, typeError(d.Span, "termination of %s not proved: %s", d.Name, strings.Join(reasons, "; "))
}

// structuralReason explains why structural descent on a parameter failed.
func structuralReason(param string, err error) string {
	if err != nil && !strings.HasPrefix(err.Error(), "the call of") {
		return fmt.Sprintf("%s: %v", param, err)
	}
	return fmt.Sprintf("%s does not shrink structurally at every call", param)
}

// linearCandidates are the linear metrics tried for d: each integer
// parameter, then each difference q − p of two of them (an index counting
// up to a bound), then array_len a − i (an index counting up to an
// array's length).
func linearCandidates(d *Decl) []*Term {
	ints := intParams(d)
	var candidates []*Term
	for _, p := range ints {
		candidates = append(candidates, &Term{Kind: KVar, Name: p})
	}
	for _, q := range ints {
		for _, p := range ints {
			if p != q {
				candidates = append(candidates, &Term{Kind: KPrim, Name: "-", Args: []*Term{{Kind: KVar, Name: q}, {Kind: KVar, Name: p}}})
			}
		}
	}
	for _, b := range d.Params {
		elem := ArrayElem(b.Type)
		if elem == nil {
			continue
		}
		length := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "array_len"}, elem, {Kind: KVar, Name: b.Name}}}
		for _, p := range ints {
			candidates = append(candidates, &Term{Kind: KPrim, Name: "-", Args: []*Term{length, {Kind: KVar, Name: p}}})
		}
	}
	return candidates
}

func intParams(d *Decl) []string {
	var ints []string
	for _, b := range d.Params {
		if b.Type != nil && b.Type.Kind == KCon && (b.Type.Name == "Int" || b.Type.Name == "Nat") {
			ints = append(ints, b.Name)
		}
	}
	return ints
}

// certifyTermination records the termination certificate of every
// recursive function the source gives no metric: the measures the search
// finds for its recursion group, which Check checks. A function whose
// search fails keeps none: Check proposes again and reports why it fails,
// unless a decreasing_by script needs the measure now. The scripts then
// prove their functions' decrease goals; the proofs, checked by the
// kernel, become the functions' DecreaseProof, which Check checks again
// against the goals it derives.
func (e *elaborator) certifyTermination(fns map[string]*Decl) error {
	k := moduleEnv(e.md)
	decls := make([]*Decl, len(e.md.Decls))
	for i := range e.md.Decls {
		decls[i] = &e.md.Decls[i]
	}
	dp := &decreaseProofs{env: newProofEnv(k, decls), scripts: map[string]bool{}, found: map[string]*Proof{}}
	for name := range e.decreasingBy {
		dp.scripts[name] = true
	}
	dp.byScript = func(d *Decl, goals []decreaseGoal, source hash.Hash) error {
		return dp.proveByScript(e.decreasingBy[d.Name], d, goals, source)
	}
	table := track.Wrap(fns)
	for _, d := range decls {
		if d.Kind != "fn" || d.Metric != nil || exemptFromTermination(d) {
			continue
		}
		group := recursionGroup(k, d, table)
		calls, ctxs := groupCalls(k, group, table)
		if len(group) == 1 && len(calls[0]) == 0 {
			continue
		}
		assign, err := proposeMeasures(k, d, group, calls, ctxs, e.file, dp)
		if err != nil {
			if dp.scripts[d.Name] {
				return fmt.Errorf("core: declaration %s: %w", d.Name, err)
			}
			continue
		}
		for _, g := range group {
			if g.Metric == nil {
				g.Metric = assign[g.Name].metric
			}
		}
	}
	if len(e.decreasingBy) == 0 {
		return nil
	}
	dp.found = map[string]*Proof{}
	names := make([]string, 0, len(e.decreasingBy))
	for name := range e.decreasingBy {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		d := fns[name]
		if d == nil {
			return fmt.Errorf("core: declaration %s: decreasing_by applies to functions only", name)
		}
		if _, err := checkTermination(k, d, table, e.file, dp); err != nil {
			return fmt.Errorf("core: declaration %s: %w", name, err)
		}
	}
	for name, p := range dp.found {
		fns[name].DecreaseProof = p
	}
	return nil
}

// proveByScript proves d's decrease goals by its decreasing_by script,
// each proof checked by the kernel, and keeps them as d's DecreaseProof.
func (dp *decreaseProofs) proveByScript(script []syntax.Tactic, d *Decl, goals []decreaseGoal, source hash.Hash) error {
	tp := &tacticProver{env: dp.env, source: source}
	proofs := make([]*Proof, len(goals))
	for i, g := range goals {
		p, err := tp.prove(g.formula, g.ctx, script)
		if err == nil {
			err = dp.env.check(p, g.formula, g.ctx, 0)
		}
		if err != nil {
			return decreaseFailure(g, err)
		}
		p.Goal = g.formula.String()
		proofs[i] = p
	}
	dp.found[d.Name] = &Proof{Kind: PDecrease, Args: proofs, Span: d.Span}
	return nil
}
