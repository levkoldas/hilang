package core

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/ir"
)

// The proof kernel. A proof is checked against a goal and hypotheses the
// kernel derives itself (from the theorem's statement and parameters, or
// from the program point of a verification condition); the goals recorded
// inside a proof are never trusted, only checked for the shape their rule
// requires.
//
//	refl          the goal's sides normalize to equal polynomials
//	sym p         p proves the goal with its sides exchanged
//	trans p q     p proves a R₁ m and q proves m R₂ c, where the recorded
//	              intermediate goals must start at the goal's left side,
//	              meet at m and end at its right side, and R₁∘R₂ must
//	              entail the goal's relation (= with =, ≤ with ≤ or <, …)
//	congr p…      the goal l = r follows from the recorded equalities
//	              aᵢ = bᵢ (each proved by its pᵢ): replacing the atoms aᵢ
//	              by bᵢ in l (inside applications too) gives r, or
//	              l − r is a constant multiple of a₁ − b₁
//	assumption φ  φ is a hypothesis of the context and is the goal
//	smt_cert      an arithmetic certificate (prover.go) proving exactly the
//	              goal from hypotheses of the context, replayed
//	simp s… [p]   a rewrite trace replayed step by step (a hypothesis
//	              equation, a definitional unfolding of a total pure
//	              function, an earlier unconditional law), each followed by
//	              arithmetic normalization; the result must be trivially
//	              true, or proved by the closing proof p
//	induction x   structural induction: the kernel builds the motive from
//	              the goal and the hypotheses mentioning x and checks one
//	              case per constructor (0 and n+1 for Nat), with the
//	              induction hypothesis for each recursive field in context
//
// There is no other rule: a proof is never accepted because it restates
// its goal.

// proofEnv is the module the kernel checks proofs in.
type proofEnv struct {
	k      *kenv
	decls  map[string]*Decl
	order  map[string]int
	data   map[string][]string // data type → constructors in order
	limit  int                 // laws declared before this index are usable
	inline int                 // depth of method inlining in progress (evalDefinition)
}

func newProofEnv(k *kenv, decls []*Decl) *proofEnv {
	env := &proofEnv{k: k, decls: map[string]*Decl{}, order: map[string]int{}, data: map[string][]string{}, limit: len(decls)}
	for i, d := range decls {
		if d.Name == "" {
			continue
		}
		env.decls[d.Name] = d
		env.order[d.Name] = i
		if d.Kind == "data" {
			for _, c := range d.Ctors {
				env.data[d.Name] = append(env.data[d.Name], c.Name)
			}
		}
	}
	return env
}

// pctx is the logical context of one goal.
type pctx struct {
	hyps []string
	ints []string
	vars map[string]*Term // universally quantified variables
}

func (c *pctx) allowed() map[string]bool {
	out := make(map[string]bool, len(c.hyps)+2*len(c.ints))
	for _, h := range c.hyps {
		out[h] = true
	}
	for _, h := range rangeFacts(c.ints) {
		out[h] = true
	}
	return out
}

func (c *pctx) add(fs ...*Formula) *pctx {
	n := &pctx{hyps: slices.Clip(c.hyps), ints: c.ints, vars: c.vars}
	for _, f := range fs {
		if f == nil || f.Kind == FormTrue {
			continue
		}
		if t, err := canonText(f); err == nil && !slices.Contains(n.hyps, t) {
			n.hyps = append(n.hyps, t)
		}
	}
	return n
}

// without is the context less a hypothesis (one reverted into the goal).
func (c *pctx) without(h string) *pctx {
	n := &pctx{ints: c.ints, vars: c.vars}
	for _, x := range c.hyps {
		if x != h {
			n.hyps = append(n.hyps, x)
		}
	}
	return n
}

// declContext is the context of a theorem: its parameters' refinements
// and its requires clauses.
func declContext(d *Decl) *pctx {
	c := &pctx{vars: map[string]*Term{}}
	for _, b := range d.Params {
		c.vars[b.Name] = b.Type
		if fs, err := instPreds(predsOf(b.Type), linAtom(b.Name), nil); err == nil {
			c = c.add(fs...)
		}
		if isIntType(b.Type) {
			c.ints = append(c.ints, b.Name)
		}
	}
	for _, ct := range d.Contracts {
		if ct.Kind == "requires" && ct.Formula != nil {
			c = c.add(ct.Formula)
		}
	}
	return c
}

// theoremGoal is the proposition a theorem's statement asserts.
func theoremGoal(d *Decl) (*Formula, bool) {
	t := typeBase(d.Result)
	if t == nil || t.Kind != KRefine || t.Formula == nil || len(t.Args) == 0 {
		return nil, false
	}
	if b := typeBase(t.Args[0]); b == nil || b.Kind != KProp {
		if !(b != nil && b.Kind == KCon && b.Name == "Prop") {
			return nil, false
		}
	}
	f, err := canonFormula(t.Formula)
	return f, err == nil
}

// checkTheorem checks a theorem declaration's proof.
func (env *proofEnv) checkTheorem(d *Decl) error {
	if d.Proof == nil {
		return errors.New("core: theorem has no proof")
	}
	goal, ok := theoremGoal(d)
	if !ok {
		if d.Proof.Kind == PExact && d.Body != nil {
			return nil // the body, checked against the statement, is the proof
		}
		return fmt.Errorf("core: statement %s is not a proposition of the refinement logic", d.Result)
	}
	if d.Proof.Kind == PExact {
		return errors.New("core: a proposition needs a proof, not a value")
	}
	saved := env.limit
	if i, ok := env.order[d.Name]; ok {
		env.limit = i
	}
	defer func() { env.limit = saved }()
	key := env.theoremKey(d, env.limit)
	if proved, err := theoremProved(key); err != nil || proved {
		return err
	}
	if err := env.check(d.Proof, goal, declContext(d), 0); err != nil {
		return err
	}
	if d.LawLHS != nil {
		if err := env.checkLawSides(d, goal); err != nil {
			return err
		}
	}
	return noteProved(key)
}

const maxProofDepth = 256

func (env *proofEnv) check(p *Proof, goal *Formula, c *pctx, depth int) error {
	if p == nil {
		return errors.New("core: missing proof term")
	}
	if depth > maxProofDepth {
		return errors.New("core: proof nesting too deep")
	}
	switch p.Kind {
	case PRefl:
		if !trivial(goal) {
			return fmt.Errorf("core: refl does not prove %s: its sides are not equal", goal)
		}
		return nil
	case PSym:
		if goal.Kind != FormAtom || len(p.Args) != 1 {
			return fmt.Errorf("core: sym needs one proof of an atomic goal, not %s", goal)
		}
		flipped := atomF(goal.Right, flipComp(goal.Comp), goal.Left)
		return env.check(p.Args[0], flipped, c, depth+1)
	case PTrans:
		return env.checkTrans(p, goal, c, depth)
	case PCongr:
		return env.checkCongr(p, goal, c, depth)
	case PAssumption:
		h := strings.TrimSpace(p.Formula)
		if !c.allowed()[h] {
			return fmt.Errorf("core: assumption %q is not a hypothesis in context", h)
		}
		f, err := decodeFormula(h)
		if err != nil {
			return err
		}
		if formulaKey(f) != formulaKey(goal) {
			return fmt.Errorf("core: hypothesis %s is not the goal %s", h, goal)
		}
		return nil
	case PSMT:
		text, err := canonText(goal)
		if err != nil {
			return err
		}
		return checkCertificateIn(p.Cert, text, c.allowed())
	case PSimp:
		return env.checkSimp(p, goal, c, depth)
	case PInduction:
		cases, err := env.inductionCases(goal, c, p.Tactic)
		if err != nil {
			return err
		}
		if len(p.Args) != len(cases) {
			return fmt.Errorf("core: induction on %s has %d cases, proof gives %d", p.Tactic, len(cases), len(p.Args))
		}
		for i, ic := range cases {
			if err := env.check(p.Args[i], ic.goal, ic.ctx, depth+1); err != nil {
				return fmt.Errorf("core: induction case %s: %w", ic.name, err)
			}
		}
		return nil
	case PExact:
		return errors.New("core: a value is a proof only of a declaration's statement")
	case PTactic:
		return fmt.Errorf("core: tactic %q is not a proof term", p.Tactic)
	}
	return fmt.Errorf("core: unknown proof kind %d", p.Kind)
}

// checkCertificateIn replays a certificate whose embedded hypotheses must
// all be allowed.
func checkCertificateIn(c *Certificate, goal string, allowed map[string]bool) error {
	if c == nil {
		return errors.New("core: smt proof has no certificate")
	}
	hyps, err := certificateHyps(c.Proof)
	if err != nil {
		return err
	}
	for _, h := range hyps {
		if !allowed[h] {
			return fmt.Errorf("core: certificate assumes %q, which is not a hypothesis in context", h)
		}
	}
	return verifyCertificate(c, goal, hyps)
}

// relation algebra for trans.
type rel struct {
	dir    int // 0 equal, 1 increasing (≤ <), -1 decreasing (≥ >)
	strict bool
}

func relOf(c CompOp) (rel, bool) {
	switch c {
	case CompEq:
		return rel{}, true
	case CompLe:
		return rel{dir: 1}, true
	case CompLt:
		return rel{dir: 1, strict: true}, true
	case CompGe:
		return rel{dir: -1}, true
	case CompGt:
		return rel{dir: -1, strict: true}, true
	}
	return rel{}, false
}

func compose(a, b rel) (rel, bool) {
	switch {
	case a.dir == 0:
		return b, true
	case b.dir == 0:
		return a, true
	case a.dir == b.dir:
		return rel{dir: a.dir, strict: a.strict || b.strict}, true
	}
	return rel{}, false
}

// entails reports whether relation r implies comparison c.
func entails(r rel, c CompOp) bool {
	switch c {
	case CompEq:
		return r.dir == 0
	case CompNe:
		return r.dir != 0 && r.strict
	case CompLe:
		return r.dir >= 0
	case CompLt:
		return r.dir == 1 && r.strict
	case CompGe:
		return r.dir <= 0
	case CompGt:
		return r.dir == -1 && r.strict
	}
	return false
}

func sameValue(a, b *LinExpr) bool {
	d, err := linSub(a, b)
	return err == nil && isConstLin(d) && d.Const == 0
}

// claim parses a recorded intermediate goal.
func claim(p *Proof) (*Formula, error) {
	if p == nil || strings.TrimSpace(p.Goal) == "" {
		return nil, errors.New("core: subproof does not record its goal")
	}
	f, err := decodeFormula(p.Goal)
	if err != nil {
		return nil, err
	}
	return canonFormula(f)
}

func (env *proofEnv) checkTrans(p *Proof, goal *Formula, c *pctx, depth int) error {
	if goal.Kind != FormAtom || len(p.Args) != 2 {
		return fmt.Errorf("core: trans needs two proofs of an atomic goal, not %s", goal)
	}
	first, err := claim(p.Args[0])
	if err != nil {
		return err
	}
	second, err := claim(p.Args[1])
	if err != nil {
		return err
	}
	if first.Kind != FormAtom || second.Kind != FormAtom {
		return errors.New("core: trans composes comparisons only")
	}
	if !sameValue(first.Left, goal.Left) || !sameValue(second.Right, goal.Right) || !sameValue(first.Right, second.Left) {
		return fmt.Errorf("core: trans steps %s and %s do not chain to %s", first, second, goal)
	}
	r1, ok1 := relOf(first.Comp)
	r2, ok2 := relOf(second.Comp)
	if !ok1 || !ok2 {
		return errors.New("core: trans does not compose ≠")
	}
	r, ok := compose(r1, r2)
	if !ok || !entails(r, goal.Comp) {
		return fmt.Errorf("core: %s then %s does not give %s", first.Comp, second.Comp, goal.Comp)
	}
	if err := env.check(p.Args[0], first, c, depth+1); err != nil {
		return err
	}
	return env.check(p.Args[1], second, c, depth+1)
}

func (env *proofEnv) checkCongr(p *Proof, goal *Formula, c *pctx, depth int) error {
	if goal.Kind != FormAtom || goal.Comp != CompEq || len(p.Args) == 0 {
		return fmt.Errorf("core: congr proves an equation from equations, not %s", goal)
	}
	claims := make([]*Formula, len(p.Args))
	sub := map[string]*LinExpr{}
	atomic := true
	for i, a := range p.Args {
		f, err := claim(a)
		if err != nil {
			return err
		}
		if f.Kind != FormAtom || f.Comp != CompEq {
			return errors.New("core: congr premises must be equations")
		}
		claims[i] = f
		if x, ok := singleAtom(f.Left); ok {
			sub[x] = f.Right
		} else {
			atomic = false
		}
	}
	ok := false
	if atomic {
		if l, err := substLin(goal.Left, sub); err == nil && sameValue(l, goal.Right) {
			ok = true
		}
	}
	if !ok && len(claims) == 1 {
		// l − r = k·(a − b) for a constant k.
		d, err1 := linSub(goal.Left, goal.Right)
		e, err2 := linSub(claims[0].Left, claims[0].Right)
		if err1 == nil && err2 == nil {
			ok = constantMultiple(d, e)
		}
	}
	if !ok {
		return fmt.Errorf("core: congr: %s does not follow from its premises", goal)
	}
	for i, a := range p.Args {
		if err := env.check(a, claims[i], c, depth+1); err != nil {
			return err
		}
	}
	return nil
}

func constantMultiple(d, e *LinExpr) bool {
	if isConstLin(e) {
		return isConstLin(d) && d.Const == 0
	}
	var k int64
	set := false
	for _, x := range sortedKeys(e.Coeff) {
		ex, dx := e.Coeff[x], d.Coeff[x]
		if dx%ex != 0 {
			return false
		}
		q := dx / ex
		if set && q != k {
			return false
		}
		k, set = q, true
	}
	for x, dx := range d.Coeff {
		if dx != 0 && e.Coeff[x] == 0 {
			return false
		}
	}
	kc, ok := mulInt(e.Const, k)
	return ok && kc == d.Const
}

// --- simp ---

// Rewrite step kinds (Proof.Tactic of a PRewrite node).
const (
	stepHyp    = "hyp"    // a hypothesis l = r, rewriting the atom l to r
	stepHypRev = "hyp←"   // the same, from r to l
	stepUnfold = "unfold" // a function's definition
	stepLaw    = "law"    // an earlier unconditional law or theorem
	stepRevert = "revert" // a hypothesis h moved into the goal: G becomes h → G
	stepDecide = "decide" // contextual simplification (contextSimplify)
)

func (env *proofEnv) checkSimp(p *Proof, goal *Formula, c *pctx, depth int) error {
	cur := goal
	for i, step := range p.Args {
		if step.Kind != PRewrite {
			if i != len(p.Args)-1 {
				return errors.New("core: simp's closing proof must come last")
			}
			return env.check(step, cur, c, depth+1)
		}
		next, err := env.rewrite(cur, step, c)
		if err != nil {
			return err
		}
		if step.Tactic == stepRevert {
			c = c.without(strings.TrimSpace(step.Formula))
		}
		cur = next
	}
	if !trivial(cur) {
		return fmt.Errorf("core: simp leaves %s unproved", cur)
	}
	return nil
}

// rewrite applies one recorded step to goal.
func (env *proofEnv) rewrite(goal *Formula, step *Proof, c *pctx) (*Formula, error) {
	switch step.Tactic {
	case stepDecide:
		return env.contextSimplify(goal, c.hyps), nil
	case stepRevert:
		// Under h, G and h → G are equivalent; h leaves the context
		// (checkSimp), and its copy in the goal is simplified with G.
		h := strings.TrimSpace(step.Formula)
		if !slices.Contains(c.hyps, h) {
			return nil, fmt.Errorf("core: revert %q, which is not a hypothesis in context", h)
		}
		f, err := decodeFormula(h)
		if err != nil {
			return nil, err
		}
		return disj(negateFormula(f), goal), nil
	case stepHyp, stepHypRev:
		h := strings.TrimSpace(step.Formula)
		if !slices.Contains(c.hyps, h) {
			return nil, fmt.Errorf("core: rewrite with %q, which is not a hypothesis in context", h)
		}
		f, err := decodeFormula(h)
		if err != nil {
			return nil, err
		}
		if f.Kind != FormAtom || f.Comp != CompEq {
			return nil, fmt.Errorf("core: hypothesis %s is not an equation", h)
		}
		from, to := f.Left, f.Right
		if step.Tactic == stepHypRev {
			from, to = to, from
		}
		x, ok := singleAtom(from)
		if !ok {
			return nil, fmt.Errorf("core: the rewritten side of %s is not an atom", h)
		}
		return substFormula(goal, map[string]*LinExpr{x: to})
	case stepUnfold:
		key, alts, err := env.unfoldIn(goal, step.Formula, c.hyps, step.Goal)
		if err != nil {
			return nil, err
		}
		// goal[f(a) := v] under each case of the definition:
		// ⋀ (¬guard ∨ goal[f(a) := value]).
		parts := make([]*Formula, 0, len(alts))
		for _, alt := range alts {
			g, err := substFormula(goal, map[string]*LinExpr{key: alt.val})
			if err != nil {
				return nil, err
			}
			if alt.guard == nil {
				parts = append(parts, g)
			} else {
				parts = append(parts, disj(negateFormula(alt.guard), g))
			}
		}
		// Each case is simplified under its guard and the hypotheses, so
		// conditions the case already decides do not split it again.
		return env.contextSimplify(conj(parts...), c.hyps), nil
	case stepLaw:
		key, val, err := env.lawIn(goal, step.Formula)
		if err != nil {
			return nil, err
		}
		return substFormula(goal, map[string]*LinExpr{key: val})
	}
	return nil, fmt.Errorf("core: unknown rewrite step %q", step.Tactic)
}

// unfoldable reports whether a function's definition is an equation of the
// logic: it is total, pure and terminating (Check proves termination of
// every total function).
func (env *proofEnv) unfoldable(name string) (*Decl, error) {
	d := env.decls[name]
	if d == nil || d.Kind != "fn" || d.Body == nil {
		return nil, fmt.Errorf("core: %s is not a function with a definition", name)
	}
	if d.isPartial() || len(d.Effect.Labels) != 0 || d.Effect.Tail != "" {
		return nil, fmt.Errorf("core: %s is partial or effectful; its definition is not an equation", name)
	}
	if slices.Contains(d.Modifiers, "instance") {
		// An instance stays a name: its methods are reached through it
		// (methodCall), and atoms compare it by name.
		return nil, fmt.Errorf("core: %s is an instance", name)
	}
	return d, nil
}

// unfoldIn finds the first application of fn in goal that unfolds and its
// unfolding: the cases of the definition whose guards the hypotheses (and
// the result refinements of the applied functions) do not refute. An
// application whose remaining cases still split and call fn again stays
// folded (it would unfold without end: smart unfolding).
//
// A recorded step names the application it unfolds (at); a step without
// one unfolds the first in key order.
func (env *proofEnv) unfoldIn(goal *Formula, fn string, hyps []string, at string) (string, []gval, error) {
	d, err := env.unfoldable(fn)
	if err != nil {
		return "", nil, err
	}
	// An atom applies the function to its runtime (non-erased) arguments.
	var runtime []*Binding
	for _, b := range d.Params {
		if b.Mult != ir.Erased {
			runtime = append(runtime, b)
		}
	}
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	keys := make([]string, 0, len(atoms))
	for k := range atoms {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var last error = fmt.Errorf("core: no application of %s to unfold", fn)
	var facts []string
	for _, k := range keys {
		if at != "" && k != at {
			continue
		}
		head, args, ok := splitApp(k)
		if !ok || head != fn || len(args) != len(runtime) {
			if !(k == fn && len(runtime) == 0) {
				continue
			}
		}
		bind := map[string]*LinExpr{}
		for i, a := range args {
			l, err := parseLinText(a)
			if err != nil {
				return "", nil, err
			}
			bind[runtime[i].Name] = l
		}
		alts, err := env.evalDefinition(d.Body, bind)
		if err != nil {
			last = fmt.Errorf("core: cannot unfold %s: %w", k, err)
			continue
		}
		if len(alts) > 1 {
			if facts == nil {
				facts = append(slices.Clone(hyps), env.resultFacts(goal)...)
			}
			alts = pruneCases(alts, facts)
		}
		if len(alts) > 1 && recursesIn(alts, fn) && !env.hasCtorArg(args) {
			last = fmt.Errorf("core: %s is recursive and its case is not decided", k)
			continue
		}
		return k, alts, nil
	}
	return "", nil, last
}

// pruneCases drops the cases whose guard the facts refute; a single case
// left needs no guard.
func pruneCases(alts []gval, facts []string) []gval {
	var out []gval
	for _, a := range alts {
		if a.guard != nil {
			if g, err := canonText(negateFormula(a.guard)); err == nil && proves(g, facts) {
				continue
			}
		}
		out = append(out, a)
	}
	if len(out) == 1 {
		out[0].guard = nil
	}
	return out
}

// hasCtorArg reports an argument built by a constructor: unfolding
// recurses on its fields, which are smaller, so it ends.
func (env *proofEnv) hasCtorArg(args []string) bool {
	for _, a := range args {
		l, err := parseLinText(a)
		if err != nil {
			continue
		}
		key, ok := singleAtom(l)
		if !ok {
			continue
		}
		head, _, isApp := splitApp(key)
		if !isApp {
			head = key
		}
		if _, ctor := env.k.ctors[head]; ctor {
			return true
		}
	}
	return false
}

// recursesIn reports whether a case of an unfolding applies fn again.
func recursesIn(alts []gval, fn string) bool {
	for _, a := range alts {
		if strings.Contains(a.val.String(), fn+"(") {
			return true
		}
	}
	return false
}

// contextSimplify replaces every comparison of f that its context
// decides by true or false: the hypotheses, and, inside a conjunction or
// disjunction, the other operands (B is simplified under A in A ∧ B, and
// under ¬A in A ∨ B). Each decision is a certified proof by the
// arithmetic procedures, so the result is equivalent to f under the
// hypotheses. The traversal is deterministic: the kernel replays it.
func (env *proofEnv) contextSimplify(f *Formula, hyps []string) *Formula {
	s := &simplifier{memo: map[string]int8{}}
	return s.simplify(f, append(slices.Clone(hyps), env.resultFacts(f)...), nil)
}

// resultFacts are the result refinements of the functions a formula
// applies, at their arguments (a Nat-valued projection is non-negative, a
// Bool is 0 or 1): every total function returns a value of its result
// type.
func (env *proofEnv) resultFacts(f *Formula) []string {
	atoms := map[string]bool{}
	formulaAtoms(f, atoms)
	keys := make([]string, 0, len(atoms))
	for a := range atoms {
		for _, m := range monomialFactors(a) {
			keys = append(keys, m)
		}
	}
	sort.Strings(keys)
	var out []string
	seen := map[string]bool{}
	for _, key := range keys {
		head, args, ok := splitApp(key)
		if !ok || seen[key] {
			continue
		}
		seen[key] = true
		d := env.decls[head]
		if d == nil || d.Kind != "fn" || d.Result == nil {
			continue
		}
		var runtime []*Binding
		for _, b := range d.Params {
			if b.Mult != ir.Erased {
				runtime = append(runtime, b)
			}
		}
		if len(runtime) != len(args) {
			continue
		}
		sub := map[string]*LinExpr{}
		for i, a := range args {
			l, err := parseLinText(a)
			if err != nil {
				sub = nil
				break
			}
			sub[runtime[i].Name] = l
		}
		if sub == nil {
			continue
		}
		preds := predsOf(d.Result)
		switch {
		case isNatType(d.Result):
			preds = append(preds, pred{v: "$v", f: atomF(linAtom("$v"), CompGe, linConstant(0))})
		case isBoolType(d.Result):
			// A Bool is 1 (true) or 0 (false).
			preds = append(preds, pred{v: "$v", f: atomF(linAtom("$v"), CompGe, linConstant(0))},
				pred{v: "$v", f: atomF(linAtom("$v"), CompLe, linConstant(1))})
		}
		fs, err := instPreds(preds, linAtom(key), sub)
		if err != nil {
			continue
		}
		for _, g := range fs {
			if t, err := canonText(g); err == nil {
				out = append(out, t)
			}
		}
	}
	return out
}

type simplifier struct {
	memo map[string]int8 // decided atom under a context: 1 true, -1 false, 0 open
}

// equation orients a context equation a = b, with a an atom, as the
// rewrite from the larger side to the smaller (congruence by substitution:
// under the equation, an atom may be replaced by its equal inside every
// application).
func equation(f *Formula) (string, *LinExpr, bool) {
	if f.Kind != FormAtom || f.Comp != CompEq {
		return "", nil, false
	}
	l, lok := singleAtom(f.Left)
	r, rok := singleAtom(f.Right)
	inner := func(key string, other *LinExpr) bool {
		atoms := map[string]bool{}
		formulaAtoms(&Formula{Kind: FormAtom, Left: other, Right: &LinExpr{}}, atoms)
		for a := range atoms {
			if strings.Contains(a, key) {
				return true
			}
		}
		return false
	}
	// Only an application is rewritten (a variable stays a variable, so
	// hypotheses about it still apply).
	isApp := func(k string) bool { _, _, ok := splitApp(k); return ok }
	switch {
	case lok && rok:
		if len(l) < len(r) || len(l) == len(r) && l < r {
			l, r = r, l
		}
		if strings.Contains(r, l) || !isApp(l) {
			return "", nil, false
		}
		return l, linAtom(r), true
	case lok && isApp(l) && !inner(l, f.Right):
		return l, f.Right, true
	case rok && isApp(r) && !inner(r, f.Left):
		return r, f.Left, true
	}
	return "", nil, false
}

func (s *simplifier) simplify(f *Formula, ctx []string, sub map[string]*LinExpr) *Formula {
	if f == nil {
		return nil
	}
	switch f.Kind {
	case FormAtom:
		if len(sub) > 0 {
			if g, err := substFormula(f, sub); err == nil {
				f = g
			}
		}
		if v, known := formulaValue(f); known {
			if v {
				return &Formula{Kind: FormTrue}
			}
			return &Formula{Kind: FormFalse}
		}
		text, err := canonText(f)
		if err != nil {
			return f
		}
		key := text + "\x00" + strings.Join(ctx, "\x00")
		v, ok := s.memo[key]
		if !ok {
			neg, nerr := canonText(negateFormula(f))
			switch {
			case proves(text, ctx):
				v = 1
			case nerr == nil && proves(neg, ctx):
				v = -1
			}
			s.memo[key] = v
		}
		switch v {
		case 1:
			return &Formula{Kind: FormTrue}
		case -1:
			return &Formula{Kind: FormFalse}
		}
		return f
	case FormNot:
		return negateFormula(s.simplify(f.Args[0], ctx, sub))
	case FormAnd, FormOr:
		and := f.Kind == FormAnd
		out := make([]*Formula, 0, len(f.Args))
		inner, innerSub := ctx, sub
		for _, a := range f.Args {
			g := s.simplify(a, inner, innerSub)
			switch {
			case and && g.Kind == FormFalse, !and && g.Kind == FormTrue:
				return g
			case and && g.Kind == FormTrue, !and && g.Kind == FormFalse:
				continue
			}
			out = append(out, g)
			// The later operands are simplified knowing this one (∧) or
			// its negation (∨), when that is a conjunction of comparisons.
			known := g
			if !and {
				known = negateFormula(g)
			}
			facts := []*Formula{known}
			if known.Kind == FormAnd {
				facts = known.Args
			}
			for _, k := range facts {
				if k.Kind != FormAtom {
					continue
				}
				if t, err := canonText(k); err == nil {
					inner = append(slices.Clip(inner), t)
				}
				if from, to, ok := equation(k); ok {
					next := make(map[string]*LinExpr, len(innerSub)+1)
					for x, v := range innerSub {
						next[x] = v
					}
					next[from] = to
					innerSub = next
				}
			}
		}
		if and {
			return conj(out...)
		}
		return disj(out...)
	}
	return f
}

// maxInline bounds nested method inlining.
const maxInline = 8

// methodCall reduces a class projection of a known instance applied to
// arguments (atoms: the instance first) to the instance's method applied
// to the rest.
func (pe *proofEnv) methodCall(head string, args []*LinExpr) (string, []*LinExpr) {
	info, ci, i, ok := projectionOf(pe.k, head)
	if !ok || !info.class || len(args) == 0 {
		return head, args
	}
	inst, single := singleAtom(args[0])
	if !single {
		return head, args
	}
	d := pe.decls[inst]
	if d == nil || !slices.Contains(d.Modifiers, "instance") || len(d.Params) != 0 || d.Body == nil {
		return head, args
	}
	b := d.Body
	if b.Kind != KApp || len(b.Args) != 1+len(ci.params)+len(ci.fields) {
		return head, args
	}
	f := b.Args[1+len(ci.params)+i]
	if f.Kind != KVar {
		return head, args
	}
	return f.Name, args[1:]
}

// inlinable is the definition of an instance's method or a class default,
// which evalDefinition evaluates in place.
func (pe *proofEnv) inlinable(name string) *Decl {
	d := pe.decls[name]
	if d == nil || d.Kind != "fn" || d.Body == nil || d.isPartial() || len(d.Effect.Labels) != 0 {
		return nil
	}
	if strings.HasSuffix(name, ".default") {
		return d
	}
	if j := strings.LastIndexByte(name, '.'); j > 0 {
		if inst := pe.decls[name[:j]]; inst != nil && slices.Contains(inst.Modifiers, "instance") {
			return d
		}
	}
	return nil
}

// erasedArgs marks the multiplicity-0 parameters of a function or
// constructor, in order (nil when its type is unknown).
func (pe *proofEnv) erasedArgs(name string) []bool {
	if pe == nil || pe.k == nil {
		return nil
	}
	ty, ok := pe.k.globalType(name)
	if !ok {
		return nil
	}
	var out []bool
	for {
		b, rest, ok := piHead(unwrapComputation(ty))
		if !ok {
			return out
		}
		out = append(out, b.Mult == ir.Erased)
		ty = rest
	}
}

// gval is one case of a definition: its value where guard holds (nil:
// always).
type gval struct {
	guard *Formula
	val   *LinExpr
}

const maxUnfoldCases = 16

func guardAnd(a, b *Formula) *Formula {
	switch {
	case a == nil:
		return b
	case b == nil:
		return a
	}
	return conj(a, b)
}

// evalDefinition evaluates a function body over polynomials with the
// parameters bound: arithmetic, calls (as atoms), lets, and conditionals
// and matches, which split into guarded cases when the logic cannot decide
// them.
func (pe *proofEnv) evalDefinition(t *Term, env map[string]*LinExpr) ([]gval, error) {
	if t == nil {
		return nil, errors.New("missing term")
	}
	one := func(v *LinExpr) []gval { return []gval{{val: v}} }
	switch t.Kind {
	case KLit:
		if t.Name == "bool" {
			if t.Text == "true" {
				return one(linConstant(1)), nil
			}
			return one(linConstant(0)), nil
		}
		n, err := parseNum(t.Text)
		if err != nil {
			return nil, err
		}
		return one(linConstant(n)), nil
	case KVar:
		if v, ok := env[t.Name]; ok {
			return one(cloneLin(v)), nil
		}
		return one(linAtom(t.Name)), nil
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			break
		}
		vs, err := pe.evalDefinition(t.Args[0], env)
		if err != nil {
			return nil, err
		}
		var out []gval
		for _, v := range vs {
			inner := make(map[string]*LinExpr, len(env)+1)
			for k, x := range env {
				inner[k] = x
			}
			inner[t.Binds[0].Name] = v.val
			bs, err := pe.evalDefinition(t.Args[1], inner)
			if err != nil {
				return nil, err
			}
			for _, b := range bs {
				out = append(out, gval{guardAnd(v.guard, b.guard), b.val})
			}
		}
		return capCases(out)
	case KPrim:
		if len(t.Args) != 2 {
			break
		}
		as, err := pe.evalDefinition(t.Args[0], env)
		if err != nil {
			return nil, err
		}
		bs, err := pe.evalDefinition(t.Args[1], env)
		if err != nil {
			return nil, err
		}
		op, isComp := compOps[t.Name]
		var out []gval
		for _, a := range as {
			for _, b := range bs {
				guard := guardAnd(a.guard, b.guard)
				switch {
				case t.Name == "+" || t.Name == "-":
					v := cloneLin(a.val)
					sign := int64(1)
					if t.Name == "-" {
						sign = -1
					}
					if err := addLinChecked(v, b.val, sign); err != nil {
						return nil, err
					}
					out = append(out, gval{guard, v})
				case t.Name == "*":
					v, err := mulLin(a.val, b.val)
					if err != nil {
						return nil, err
					}
					out = append(out, gval{guard, v})
				case isComp:
					f := atomF(cloneLin(a.val), op, cloneLin(b.val))
					if v, known := formulaValue(f); known {
						n := int64(0)
						if v {
							n = 1
						}
						out = append(out, gval{guard, linConstant(n)})
						continue
					}
					out = append(out, gval{guardAnd(guard, f), linConstant(1)},
						gval{guardAnd(guard, negateFormula(f)), linConstant(0)})
				default:
					return nil, fmt.Errorf("%s is outside the logic", t.Name)
				}
			}
		}
		return capCases(out)
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		cs, err := pe.evalDefinition(t.Args[0], env)
		if err != nil {
			return nil, err
		}
		var out []gval
		for _, c := range cs {
			if !isConstLin(c.val) {
				// A Bool the arguments do not decide (a call): its cases
				// are true (non-zero) and false (zero).
				for i, cond := range []*Formula{atomF(c.val, CompNe, linConstant(0)), atomF(c.val, CompEq, linConstant(0))} {
					bs, err := pe.evalDefinition(t.Args[1+i], env)
					if err != nil {
						return nil, err
					}
					for _, b := range bs {
						out = append(out, gval{guardAnd(guardAnd(c.guard, cond), b.guard), b.val})
					}
				}
				continue
			}
			branch := t.Args[2]
			if c.val.Const != 0 {
				branch = t.Args[1]
			}
			bs, err := pe.evalDefinition(branch, env)
			if err != nil {
				return nil, err
			}
			for _, b := range bs {
				out = append(out, gval{guardAnd(c.guard, b.guard), b.val})
			}
		}
		return capCases(out)
	case KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != KVar {
			break
		}
		alts := []gval{{}}
		var argSets [][]*LinExpr = [][]*LinExpr{nil}
		erased := pe.erasedArgs(t.Args[0].Name)
		for i, a := range t.Args[1:] {
			if i < len(erased) && erased[i] {
				continue // erased arguments are not part of the atom (as in vcgen)
			}
			vs, err := pe.evalDefinition(a, env)
			if err != nil {
				return nil, err
			}
			var nextAlts []gval
			var nextArgs [][]*LinExpr
			for i, prev := range alts {
				for _, v := range vs {
					nextAlts = append(nextAlts, gval{guard: guardAnd(prev.guard, v.guard)})
					nextArgs = append(nextArgs, append(slices.Clip(argSets[i]), v.val))
				}
			}
			alts, argSets = nextAlts, nextArgs
			if len(alts) > maxUnfoldCases {
				return nil, errors.New("too many cases")
			}
		}
		head := t.Args[0].Name
		if head == "array_len" {
			head = "len"
		}
		// A function parameter applied: the function it is bound to. A
		// partial application f(a…) applied further is the application
		// f(a…, b…) (atoms are uncurried).
		var prefix []*LinExpr
		if v, ok := env[head]; ok {
			key, single := singleAtom(v)
			if !single {
				return nil, fmt.Errorf("%s is applied but bound to %s", head, v)
			}
			head = key
			if h, args, isApp := splitApp(key); isApp {
				head = h
				for _, a := range args {
					l, err := parseLinText(a)
					if err != nil {
						return nil, err
					}
					prefix = append(prefix, l)
				}
			}
		}
		var out []gval
		for i := range alts {
			args := append(slices.Clone(prefix), argSets[i]...)
			h, args := pe.methodCall(head, args)
			if d := pe.inlinable(h); d != nil && pe.inline < maxInline {
				// A class method of a known instance is evaluated as the
				// instance's definition (so `le x y` at Int is x ≤ y).
				bind := map[string]*LinExpr{}
				j := 0
				for _, b := range d.Params {
					if b.Mult == ir.Erased {
						continue
					}
					if j < len(args) {
						bind[b.Name] = args[j]
					}
					j++
				}
				if j == len(args) {
					pe.inline++
					vs, err := pe.evalDefinition(d.Body, bind)
					pe.inline--
					if err == nil {
						for _, v := range vs {
							out = append(out, gval{guardAnd(alts[i].guard, v.guard), v.val})
						}
						continue
					}
				}
			}
			key := h
			if len(args) > 0 {
				key = appKey(h, args)
			}
			out = append(out, gval{alts[i].guard, linAtom(key)})
		}
		return capCases(out)
	case KMatch:
		if len(t.Args) != 1 {
			break
		}
		ss, err := pe.evalDefinition(t.Args[0], env)
		if err != nil {
			return nil, err
		}
		var out []gval
		for _, s := range ss {
			guard := s.guard
			decided := false
			for _, cs := range t.Cases {
				var caseGuard *Formula
				bound, matched, err := matchValue(dropImplicit(cs.Pattern), s.val)
				if err != nil {
					// An undecided literal pattern splits the cases.
					if cs.Pattern == nil || cs.Pattern.Kind != PatLiteral {
						return nil, err
					}
					n, perr := parseNum(cs.Pattern.Lit)
					if perr != nil {
						return nil, perr
					}
					caseGuard = atomF(cloneLin(s.val), CompEq, linConstant(n))
					matched = true
				}
				if !matched {
					continue
				}
				inner := make(map[string]*LinExpr, len(env)+len(bound))
				for k, x := range env {
					inner[k] = x
				}
				for k, x := range bound {
					inner[k] = x
				}
				bs, err := pe.evalDefinition(cs.Body, inner)
				if err != nil {
					return nil, err
				}
				for _, b := range bs {
					out = append(out, gval{guardAnd(guardAnd(guard, caseGuard), b.guard), b.val})
				}
				if caseGuard == nil {
					decided = true
					break
				}
				guard = guardAnd(guard, negateFormula(caseGuard))
			}
			if !decided {
				return nil, fmt.Errorf("no case of the match applies to %s", s.val)
			}
		}
		return capCases(out)
	}
	return nil, fmt.Errorf("%s is outside the logic", t.Kind)
}

func capCases(out []gval) ([]gval, error) {
	if len(out) > maxUnfoldCases {
		return nil, errors.New("too many cases")
	}
	return out, nil
}

// matchValue decides a pattern against a value: matched is true when it
// applies; an error means the value is not known enough to decide.
// dropImplicit is a constructor pattern without its erased index
// variables, which atoms do not carry.
func dropImplicit(p *Pattern) *Pattern {
	if p == nil || p.Implicit == 0 {
		return p
	}
	c := *p
	c.Args, c.Implicit = p.Args[p.Implicit:], 0
	return &c
}

func matchValue(p *Pattern, v *LinExpr) (map[string]*LinExpr, bool, error) {
	if p == nil {
		return nil, true, nil
	}
	switch p.Kind {
	case PatWildcard:
		return nil, true, nil
	case PatVar:
		return map[string]*LinExpr{p.Name: v}, true, nil
	case PatLiteral:
		n, err := parseNum(p.Lit)
		if err != nil {
			return nil, false, err
		}
		if !isConstLin(v) {
			return nil, false, errors.New("the scrutinee is not a constant")
		}
		return nil, v.Const == n, nil
	case PatCtor:
		key, ok := singleAtom(v)
		if !ok {
			return nil, false, errors.New("the scrutinee is not a constructor")
		}
		head, args, isApp := splitApp(key)
		if !isApp {
			head, args = key, nil
		}
		if head != p.Name {
			return nil, false, nil
		}
		if len(args) != len(p.Args) {
			return nil, false, errors.New("constructor arity mismatch")
		}
		out := map[string]*LinExpr{}
		for i, a := range p.Args {
			l, err := parseLinText(args[i])
			if err != nil {
				return nil, false, err
			}
			b, ok, err := matchValue(a, l)
			if err != nil || !ok {
				return nil, ok, err
			}
			for k, x := range b {
				out[k] = x
			}
		}
		return out, true, nil
	}
	return nil, false, errors.New("unsupported pattern")
}

// lawIn finds the first instance in goal of an earlier unconditional
// equation's left side, an application pattern.
func (env *proofEnv) lawIn(goal *Formula, name string) (string, *LinExpr, error) {
	d := env.decls[name]
	if d == nil || (d.Kind != "theorem" && d.Kind != "lemma" && d.Kind != "law") || d.Proof == nil {
		return "", nil, fmt.Errorf("core: %s is not a proved law", name)
	}
	if i, ok := env.order[name]; !ok || i >= env.limit {
		return "", nil, fmt.Errorf("core: law %s is not declared before its use", name)
	}
	params := map[string]bool{}
	for _, b := range d.Params {
		if len(predsOf(b.Type)) != 0 {
			return "", nil, fmt.Errorf("core: law %s has refined parameters; it is conditional", name)
		}
		params[b.Name] = true
	}
	for _, c := range d.Contracts {
		if c.Kind == "requires" {
			return "", nil, fmt.Errorf("core: law %s is conditional", name)
		}
	}
	stmt, ok := theoremGoal(d)
	if !ok || stmt.Kind != FormAtom || stmt.Comp != CompEq {
		return "", nil, fmt.Errorf("core: law %s is not an equation", name)
	}
	pattern, ok := singleAtom(stmt.Left)
	if _, _, isApp := splitApp(pattern); !ok || !isApp {
		return "", nil, fmt.Errorf("core: the left side of law %s is not an application", name)
	}
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	keys := make([]string, 0, len(atoms))
	for k := range atoms {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		bind := map[string]*LinExpr{}
		if matchAtom(pattern, k, params, bind) {
			v, err := substLin(stmt.Right, bind)
			if err != nil {
				return "", nil, err
			}
			return k, v, nil
		}
	}
	return "", nil, fmt.Errorf("core: no instance of %s in the goal", pattern)
}

// matchAtom matches an atom pattern whose variables are params.
func matchAtom(pattern, key string, params map[string]bool, bind map[string]*LinExpr) bool {
	if params[pattern] {
		return bindTo(pattern, linAtom(key), bind)
	}
	ph, pargs, ok1 := splitApp(pattern)
	kh, kargs, ok2 := splitApp(key)
	if !ok1 || !ok2 {
		return pattern == key
	}
	if ph != kh || len(pargs) != len(kargs) {
		return false
	}
	for i := range pargs {
		pl, err1 := parseLinText(pargs[i])
		kl, err2 := parseLinText(kargs[i])
		if err1 != nil || err2 != nil {
			return false
		}
		if !matchLin(pl, kl, params, bind) {
			return false
		}
	}
	return true
}

func matchLin(p, v *LinExpr, params map[string]bool, bind map[string]*LinExpr) bool {
	if x, ok := singleAtom(p); ok {
		if params[x] {
			return bindTo(x, v, bind)
		}
		if y, ok := singleAtom(v); ok {
			return matchAtom(x, y, params, bind)
		}
		return false
	}
	// A pattern argument without parameters must be equal.
	vars := map[string]bool{}
	for k := range p.Coeff {
		atomVars(k, vars)
	}
	for x := range vars {
		if params[x] {
			return false
		}
	}
	return sameValue(p, v)
}

func bindTo(x string, v *LinExpr, bind map[string]*LinExpr) bool {
	if old, ok := bind[x]; ok {
		return sameValue(old, v)
	}
	bind[x] = v
	return true
}

// --- induction ---

type indCase struct {
	name string
	goal *Formula
	ctx  *pctx
}

// inductionCases builds the cases of structural induction on x. The motive
// is (H_x ⇒ goal) where H_x are the hypotheses mentioning x.
func (env *proofEnv) inductionCases(goal *Formula, c *pctx, x string) ([]indCase, error) {
	ty, ok := c.vars[x]
	if !ok {
		return nil, fmt.Errorf("core: induction variable %s is not a quantified variable", x)
	}
	var rest, about []*Formula
	for _, h := range c.hyps {
		f, err := decodeFormula(h)
		if err != nil {
			return nil, err
		}
		vars := map[string]bool{}
		formulaVars(f, vars)
		if vars[x] {
			about = append(about, f)
		} else {
			rest = append(rest, f)
		}
	}
	gv := map[string]bool{}
	formulaVars(goal, gv)
	motive := func(val *LinExpr) ([]*Formula, *Formula, error) {
		sub := map[string]*LinExpr{x: val}
		hs := make([]*Formula, len(about))
		for i, h := range about {
			s, err := substFormula(h, sub)
			if err != nil {
				return nil, nil, err
			}
			hs[i] = s
		}
		g, err := substFormula(goal, sub)
		return hs, g, err
	}
	implication := func(val *LinExpr) (*Formula, error) {
		hs, g, err := motive(val)
		if err != nil {
			return nil, err
		}
		return disj(negateFormula(conj(hs...)), g), nil
	}
	base := &pctx{ints: c.ints, vars: c.vars}
	base = base.add(rest...)
	if isNatType(ty) {
		// 0, and n + 1 from n ≥ 0 with the hypothesis at n.
		zh, zg, err := motive(linConstant(0))
		if err != nil {
			return nil, err
		}
		succ := linAtom(x)
		succ.Const = 1
		sh, sg, err := motive(succ)
		if err != nil {
			return nil, err
		}
		ih, err := implication(linAtom(x))
		if err != nil {
			return nil, err
		}
		return []indCase{
			{name: x + " = 0", goal: zg, ctx: base.add(zh...)},
			{name: x + " + 1", goal: sg, ctx: base.add(atomF(linAtom(x), CompGe, linConstant(0)), ih).add(sh...)},
		}, nil
	}
	b := typeBase(ty)
	if b == nil || b.Kind != KCon || len(env.data[b.Name]) == 0 {
		return nil, fmt.Errorf("core: induction on %s needs a Nat or data type, not %s", x, ty)
	}
	var out []indCase
	for _, ctor := range env.data[b.Name] {
		sig := env.k.ctors[ctor]
		fieldTypes, _ := ctorSignature(sig)
		if ci := env.k.ctorInfo[ctor]; ci != nil {
			// The fields at x's type arguments (List (Entry Int Int)'s
			// head is an Entry Int Int, not an a).
			sigma := map[string]*Term{}
			for j, i := range ci.data.params {
				if i < len(b.Args) && j < len(ci.params) {
					sigma[ci.params[j].Name] = b.Args[i]
				}
			}
			for i, ft := range fieldTypes {
				fieldTypes[i] = subst(ft, sigma)
			}
		}
		fields := make([]*LinExpr, len(fieldTypes))
		vars := make(map[string]*Term, len(c.vars)+len(fieldTypes))
		for k, v := range c.vars {
			vars[k] = v
		}
		cc := &pctx{ints: slices.Clip(c.ints), vars: vars, hyps: slices.Clone(base.hyps)}
		var ihs, fieldFacts []*Formula
		for i, ft := range fieldTypes {
			name := x + "$" + strconv.Itoa(i+1)
			fields[i] = linAtom(name)
			vars[name] = ft
			if fs, err := instPreds(predsOf(ft), fields[i], nil); err == nil {
				fieldFacts = append(fieldFacts, fs...)
			}
			if isIntType(ft) {
				cc.ints = append(cc.ints, name)
			}
			if fb := typeBase(ft); fb != nil && fb.Kind == KCon && fb.Name == b.Name {
				ih, err := implication(fields[i])
				if err != nil {
					return nil, err
				}
				ihs = append(ihs, ih)
			}
		}
		val := linAtom(ctor)
		if len(fields) > 0 {
			val = linAtom(appKey(ctor, fields))
		}
		hs, g, err := motive(val)
		if err != nil {
			return nil, err
		}
		cc = cc.add(fieldFacts...).add(ihs...).add(hs...)
		out = append(out, indCase{name: ctor, goal: g, ctx: cc})
	}
	return out, nil
}
