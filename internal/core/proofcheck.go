package core

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"math/big"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/hash"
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
//	              equation, a definitional unfolding of a total function
//	              pure but for allocation, an earlier unconditional law, an
//	              axiom of an array, string or character builtin
//	              (theories.go)), each followed by arithmetic
//	              normalization; the result must be trivially true, or
//	              proved by the closing proof p
//	induction x   structural induction: the kernel builds the motive from
//	              the goal and the hypotheses mentioning x and checks one
//	              case per constructor (0 and n+1 for Nat), with the
//	              induction hypothesis for each recursive field in context
//
// There is no other rule: a proof is never accepted because it restates
// its goal.

// proofEnv is the module the kernel checks proofs in.
type proofEnv struct {
	k         *kenv
	decls     *track.Table[*Decl]
	order     *track.Table[int]
	data      *track.Table[[]string] // data type → constructors in order
	limit     int                    // laws declared before this index are usable
	inline    int                    // depth of method inlining in progress (evalDefinition)
	resolving int                    // depth of match scrutinee calls in evaluation (resolveCall)
	resolved  int                    // calls the current resolution has evaluated (resolveCall)
	// resolve names the scrutinee calls the unfolding in progress
	// evaluates (resolveCall); speculate replaces resolveCall while the
	// proposer chooses them.
	resolve   map[string]bool
	speculate func(gval) ([]gval, error)
	// known equates atoms with constructor applications while unfoldIn
	// evaluates a definition: the context's equations (ctorEquations).
	known map[string]*LinExpr
	// refutes decides, while unfoldIn evaluates a definition, whether the
	// context refutes a case's guard (nil elsewhere): a case evaluation
	// cannot follow is dropped when it does (dropRefuted).
	refutes func(*Formula) bool
}

func newProofEnv(k *kenv, decls []*Decl) *proofEnv { return newProofEnvWith(k, decls, nil) }

// newProofEnvWith is newProofEnv with tables tracked in prints' space
// (none when prints is nil).
func newProofEnvWith(k *kenv, decls []*Decl, p *declPrints) *proofEnv {
	sp := p.sp()
	var declFP func(string, *Decl) track.Fingerprint
	if p != nil {
		declFP = p.decl
	}
	env := &proofEnv{k: k, decls: newTable(sp, tableProofDecls, declFP), order: newTable(sp, tableProofOrder, intPrint),
		data: newTable(sp, tableProofData, textsPrint), limit: len(decls)}
	for i, d := range decls {
		if d.Name == "" {
			continue
		}
		env.decls.Set(d.Name, d)
		env.order.Set(d.Name, i)
		if d.Kind == "data" {
			ctors := make([]string, 0, len(d.Ctors))
			for _, c := range d.Ctors {
				ctors = append(ctors, c.Name)
			}
			env.data.Set(d.Name, append(env.data.At(d.Name), ctors...))
		}
	}
	return env
}

// pctx is the logical context of one goal.
type pctx struct {
	hyps []string
	ints []string
	vars map[string]*Term // universally quantified variables
	// laws are the induction hypotheses of generalized inductions in
	// progress, by name: laws over the generalized variables (lawful.go).
	laws map[string]*lawSig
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
	n := &pctx{hyps: slices.Clip(c.hyps), ints: c.ints, vars: c.vars, laws: c.laws}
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
	n := &pctx{ints: c.ints, vars: c.vars, laws: c.laws}
	for _, x := range c.hyps {
		if x != h {
			n.hyps = append(n.hyps, x)
		}
	}
	return n
}

// inRange reports whether the bounds of l's atoms in c put it in the
// 64-bit range: an integer variable of c.ints lies in it (a Nat one is
// non-negative), as does the length of a string or array variable (no
// longer than an Int counts). It decides the range premises of most
// arguments (n − 1 of a Nat n) without a search.
func (c *pctx) inRange(l *LinExpr) bool {
	lo, hi := big.NewInt(l.Const), big.NewInt(l.Const)
	for k, v := range l.Coeff {
		if v == 0 {
			continue
		}
		var alo, ahi int64
		switch {
		case slices.Contains(c.ints, k):
			alo, ahi = math.MinInt64, math.MaxInt64
			if isNatType(c.vars[k]) {
				alo = 0
			}
		default:
			head, args, ok := splitApp(k)
			if !ok || len(args) != 1 || head != "string_len" && head != "len" {
				return false
			}
			x := args[0]
			ty, known := c.vars[x]
			if !known || len(lengthBound(linAtom(x), ty)) == 0 {
				return false
			}
			alo, ahi = 0, math.MaxInt64
		}
		a, b := new(big.Int).Mul(big.NewInt(v), big.NewInt(alo)), new(big.Int).Mul(big.NewInt(v), big.NewInt(ahi))
		if v < 0 {
			a, b = b, a
		}
		lo.Add(lo, a)
		hi.Add(hi, b)
	}
	return lo.Cmp(big.NewInt(math.MinInt64)) >= 0 && hi.Cmp(big.NewInt(math.MaxInt64)) <= 0
}

// declContext is the context of a theorem: its parameters' refinements
// (a Bool is 0 or 1, a string or array is no longer than an Int counts)
// and its requires clauses.
func declContext(d *Decl) *pctx {
	c := &pctx{vars: map[string]*Term{}}
	for _, b := range d.Params {
		c.vars[b.Name] = b.Type
		c = c.add(varFacts(b.Name, b.Type)...)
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

// varFacts are the facts about a variable x of type ty that a context
// assumes: ty's refinements, 0 or 1 for a Bool, the length bound of a
// string or array. (An Int variable's range is pctx.ints'.)
func varFacts(x string, ty *Term) []*Formula {
	v := linAtom(x)
	fs, err := instPreds(predsOf(ty), v, nil)
	if err != nil {
		fs = nil
	}
	if isBoolType(ty) {
		fs = append(fs, boolRange(v)...)
	}
	return append(fs, lengthBound(v, ty)...)
}

// lengthBound is the range of a string's or array's length: as an Int
// variable lies in the 64-bit range, a String or Array variable is a
// value a program has, whose length is an Int. The logic's terms are not
// bounded so (a concatenation of two long strings is longer), so a law
// assumes it of its parameters and have establishes it of its arguments
// (haveFact), like the range of an integer.
func lengthBound(v *LinExpr, ty *Term) []*Formula {
	b := valueBase(ty)
	if b == nil || b.Kind != KCon {
		return nil
	}
	head := ""
	switch {
	case b.Name == "String" && len(b.Args) == 0:
		head = "string_len"
	case b.Name == "Array" && len(b.Args) == 1:
		head = "len"
	default:
		return nil
	}
	return []*Formula{atomF(appAtom(head, v), CompLe, linConstant(math.MaxInt64))}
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

// checkTheorem checks a theorem declaration's proof by replaying the proof
// term and its certificates. A theorem this process's kernel admitted with
// the same content and environment (theoremKey) is not replayed again
// (theoremmemo.go); no stored answer ever stands in for the check.
func (env *proofEnv) checkTheorem(d *Decl) error {
	if hasModifier(d, modClassLaw) {
		return env.checkClassLaw(d)
	}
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
	if i, ok := env.order.Get(d.Name); ok {
		env.limit = i
	}
	defer func() { env.limit = saved }()
	// A certifying run (search set) neither reads nor fills the memo: it
	// must ask every question to record its answer.
	o := env.k.oracle
	memo := o != nil && o.search == nil
	var key hash.Hash
	if memo {
		outer := o.settled // the check of an enclosing theorem reads this one's too
		key = env.theoremKey(d, env.limit)
		if v, ok := checkedTheorems.Load(key); ok && o.settles(v.([]question)) {
			if outer != nil {
				*outer = append(*outer, v.([]question)...)
			}
			return nil
		}
		settled := &[]question{}
		o.settled = settled
		defer func() {
			o.settled = outer
			if outer != nil {
				*outer = append(*outer, *settled...)
			}
		}()
	}
	if err := env.check(d.Proof, goal, declContext(d), 0); err != nil {
		return err
	}
	if d.LawLHS != nil {
		if err := env.checkLawSides(d, goal); err != nil {
			return err
		}
	}
	if memo {
		checkedTheorems.Store(key, *o.settled)
	}
	return nil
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
		allowed := c.allowed()
		for _, f := range env.contextFacts(goal, c) {
			allowed[f] = true
		}
		return checkCertificateIn(p.Cert, text, allowed)
	case PSimp:
		return env.checkSimp(p, goal, c, depth)
	case PInduction:
		cases, err := env.inductionCases(goal, c, p.Tactic, generalized(p.Formula))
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
	case PDecrease:
		return errors.New("core: a termination proof proves the decrease goals of a function, not a proposition")
	case PHave:
		if len(p.Args) != 1 {
			return errors.New("core: have needs the proof that uses it")
		}
		h, err := env.haveFact(p.Tactic, p.Formula, c)
		if err != nil {
			return err
		}
		return env.check(p.Args[0], goal, c.add(h), depth+1)
	case PIntro:
		if len(p.Args) != 1 {
			return errors.New("core: intro needs the proof of the body")
		}
		body, cc, err := env.introCase(goal, c, p.Tactic)
		if err != nil {
			return err
		}
		return env.check(p.Args[0], body, cc, depth+1)
	}
	return fmt.Errorf("core: unknown proof kind %d", p.Kind)
}

// introCase is the case of ∀-introduction: the universal goal ∀ v ∈ [lo,
// hi], φ becomes φ at the variable x, which must be fresh — no variable,
// declaration, builtin or name in the goal or the hypotheses — with
// lo ≤ x ≤ hi in context.
func (env *proofEnv) introCase(goal *Formula, c *pctx, x string) (*Formula, *pctx, error) {
	if goal.Kind != FormForall || len(goal.Args) != 1 {
		return nil, nil, fmt.Errorf("core: intro proves a universal, not %s", goal)
	}
	if x == "" || isBoundName(x) || strings.ContainsAny(x, "(), +-*%") {
		return nil, nil, fmt.Errorf("core: intro needs a variable name, not %q", x)
	}
	used := map[string]bool{}
	fs := []*Formula{goal}
	for _, h := range c.hyps {
		f, err := decodeFormula(h)
		if err != nil {
			return nil, nil, err
		}
		fs = append(fs, f)
	}
	for _, f := range fs {
		atoms := map[string]bool{}
		formulaAtoms(f, atoms)
		for a := range atoms {
			atomHeads(a, used)
		}
	}
	if _, ok := c.vars[x]; ok || used[x] || env.decls.At(x) != nil || isBuiltinName(x) {
		return nil, nil, fmt.Errorf("core: intro's variable %s is not fresh", x)
	}
	v := linAtom(x)
	body, err := substFormula(goal.Args[0], map[string]*LinExpr{goal.Var: v})
	if err != nil {
		return nil, nil, err
	}
	vars := maps.Clone(c.vars)
	vars[x] = con("Int")
	cc := &pctx{hyps: c.hyps, ints: c.ints, vars: vars, laws: c.laws}
	var bounds []*Formula
	if goal.Left != nil {
		bounds = append(bounds, atomF(cloneLin(goal.Left), CompLe, cloneLin(v)))
	}
	if goal.Right != nil {
		bounds = append(bounds, atomF(cloneLin(v), CompLe, cloneLin(goal.Right)))
	}
	return body, cc.add(bounds...), nil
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
	stepTheory = "theory" // a builtin's axioms (theories.go) at the application Goal names
)

func (env *proofEnv) checkSimp(p *Proof, goal *Formula, c *pctx, depth int) error {
	cur := goal
	for i, step := range p.Args {
		if step == nil || step.Kind != PRewrite {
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
		return env.contextSimplify(goal, c), nil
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
		// The step's arguments name the scrutinee calls it resolves.
		resolve := make(map[string]bool, len(step.Args))
		for _, r := range step.Args {
			if r == nil || r.Kind != PRewrite || r.Tactic != stepUnfold || r.Goal == "" {
				return nil, errors.New("core: an unfold step's arguments name the calls it resolves")
			}
			resolve[r.Goal] = true
		}
		key, alts, err := env.unfoldIn(goal, step.Formula, c, step.Goal, resolve)
		if err != nil {
			return nil, err
		}
		return env.splitAt(goal, key, alts, c)
	case stepTheory:
		return env.theoryRewrite(goal, c, step.Goal)
	case stepLaw:
		val, err := env.lawIn(goal, step.Formula, step.Goal, c)
		if err != nil {
			return nil, err
		}
		return substFormula(goal, map[string]*LinExpr{step.Goal: val})
	}
	return nil, fmt.Errorf("core: unknown rewrite step %q", step.Tactic)
}

// splitAt is goal with the atom key replaced by its value under each of
// the exhaustive cases alts: ⋀ (¬guard ∨ goal[key := value]). Each case is
// simplified under its guard and the hypotheses, so conditions the case
// already decides do not split it again.
func (env *proofEnv) splitAt(goal *Formula, key string, alts []gval, c *pctx) (*Formula, error) {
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
	return env.contextSimplify(conj(parts...), c), nil
}

// unfoldable reports whether a function's definition is an equation of the
// logic: it is total, terminating (Check proves termination of every total
// function) and pure but for allocation, which changes no value.
func (env *proofEnv) unfoldable(name string) (*Decl, error) {
	d := env.decls.At(name)
	if d == nil || d.Kind != "fn" || d.Body == nil {
		return nil, fmt.Errorf("core: %s is not a function with a definition", name)
	}
	if d.isPartial() || d.Effect.Tail != "" || slices.ContainsFunc(d.Effect.Labels, func(l string) bool { return l != "alloc" }) {
		return nil, fmt.Errorf("core: %s is partial or effectful; its definition is not an equation", name)
	}
	if slices.Contains(d.Modifiers, "instance") {
		// An instance stays a name: its methods are reached through it
		// (methodCall), and atoms compare it by name.
		return nil, fmt.Errorf("core: %s is an instance", name)
	}
	return d, nil
}

// unfoldIn unfolds the application at of fn in goal, the one the step
// names (findUnfold chooses it), evaluating the scrutinee calls resolve
// names (resolveCall): the cases of the definition, but for one that
// does not evaluate where the hypotheses (and the result refinements of
// the applied functions) refute its guard (dropRefuted). It unfolds
// whatever its cases: the definition of a total function is an equation.
func (env *proofEnv) unfoldIn(goal *Formula, fn string, c *pctx, at string, resolve map[string]bool) (string, []gval, error) {
	if _, err := env.unfoldable(fn); err != nil {
		return "", nil, err
	}
	saved, savedResolve, savedRefutes := env.known, env.resolve, env.refutes
	defer func() { env.known, env.resolve, env.refutes = saved, savedResolve, savedRefutes }()
	env.resolve = resolve
	if info, _, _, ok := projectionOf(env.k, fn); ok && info.class {
		return env.unfoldMethod(goal, fn, at)
	}
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	head, _, isApp := splitApp(at)
	if !isApp {
		head = at
	}
	if !atoms[at] || head != fn {
		return "", nil, fmt.Errorf("core: no application %q of %s to unfold", at, fn)
	}
	body, bind, err := env.callDefinition(at)
	if err != nil {
		return "", nil, err
	}
	env.known = env.ctorEquations(c)
	var facts []string
	env.refutes = func(guard *Formula) bool {
		g, err := canonText(negateFormula(guard))
		if err != nil {
			return false
		}
		if facts == nil {
			facts = env.knownFacts(goal, c)
		}
		return env.k.oracle.proves(g, facts)
	}
	alts, err := env.evalDefinition(body, bind)
	if err != nil {
		return "", nil, fmt.Errorf("core: cannot unfold %s: %w", at, err)
	}
	return at, alts, nil
}

// ctorEquations are the hypotheses of c equating an atom with a
// constructor application (o = Some(o$1) after cases on o where o stands
// for indexFrom(…)), by the atom: under them a match on the atom takes
// the constructor's arm.
func (env *proofEnv) ctorEquations(c *pctx) map[string]*LinExpr {
	ctor := func(key string) bool {
		head, _, isApp := splitApp(key)
		if !isApp {
			head = key
		}
		return env.k.ctors.At(head) != nil
	}
	var out map[string]*LinExpr
	for _, h := range c.hyps {
		hf, err := decodeFormula(h)
		if err != nil {
			continue
		}
		for _, f := range conjuncts(hf, nil) {
			if f.Kind != FormAtom || f.Comp != CompEq {
				continue
			}
			d := cloneLin(f.Left)
			if addLinChecked(d, f.Right, -1) != nil || d.Const != 0 {
				continue
			}
			var keys []string
			for k, v := range d.Coeff {
				if v != 0 {
					keys = append(keys, k)
				}
			}
			if len(keys) != 2 || d.Coeff[keys[0]] != -d.Coeff[keys[1]] || d.Coeff[keys[0]] != 1 && d.Coeff[keys[0]] != -1 {
				continue
			}
			for i, k := range keys {
				if other := keys[1-i]; ctor(k) && !ctor(other) {
					if out == nil {
						out = map[string]*LinExpr{}
					}
					out[other] = linAtom(k)
				}
			}
		}
	}
	return out
}

// contextSimplify replaces every comparison of f that its context
// decides by true or false: the hypotheses, and, inside a conjunction or
// disjunction, the other operands (B is simplified under A in A ∧ B, and
// under ¬A in A ∨ B). Each decision is a certified proof by the
// arithmetic procedures, so the result is equivalent to f under the
// hypotheses. The traversal is deterministic: the kernel replays it.
func (env *proofEnv) contextSimplify(f *Formula, c *pctx) *Formula {
	s := &simplifier{memo: map[string]int8{}, oracle: env.k.oracle}
	return s.simplify(f, env.knownFacts(f, c), nil)
}

// knownFacts are what holds in the context c of f: its hypotheses and the
// result facts of f's applications.
func (env *proofEnv) knownFacts(f *Formula, c *pctx) []string {
	return append(slices.Clone(c.hyps), env.resultFacts(f, c)...)
}

// contextFacts are the result facts (resultFacts) of the applications a
// goal and the hypotheses of its context mention, which a certificate may
// assume besides the hypotheses.
func (env *proofEnv) contextFacts(goal *Formula, c *pctx) []string {
	fs := []*Formula{goal}
	for _, h := range c.hyps {
		if f, err := decodeFormula(h); err == nil {
			fs = append(fs, f)
		}
	}
	return env.resultFacts(conj(fs...), c)
}

// resultFacts are the result refinements of the functions a formula
// applies, at their arguments (a Nat-valued projection is non-negative, a
// Bool is 0 or 1): a total function returns a value of its result type
// when its arguments are values of its parameters' types and its
// requires clauses hold, which each fact takes as its premises (valid;
// none for a variable of the context c at its own type). A function
// some argument of which is not expressibly such a value states no fact
// there. The builtins' facts and the distinctness of string literals
// (theories.go) join them.
func (env *proofEnv) resultFacts(f *Formula, c *pctx) []string {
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
		d := env.decls.At(head)
		if d == nil {
			out = append(out, builtinFacts(head, key, args)...)
			continue
		}
		if d.Kind != "fn" || d.Result == nil {
			continue
		}
		tvars := map[string]bool{}
		var params []*Binding
		for _, b := range d.Params {
			if b.Mult == ir.Erased {
				tvars[b.Name] = true
			} else {
				params = append(params, b)
			}
		}
		// A function whose result is a function (a class projection: the
		// method's type) is applied further; its value is the final
		// result's, its further arguments the method's.
		result, extra := d.Result, len(args)-len(params)
		for ; extra > 0; extra-- {
			b, rest, ok := piHead(unwrapComputation(result))
			if !ok {
				break
			}
			if b.Implicit {
				tvars[b.Name] = true
				extra++
			} else {
				params = append(params, b)
			}
			result = rest
		}
		if extra != 0 {
			continue
		}
		sub, guard, ok := env.callPremises(d, params, args, tvars, c)
		if !ok {
			continue
		}
		var preds []pred
		if result == d.Result {
			preds = predsOf(d.Result)
		}
		switch {
		case isNatType(result):
			preds = append(preds, pred{v: "$v", f: atomF(linAtom("$v"), CompGe, linConstant(0))})
		case isBoolType(result):
			// A Bool is 1 (true) or 0 (false).
			preds = append(preds, pred{v: "$v", f: atomF(linAtom("$v"), CompGe, linConstant(0))},
				pred{v: "$v", f: atomF(linAtom("$v"), CompLe, linConstant(1))})
		}
		fs, err := instPreds(preds, linAtom(key), sub)
		if err != nil {
			continue
		}
		var premise *Formula
		if len(guard) > 0 {
			premise = negateFormula(conj(guard...))
		}
		for _, g := range fs {
			if premise != nil {
				g = disj(premise, g)
			}
			if t, err := canonText(g); err == nil {
				out = append(out, t)
			}
		}
	}
	return append(out, literalFacts(atoms)...)
}

// callPremises are the premises (valid) under which the call of d at args
// is a program's: each argument a value of its parameter's type (params,
// with tvars its type variables), each requires clause of d true. sub
// binds the parameters to the arguments; ok is false when a premise is
// not expressible.
func (env *proofEnv) callPremises(d *Decl, params []*Binding, args []string, tvars map[string]bool, c *pctx) (map[string]*LinExpr, []*Formula, bool) {
	sub := make(map[string]*LinExpr, len(params))
	tsub := map[string]*Term{}
	var guard []*Formula
	for i, b := range params {
		l, err := parseLinText(args[i])
		if err != nil {
			return nil, nil, false
		}
		bt, err := paramType(b.Type, sub)
		if err != nil {
			return nil, nil, false
		}
		ps, ok := env.valid(l, bt, tvars, tsub, c)
		if !ok {
			return nil, nil, false
		}
		guard = append(guard, ps...)
		sub[b.Name] = l
	}
	for _, ct := range d.Contracts {
		if ct.Kind != "requires" || ct.Formula == nil {
			continue
		}
		f, err := substFormula(ct.Formula, sub)
		if err != nil {
			return nil, nil, false
		}
		guard = append(guard, f)
	}
	out := guard[:0]
	for _, g := range guard {
		if !trivial(g) {
			out = append(out, g)
		}
	}
	return sub, out, true
}

type simplifier struct {
	memo   map[string]int8 // decided atom under a context: 1 true, -1 false, 0 open
	oracle *oracle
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
			case s.oracle.proves(text, ctx):
				v = 1
			case nerr == nil && s.oracle.proves(neg, ctx):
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
			for _, k := range conjuncts(known, nil) {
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

// conjuncts appends the operands of f's nested conjunctions (f itself
// when it is not one) to out.
func conjuncts(f *Formula, out []*Formula) []*Formula {
	if f.Kind != FormAnd {
		return append(out, f)
	}
	for _, a := range f.Args {
		out = conjuncts(a, out)
	}
	return out
}

// maxInline bounds nested method inlining.
const maxInline = 8

// methodCall reduces a class projection of a known instance applied to
// arguments (atoms: the instance first) to the instance's field applied
// to the rest: the instance's method (applied to the instance's own
// arguments first), or for a superclass projection the superclass
// instance. A known instance is an instance declaration applied to its
// runtime arguments (only one without them unless params), or a
// superclass projection of one. Definitions keep a method call of an
// instance with parameters as it is (its recursion stays folded); simp
// unfolds it (unfoldMethod).
func (pe *proofEnv) methodCall(head string, args []*LinExpr, params bool) (string, []*LinExpr) {
	info, ci, i, ok := projectionOf(pe.k, head)
	if !ok || !info.class || len(args) == 0 {
		return head, args
	}
	inst, single := singleAtom(pe.reduceInstance(args[0]))
	if !single {
		return head, args
	}
	name, texts, isApp := splitApp(inst)
	if !isApp {
		name = inst
	}
	d := pe.decls.At(name)
	if d == nil || !slices.Contains(d.Modifiers, "instance") || d.Body == nil || len(d.Params) != 0 && !params && !ci.fields[i].Instance {
		return head, args
	}
	b := d.Body
	if b.Kind != KApp || len(b.Args) != 1+len(ci.params)+len(ci.fields) || b.Args[0].Kind != KVar || b.Args[0].Name != ci.name {
		return head, args
	}
	instArgs, err := linArgs(texts)
	if err != nil {
		return head, args
	}
	bind, ok := bindRuntime(d.Params, instArgs)
	if !ok {
		return head, args
	}
	f := b.Args[1+len(ci.params)+i]
	switch {
	case f.Kind == KVar:
		if v, ok := bind[f.Name]; ok {
			x, single := singleAtom(v)
			if !single {
				return head, args
			}
			return x, args[1:]
		}
		if len(bind) != 0 || slices.ContainsFunc(d.Params, func(p *Binding) bool { return p.Name == f.Name }) {
			return head, args
		}
		return f.Name, args[1:]
	case f.Kind == KApp && len(f.Args) > 0 && f.Args[0].Kind == KVar:
		h := f.Args[0].Name
		erased := pe.erasedArgs(h)
		var out []*LinExpr
		for k, a := range f.Args[1:] {
			if k < len(erased) && erased[k] {
				continue
			}
			vs, err := pe.evalDefinition(a, bind)
			if err != nil || len(vs) != 1 || vs[0].guard != nil {
				return head, args
			}
			out = append(out, vs[0].val)
		}
		return h, append(out, args[1:]...)
	}
	return head, args
}

// reduceInstance reduces the superclass projections of known instances in
// an instance atom (Ord.toEq(ordInt) is eqInt).
func (pe *proofEnv) reduceInstance(l *LinExpr) *LinExpr {
	for range maxInline {
		x, single := singleAtom(l)
		if !single {
			return l
		}
		head, texts, isApp := splitApp(x)
		if !isApp || len(texts) != 1 {
			return l
		}
		info, ci, i, ok := projectionOf(pe.k, head)
		if !ok || !info.class || !ci.fields[i].Instance {
			return l
		}
		arg, err := parseLinText(texts[0])
		if err != nil {
			return l
		}
		h, rest := pe.methodCall(head, []*LinExpr{arg}, true)
		if h == head {
			return l
		}
		if len(rest) == 0 {
			l = linAtom(h)
		} else {
			l = linAtom(appKey(h, rest))
		}
	}
	return l
}

// inlinable is the definition of an instance's method or a class default,
// which evalDefinition evaluates in place.
func (pe *proofEnv) inlinable(name string) *Decl {
	d := pe.decls.At(name)
	if d == nil || d.Kind != "fn" || d.Body == nil || d.isPartial() || len(d.Effect.Labels) != 0 {
		return nil
	}
	if strings.HasSuffix(name, ".default") {
		return d
	}
	if j := strings.LastIndexByte(name, '.'); j > 0 {
		if inst := pe.decls.At(name[:j]); inst != nil && slices.Contains(inst.Modifiers, "instance") {
			return d
		}
	}
	return nil
}

// inlineMethod evaluates the application of h to args as h's definition
// when h is inlinable; ok is false when it is not, or the definition
// does not evaluate there.
func (pe *proofEnv) inlineMethod(h string, args []*LinExpr) ([]gval, bool) {
	d := pe.inlinable(h)
	if d == nil || pe.inline >= maxInline {
		return nil, false
	}
	bind, ok := bindRuntime(d.Params, args)
	if !ok {
		return nil, false
	}
	pe.inline++
	vs, err := pe.evalDefinition(d.Body, bind)
	pe.inline--
	return vs, err == nil
}

// bindRuntime binds a function's runtime (non-erased) parameters to the
// arguments of an atom applying it, which carries only those; ok is false
// when their numbers differ.
func bindRuntime(params []*Binding, args []*LinExpr) (map[string]*LinExpr, bool) {
	bind := make(map[string]*LinExpr, len(args))
	n := 0
	for _, b := range params {
		if b.Mult == ir.Erased {
			continue
		}
		if n == len(args) {
			return nil, false
		}
		bind[b.Name] = args[n]
		n++
	}
	return bind, n == len(args)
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
// them. env, never nil, binds the parameters.
func (pe *proofEnv) evalDefinition(t *Term, env map[string]*LinExpr) ([]gval, error) {
	if t == nil {
		return nil, errors.New("missing term")
	}
	one := func(v *LinExpr) []gval { return []gval{{val: v}} }
	switch t.Kind {
	case KLit:
		l, err := literalLin(t)
		if err != nil {
			return nil, err
		}
		return one(l), nil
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
		return pe.eachCase(vs, func(v gval) ([]gval, error) {
			inner := maps.Clone(env)
			inner[t.Binds[0].Name] = v.val
			return pe.evalDefinition(t.Args[1], inner)
		})
	case KPrim:
		if head, ok := floatPrimHead[t.Name]; ok && head == floatNeg && len(t.Args) == 1 {
			as, err := pe.evalDefinition(t.Args[0], env)
			if err != nil {
				return nil, err
			}
			out := make([]gval, len(as))
			for i, a := range as {
				out[i] = gval{a.guard, floatApp(floatNeg, a.val)}
			}
			return out, nil
		}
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
		fop, isFloatComp := floatPrimComp[t.Name]
		fhead, isFloatOp := floatPrimHead[t.Name]
		var out []gval
		for _, a := range as {
			for _, b := range bs {
				guard := guardAnd(a.guard, b.guard)
				switch {
				case isFloatOp:
					out = append(out, gval{guard, floatApp(fhead, a.val, b.val)})
				case isFloatComp:
					out = append(out, truthCases(guard, floatCompare(a.val, fop, b.val))...)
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
				case t.Name == "/" || t.Name == "%" || t.Name == DivUnchecked || t.Name == ModUnchecked:
					// Truncating division (theories.go divValue, divFacts).
					v, err := divValue(a.val, b.val, t.Name == "%" || t.Name == ModUnchecked)
					if err != nil {
						return nil, err
					}
					out = append(out, gval{guard, v})
				case isComp:
					out = append(out, truthCases(guard, atomF(cloneLin(a.val), op, cloneLin(b.val)))...)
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
		return pe.eachCase(cs, func(c gval) ([]gval, error) {
			if isConstLin(c.val) {
				branch := t.Args[2]
				if c.val.Const != 0 {
					branch = t.Args[1]
				}
				return pe.evalDefinition(branch, env)
			}
			// A Bool the arguments do not decide (a call): its cases are
			// true (non-zero) and false (zero).
			var out []gval
			for i, cond := range []*Formula{atomF(c.val, CompNe, linConstant(0)), atomF(c.val, CompEq, linConstant(0))} {
				bs, err := pe.evalDefinition(t.Args[1+i], env)
				if err != nil {
					if pe.dropRefuted(guardAnd(c.guard, cond)) {
						continue
					}
					return nil, err
				}
				for _, b := range bs {
					out = append(out, gval{guardAnd(cond, b.guard), b.val})
				}
			}
			return out, nil
		})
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
		head := logicalBuiltin(t.Args[0].Name)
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
			h, args := pe.methodCall(head, args, false)
			if vs, ok := pe.inlineMethod(h, args); ok {
				// A class method of a known instance is evaluated as the
				// instance's definition (so `le x y` at Int is x ≤ y).
				for _, v := range vs {
					out = append(out, gval{guardAnd(alts[i].guard, v.guard), v.val})
				}
				continue
			}
			key := h
			if len(args) > 0 {
				key = appKey(h, args)
			}
			if v, ok := pe.evalBuiltin(key); ok {
				// A builtin its axioms decide here (a literal's length).
				out = append(out, gval{alts[i].guard, v})
				continue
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
		var resolved []gval
		for _, s := range ss {
			if key, ok := singleAtom(s.val); ok {
				if v, ok := pe.known[key]; ok {
					// The context equates the scrutinee with a
					// constructor application (cases on a variable
					// standing for it): the match takes that arm.
					resolved = append(resolved, gval{s.guard, cloneLin(v)})
					continue
				}
			}
			rs, err := pe.resolveCall(s)
			if err != nil {
				return nil, err
			}
			resolved = append(resolved, rs...)
		}
		var out []gval
		for _, s := range resolved {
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
				inner := maps.Clone(env)
				maps.Copy(inner, bound)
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

// literalLin is a literal's value in the logic: a Bool is 1 or 0, a Char
// its code point, a Float its bits (floats.go), a String its atom
// (theories.go).
func literalLin(t *Term) (*LinExpr, error) {
	switch t.Name {
	case "bool":
		if t.Text == "true" {
			return linConstant(1), nil
		}
		return linConstant(0), nil
	case "string":
		return linAtom(stringAtom(t.Text)), nil
	case "char":
		return linConstant(int64(t.Value)), nil
	case "float":
		bits, err := floatLiteral(t.Text)
		if err != nil {
			return nil, err
		}
		return linConstant(bits), nil
	}
	n, err := parseNum(t.Text)
	if err != nil {
		return nil, err
	}
	return linConstant(n), nil
}

// truthCases is the Bool value (1 or 0) of the comparison f where guard
// holds: one case when the logic decides f, else one under f and one
// under its negation.
func truthCases(guard, f *Formula) []gval {
	if v, known := formulaValue(f); known {
		n := int64(0)
		if v {
			n = 1
		}
		return []gval{{guard, linConstant(n)}}
	}
	return []gval{{guardAnd(guard, f), linConstant(1)}, {guardAnd(guard, negateFormula(f)), linConstant(0)}}
}

func capCases(out []gval) ([]gval, error) {
	if len(out) > maxUnfoldCases {
		return nil, errors.New("too many cases")
	}
	return out, nil
}

// eachCase evaluates then under each case of vs: each case then yields
// holds where its guard and the case's do. A case then cannot evaluate is
// dropped where the context refutes its guard (dropRefuted).
func (pe *proofEnv) eachCase(vs []gval, then func(gval) ([]gval, error)) ([]gval, error) {
	var out []gval
	for _, v := range vs {
		bs, err := then(v)
		if err != nil {
			if pe.dropRefuted(v.guard) {
				continue
			}
			return nil, err
		}
		for _, b := range bs {
			out = append(out, gval{guardAnd(v.guard, b.guard), b.val})
		}
	}
	return capCases(out)
}

// dropRefuted reports whether unfoldIn's context refutes guard, the part
// of a case's condition known where its evaluation failed (a match on a
// call the logic does not decide, in a branch the context rules out). The
// case is then left out of the unfolding, as splitAt's simplification
// drops a case it refutes: the guard the case's alternatives would carry
// includes this one, so none of them holds there. Nothing is dropped in
// a scrutinee call resolveCall evaluates: the proposer names only calls
// that evaluate without it, and leaves the others calls.
func (pe *proofEnv) dropRefuted(guard *Formula) bool {
	return guard != nil && pe.refutes != nil && pe.resolving == 0 && pe.refutes(guard)
}

// maxResolve bounds the calls one resolution evaluates in all: a call's
// cases may apply the function again more than once each, so a bound on
// the depth alone leaves the work exponential.
const maxResolve = 32

// resolveCall evaluates a match's scrutinee that is a call the unfold
// step names (resolve) to the cases of the called function's definition,
// a case whose value is again a named call resolved alike, so the match
// selects its arm; one resolution evaluates at most maxResolve calls.
// Which calls to name is the proposer's choice: while it proposes a step,
// its search (speculate: speculativeResolution, tactics.go) stands in.
func (pe *proofEnv) resolveCall(s gval) ([]gval, error) {
	if pe.speculate != nil {
		return pe.speculate(s)
	}
	key, ok := singleAtom(s.val)
	if !ok || !pe.resolve[key] {
		return []gval{s}, nil
	}
	body, bind, err := pe.callDefinition(key)
	if err != nil {
		return nil, err
	}
	if pe.resolving == 0 {
		pe.resolved = 0
	}
	if pe.resolved >= maxResolve {
		return nil, fmt.Errorf("core: resolving %s evaluates more than %d calls", key, maxResolve)
	}
	pe.resolving++
	pe.resolved++
	defer func() { pe.resolving-- }()
	vs, err := pe.evalDefinition(body, bind)
	if err != nil {
		return nil, fmt.Errorf("core: cannot resolve %s: %w", key, err)
	}
	var out []gval
	for _, v := range vs {
		rs, err := pe.resolveCall(gval{guardAnd(s.guard, v.guard), v.val})
		if err != nil {
			return nil, err
		}
		out = append(out, rs...)
	}
	return capCases(out)
}

// callDefinition is the definition of the function the call key applies,
// which must be an equation of the logic (unfoldable), with its
// parameters bound to the call's arguments.
func (pe *proofEnv) callDefinition(key string) (*Term, map[string]*LinExpr, error) {
	head, texts, isApp := splitApp(key)
	if !isApp {
		head = key
	}
	d, err := pe.unfoldable(head)
	if err != nil {
		return nil, nil, err
	}
	args, err := linArgs(texts)
	if err != nil {
		return nil, nil, err
	}
	bind, ok := bindRuntime(d.Params, args)
	if !ok {
		return nil, nil, fmt.Errorf("core: %s does not apply %s to its arguments", key, head)
	}
	return d.Body, bind, nil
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

// lawIn rewrites with an unconditional equation among the laws have may
// instantiate (lawSignature) whose left side, an application pattern,
// matches the application at of goal the step names (findLaw chooses
// it); it returns the instance of the right side.
func (env *proofEnv) lawIn(goal *Formula, name, at string, c *pctx) (*LinExpr, error) {
	sig, err := env.lawSignature(name, c)
	if err != nil {
		return nil, err
	}
	params := map[string]bool{}
	for _, b := range sig.params {
		if len(predsOf(b.Type)) != 0 || isPropParam(b.Type) {
			return nil, fmt.Errorf("core: law %s has refined or proposition parameters; it is conditional", name)
		}
		params[b.Name] = true
	}
	if len(sig.requires) != 0 {
		return nil, fmt.Errorf("core: law %s is conditional", name)
	}
	stmt := sig.stmt
	if stmt.Kind != FormAtom || stmt.Comp != CompEq {
		return nil, fmt.Errorf("core: law %s is not an equation", name)
	}
	pattern, ok := singleAtom(stmt.Left)
	if _, _, isApp := splitApp(pattern); !ok || !isApp {
		return nil, fmt.Errorf("core: the left side of law %s is not an application", name)
	}
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	bind := map[string]*LinExpr{}
	if !atoms[at] || !matchAtom(pattern, at, params, bind) || !env.lawfulBinding(sig.params, bind, c) {
		return nil, fmt.Errorf("core: %q in the goal is no instance of %s", at, pattern)
	}
	if err := env.lawArguments(sig, bind, goal, c); err != nil {
		return nil, fmt.Errorf("core: %s at %q: %w", name, at, err)
	}
	return substLin(stmt.Right, bind)
}

// lawArguments checks that the values bind gives a law's parameters are
// values of their types (valid): the law's proof assumed it of its
// variables (an Int in range, a string's length an Int, a data value's
// fields a program's), so the context must prove it of a rewrite's. A
// builtin axiom holds of every value of the logic and needs none of it.
func (env *proofEnv) lawArguments(sig *lawSig, bind map[string]*LinExpr, goal *Formula, c *pctx) error {
	if sig.axiom {
		return nil
	}
	sub := map[string]*LinExpr{}
	tsub := map[string]*Term{}
	var premises []*Formula
	for _, b := range sig.params {
		if sig.tvars[b.Name] {
			continue
		}
		v, ok := bind[b.Name]
		if !ok {
			continue
		}
		bt, err := paramType(b.Type, sub)
		if err != nil {
			return err
		}
		ps, ok := env.valid(v, bt, sig.tvars, tsub, c)
		if !ok {
			return fmt.Errorf("%s is not a value of %s that a program has", v, bt)
		}
		premises = append(premises, ps...)
		sub[b.Name] = v
	}
	if len(premises) == 0 {
		return nil
	}
	facts := env.knownFacts(conj(append([]*Formula{goal}, premises...)...), c)
	for _, p := range premises {
		if trivial(p) {
			continue
		}
		t, err := canonText(p)
		if err != nil {
			return err
		}
		if !env.k.oracle.proves(t, facts) {
			return fmt.Errorf("the context does not prove %s of its argument", t)
		}
	}
	return nil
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
// is (H ⇒ goal) where H are the hypotheses mentioning x or a generalized
// variable. Without generalized variables the induction hypothesis of a
// recursive field r is the motive at r; with them, it is the law
// ih$r over them (∀ gen, H[x := r] ⇒ goal[x := r]), which have
// instantiates.
func (env *proofEnv) inductionCases(goal *Formula, c *pctx, x string, gen []string) ([]indCase, error) {
	ty, ok := c.vars[x]
	if !ok {
		return nil, fmt.Errorf("core: induction variable %s is not a quantified variable", x)
	}
	genParams := make([]*Binding, len(gen))
	for i, g := range gen {
		gt, ok := c.vars[g]
		if !ok || g == x || slices.Contains(gen[:i], g) {
			return nil, fmt.Errorf("core: induction on %s cannot generalize %s: it is not another quantified variable", x, g)
		}
		genParams[i] = &Binding{Name: g, Type: gt, Mult: ir.Unrestricted}
	}
	var rest, about []*Formula
	for _, h := range c.hyps {
		f, err := decodeFormula(h)
		if err != nil {
			return nil, err
		}
		vars := map[string]bool{}
		formulaVars(f, vars)
		if vars[x] || slices.ContainsFunc(gen, func(g string) bool { return vars[g] }) {
			about = append(about, f)
		} else {
			rest = append(rest, f)
		}
	}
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
	// hypothesis adds the induction hypothesis at val (the recursive
	// field named field) to cc.
	hypothesis := func(cc *pctx, field string, val *LinExpr) (*pctx, error) {
		if len(gen) == 0 {
			ih, err := implication(val)
			if err != nil {
				return nil, err
			}
			return cc.add(ih), nil
		}
		hs, g, err := motive(val)
		if err != nil {
			return nil, err
		}
		laws := make(map[string]*lawSig, len(cc.laws)+1)
		for k, v := range cc.laws {
			laws[k] = v
		}
		laws["ih$"+field] = &lawSig{params: genParams, tvars: map[string]bool{}, requires: hs, stmt: g}
		n := *cc
		n.laws = laws
		return &n, nil
	}
	// lawsAt are the laws of the context (the hypotheses of enclosing
	// inductions) at x = val, as its hypotheses are.
	lawsAt := func(val *LinExpr) (map[string]*lawSig, error) {
		if len(c.laws) == 0 {
			return c.laws, nil
		}
		sub := map[string]*LinExpr{x: val}
		out := make(map[string]*lawSig, len(c.laws))
		for k, l := range c.laws {
			if slices.ContainsFunc(l.params, func(b *Binding) bool { return b.Name == x }) {
				out[k] = l // x is the law's own variable
				continue
			}
			n := *l
			n.requires = make([]*Formula, len(l.requires))
			var err error
			for i, r := range l.requires {
				if n.requires[i], err = substFormula(r, sub); err != nil {
					return nil, err
				}
			}
			if n.stmt, err = substFormula(l.stmt, sub); err != nil {
				return nil, err
			}
			out[k] = &n
		}
		return out, nil
	}
	base := &pctx{ints: c.ints, vars: c.vars, laws: c.laws}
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
		zero, err := lawsAt(linConstant(0))
		if err != nil {
			return nil, err
		}
		next, err := lawsAt(succ)
		if err != nil {
			return nil, err
		}
		zctx, sctx := *base, *base
		zctx.laws, sctx.laws = zero, next
		succCtx, err := hypothesis(sctx.add(atomF(linAtom(x), CompGe, linConstant(0))), x, linAtom(x))
		if err != nil {
			return nil, err
		}
		return []indCase{
			{name: x + " = 0", goal: zg, ctx: zctx.add(zh...)},
			{name: x + " + 1", goal: sg, ctx: succCtx.add(sh...)},
		}, nil
	}
	b := typeBase(ty)
	if b == nil || b.Kind != KCon || len(env.data.At(b.Name)) == 0 {
		return nil, fmt.Errorf("core: induction on %s needs a Nat or data type, not %s", x, ty)
	}
	var out []indCase
	for _, ctor := range env.data.At(b.Name) {
		sig := env.k.ctors.At(ctor)
		fieldTypes, _ := ctorSignature(sig)
		if ci := env.k.ctorInfo.At(ctor); ci != nil {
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
		cc := &pctx{ints: slices.Clip(c.ints), vars: vars, hyps: slices.Clone(base.hyps), laws: c.laws}
		var recursive []int
		var fieldFacts []*Formula
		// x is a value a program has (have and law rewrites establish it
		// of the arguments they instantiate a law at: valid), so its
		// fields are: an Int field is in the 64-bit range, a string or
		// array no longer than an Int counts.
		for i, ft := range fieldTypes {
			name := x + "$" + strconv.Itoa(i+1)
			fields[i] = linAtom(name)
			vars[name] = ft
			fieldFacts = append(fieldFacts, varFacts(name, ft)...)
			if isIntType(ft) {
				cc.ints = append(cc.ints, name)
			}
			if fb := typeBase(ft); fb != nil && fb.Kind == KCon && fb.Name == b.Name {
				recursive = append(recursive, i)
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
		if cc.laws, err = lawsAt(val); err != nil {
			return nil, err
		}
		cc = cc.add(fieldFacts...)
		for _, i := range recursive {
			name := x + "$" + strconv.Itoa(i+1)
			if cc, err = hypothesis(cc, name, fields[i]); err != nil {
				return nil, err
			}
		}
		cc = cc.add(hs...)
		out = append(out, indCase{name: ctor, goal: g, ctx: cc})
	}
	return out, nil
}
