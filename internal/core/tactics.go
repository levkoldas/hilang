package core

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/hash"
	"hilang/internal/solver"
	"hilang/internal/syntax"
)

// Tactics build proof terms; the kernel (proofcheck.go) checks them. A
// tactic block runs left to right: induction splits the goal and the
// remaining tactics prove every case; simp rewrites the goal and, unless
// it is closed, passes the rewritten goal on; refl, assumption and the
// arithmetic deciders close it and must come last. The deciders differ
// in what they search for (prover.go); every certificate they produce is
// replayed by the same kernel:
//
//	linarith  Farkas refutations over ℚ: linear arithmetic over an
//	          ordered field, integrality used only to tighten strict
//	          comparisons (2·x ≠ 1 is beyond it)
//	omega     linear integer arithmetic, complete (cuts, splits, the
//	          Omega test); universal hypotheses are not instantiated
//	smt       an external solver (z3, cvc5) decides the goal: a
//	          counterexample is reported, and an unsat core focuses the
//	          in-process search for the certificate the kernel replays;
//	          without an installed solver the tactic fails
//	cegis     the automatic procedure with counterexample-guided
//	          instantiation of universal hypotheses, reporting the model
//	          that survives every instance
//
// A goal with no tactics left is proved automatically: by normalization,
// a hypothesis, the automatic decision procedure (omega with quantifier
// instantiation by E-matching, congruence and product lemmas),
// simplification and case analysis. A declaration's proof_budget bounds
// the search steps all of this takes (each tactic, rewrite attempt and
// refutation node is one step).

const maxSimpSteps = 128

type tacticProver struct {
	env    *proofEnv
	source hash.Hash
	// shared is set while the script after an induction runs on each of
	// its cases: a case its tactics close early does not need the rest.
	shared bool
	// splits is the depth of automatic case analyses in progress.
	splits int
	// budget counts the search steps left under the declaration's
	// proof_budget; nil when it has none.
	budget *int
	// solvers are the external solvers smt consults: the declaration's
	// solver contract, else the installed one of z3 and cvc5.
	solvers []string
	// canon resolves the names a tactic cites outside the context (nil:
	// as written).
	canon func(string) string
}

// tacticProver is the tactic prover of the declaration being elaborated:
// its proof_budget bounds the search steps, its solver contract names the
// solvers smt consults.
func (e *elaborator) tacticProver(env *proofEnv) *tacticProver {
	tp := &tacticProver{env: env, source: e.file, solvers: e.solvers, canon: e.canon}
	if e.budget > 0 {
		b := int(min(e.budget, math.MaxInt32))
		tp.budget = &b
	}
	return tp
}

// maxAutoSplits bounds the nested case analyses auto tries.
const maxAutoSplits = 2

// step counts one search step against the proof budget.
func (tp *tacticProver) step() error {
	if tp.budget == nil {
		return nil
	}
	if *tp.budget <= 0 {
		return errBudget
	}
	*tp.budget--
	return nil
}

func (tp *tacticProver) prove(goal *Formula, c *pctx, tactics []syntax.Tactic) (*Proof, error) {
	if err := tp.step(); err != nil {
		return nil, err
	}
	if len(tactics) == 0 {
		return tp.auto(goal, c)
	}
	t, rest := tactics[0], tactics[1:]
	closing := func(p *Proof, err error) (*Proof, error) {
		if err != nil {
			return nil, err
		}
		if len(rest) != 0 && !tp.shared {
			return nil, fmt.Errorf("core: %s closes the goal; no goal remains for %s", t.Name, rest[0].Name)
		}
		return p, nil
	}
	switch t.Name {
	case "refl":
		if !trivial(goal) {
			return nil, fmt.Errorf("core: refl does not prove %s: its sides are not equal", goal)
		}
		return closing(&Proof{Kind: PRefl, Span: t.Span}, nil)
	case "assumption":
		key := formulaKey(goal)
		for _, h := range c.hyps {
			if f, err := decodeFormula(h); err == nil && formulaKey(f) == key {
				return closing(&Proof{Kind: PAssumption, Formula: h, Span: t.Span}, nil)
			}
		}
		return nil, fmt.Errorf("core: no hypothesis in context is %s", goal)
	case "linarith":
		return closing(tp.decide(goal, c, t, decideRational))
	case "omega":
		return closing(tp.decide(goal, c, t, decideInteger))
	case "cegis":
		return closing(tp.decide(goal, c, t, decideCEGIS))
	case "smt":
		return closing(tp.smt(goal, c, t))
	case "simp", "rewrite", "rw", "unfold":
		steps, cur, err := tp.rewrites(goal, c, t)
		if err != nil {
			return nil, err
		}
		for _, s := range steps {
			if s.Tactic == stepRevert {
				c = c.without(s.Formula)
			}
		}
		p := &Proof{Kind: PSimp, Args: steps, Span: t.Span}
		if trivial(cur) {
			return closing(p, nil)
		}
		if len(rest) == 0 && t.Name == "simp" {
			return nil, fmt.Errorf("core: simp could not prove %s (it reduces to %s)", goal, cur)
		}
		// What an explicit rewrite leaves, the remaining tactics prove
		// (with none left, automatically).
		next, err := tp.prove(cur, c, rest)
		if err != nil {
			if len(rest) == 0 {
				return nil, fmt.Errorf("core: %s leaves %s to prove: %w", t.Name, cur, err)
			}
			return nil, err
		}
		next.Goal = cur.String()
		p.Args = append(p.Args, next)
		return p, nil
	case "exact":
		// exact l: the named laws (or hypotheses' equations) rewrite the
		// goal to a trivial one.
		if len(t.Args) == 0 {
			return nil, errors.New("core: exact needs the name of a law")
		}
		steps, cur, err := tp.rewrites(goal, c, syntax.Tactic{Name: "rewrite", Args: t.Args, Span: t.Span})
		if err != nil {
			return nil, fmt.Errorf("core: exact %s: %w", strings.Join(t.Args, " "), err)
		}
		if !trivial(cur) {
			return nil, fmt.Errorf("core: exact %s leaves %s", strings.Join(t.Args, " "), cur)
		}
		return closing(&Proof{Kind: PSimp, Args: steps, Span: t.Span}, nil)
	case "induction", "cases":
		// cases is induction whose hypotheses go unused: the kernel
		// checks both as the same eliminator.
		x, err := inductionVar(goal, c, t)
		if err != nil {
			return nil, err
		}
		var gen []string
		if len(t.Args) > 1 {
			gen = t.Args[1:]
		}
		cases, err := tp.env.inductionCases(goal, c, x, gen)
		if err != nil {
			return nil, err
		}
		p := &Proof{Kind: PInduction, Tactic: x, Formula: strings.Join(gen, ","), Span: t.Span}
		saved := tp.shared
		tp.shared = true
		defer func() { tp.shared = saved }()
		for _, ic := range cases {
			sub, err := tp.prove(ic.goal, ic.ctx, rest)
			if err != nil {
				return nil, fmt.Errorf("core: induction case %s: %w", ic.name, err)
			}
			sub.Goal = ic.goal.String()
			p.Args = append(p.Args, sub)
		}
		return p, nil
	case "have":
		return tp.have(goal, c, t, rest)
	case "congr":
		return closing(tp.congr(goal, c, t))
	case "intro":
		// intro x proves a universal by its body at a fresh x.
		if len(t.Args) != 1 {
			return nil, errors.New("core: intro needs the name of the variable it introduces")
		}
		body, cc, err := tp.env.introCase(goal, c, t.Args[0])
		if err != nil {
			return nil, err
		}
		sub, err := tp.prove(body, cc, rest)
		if err != nil {
			return nil, err
		}
		sub.Goal = body.String()
		return &Proof{Kind: PIntro, Tactic: t.Args[0], Args: []*Proof{sub}, Span: t.Span}, nil
	}
	return nil, fmt.Errorf("core: unsupported proof tactic %q", t.Name)
}

// auto proves a goal with no tactics left: by normalization, a hypothesis,
// the automatic decision procedure, rewriting, or case analysis.
func (tp *tacticProver) auto(goal *Formula, c *pctx) (*Proof, error) {
	if trivial(goal) {
		return &Proof{Kind: PRefl}, nil
	}
	if p, err := tp.prove(goal, c, []syntax.Tactic{{Name: "assumption"}}); err == nil {
		return p, nil
	}
	p, err := tp.decide(goal, c, syntax.Tactic{Name: "auto"}, decideFull)
	if err == nil || errors.Is(err, errBudget) {
		return p, err
	}
	p, err = tp.simpClose(goal, c, nil)
	if err == nil {
		return p, nil
	}
	// The hypotheses that apply definitions are simplified with the goal
	// (reverted into it): an induction hypothesis about a call the goal
	// has unfolded then meets the goal in the same terms.
	if hs := tp.unfoldingHyps(c); len(hs) > 0 {
		if p, rerr := tp.simpClose(goal, c, hs); rerr == nil {
			return p, nil
		}
	}
	if split, serr := tp.splitCases(goal, c); serr == nil {
		return split, nil
	}
	return nil, err
}

// simpClose reverts the given hypotheses into the goal, simplifies it and
// closes what is left with the arithmetic decision procedure.
func (tp *tacticProver) simpClose(goal *Formula, c *pctx, revert []string) (*Proof, error) {
	cur := goal
	var steps []*Proof
	for _, h := range revert {
		step := &Proof{Kind: PRewrite, Tactic: stepRevert, Formula: h}
		next, err := tp.env.rewrite(cur, step, c)
		if err != nil {
			return nil, err
		}
		steps = append(steps, step)
		cur = next
		c = c.without(h)
	}
	more, cur, err := tp.rewrites(cur, c, syntax.Tactic{Name: "simp"})
	if err != nil || len(steps)+len(more) == 0 {
		return nil, fmt.Errorf("core: cannot prove %s", goal)
	}
	p := &Proof{Kind: PSimp, Args: append(steps, more...)}
	if trivial(cur) {
		return p, nil
	}
	closing, err := tp.decide(cur, c, syntax.Tactic{Name: "auto"}, decideFull)
	if err != nil {
		return nil, fmt.Errorf("core: cannot prove %s (it reduces to %s): %w", goal, cur, err)
	}
	closing.Goal = cur.String()
	p.Args = append(p.Args, closing)
	return p, nil
}

// unfoldingHyps are the hypotheses that apply a definition simp unfolds.
func (tp *tacticProver) unfoldingHyps(c *pctx) []string {
	var out []string
	for _, h := range c.hyps {
		f, err := decodeFormula(h)
		if err != nil {
			continue
		}
		atoms := map[string]bool{}
		formulaAtoms(f, atoms)
		for a := range atoms {
			if head, _, ok := splitApp(a); ok {
				if _, err := tp.env.unfoldable(head); err == nil {
					out = append(out, h)
					break
				}
			}
		}
	}
	return out
}

// splitCases proves a goal simplification leaves open by case analysis on
// one of its variables of a data type (the first, in name order, whose
// every case auto proves), to a bounded depth.
func (tp *tacticProver) splitCases(goal *Formula, c *pctx) (*Proof, error) {
	if tp.splits >= maxAutoSplits {
		return nil, errors.New("core: case analysis depth exhausted")
	}
	vars := map[string]bool{}
	formulaVars(goal, vars)
	var cands []string
	for x := range vars {
		ty, ok := c.vars[x]
		if !ok || isIntType(ty) || isNatType(ty) {
			continue
		}
		if b := typeBase(ty); b != nil && b.Kind == KCon && len(tp.env.data.At(b.Name)) > 0 {
			cands = append(cands, x)
		}
	}
	sort.Strings(cands)
	tp.splits++
	defer func() { tp.splits-- }()
	for _, x := range cands {
		cases, err := tp.env.inductionCases(goal, c, x, nil)
		if err != nil {
			continue
		}
		p := &Proof{Kind: PInduction, Tactic: x}
		ok := true
		for _, ic := range cases {
			sub, err := tp.auto(ic.goal, ic.ctx)
			if err != nil {
				ok = false
				break
			}
			sub.Goal = ic.goal.String()
			p.Args = append(p.Args, sub)
		}
		if ok {
			return p, nil
		}
	}
	return nil, errors.New("core: no case analysis proves the goal")
}

// decide proves the goal with the decision procedure of mode.
func (tp *tacticProver) decide(goal *Formula, c *pctx, t syntax.Tactic, mode decision) (*Proof, error) {
	text, err := canonText(goal)
	if err != nil {
		return nil, err
	}
	hyps := append(slices.Clip(c.hyps), tp.env.contextFacts(goal, c)...)
	cert, _, err := certifyWith(text, hyps, relevantInts(goal, c), tp.source, proveOpts{mode: mode, budget: tp.budget})
	if err != nil {
		return nil, fmt.Errorf("core: %s cannot prove %s: %w", t.Name, text, err)
	}
	return &Proof{Kind: PSMT, Goal: text, Cert: cert, Span: t.Span}, nil
}

// smt decides the goal with the external solvers: a model refutes it;
// unsat, the hypotheses of the solvers' unsat cores are those the
// in-process search (decideCEGIS) proves it from, for the kernel to
// replay. The solvers' answer is never the proof.
func (tp *tacticProver) smt(goal *Formula, c *pctx, t syntax.Tactic) (*Proof, error) {
	text, err := canonText(goal)
	if err != nil {
		return nil, err
	}
	names := tp.solvers
	if len(names) == 0 {
		if n := solver.Available("z3", "cvc5"); n != "" {
			names = []string{n}
		}
	}
	if len(names) == 0 {
		return nil, errors.New("core: smt needs an external SMT solver (z3 or cvc5) on PATH, and none is installed; omega, linarith and cegis decide in-process")
	}
	ints := relevantInts(goal, c)
	hyps := append(slices.Clone(c.hyps), rangeFacts(ints)...)
	script, err := SMTLIB(text, hyps)
	if err != nil {
		return nil, fmt.Errorf("core: smt: %w", err)
	}
	inCore := map[string]bool{}
	for _, name := range names {
		if solver.Available(name) == "" {
			return nil, fmt.Errorf("core: smt needs %s, which is not installed", name)
		}
		a, err := solver.Decide(name, script, true)
		if err != nil {
			return nil, fmt.Errorf("core: smt: %w", err)
		}
		switch a.Status {
		case "sat":
			return nil, fmt.Errorf("core: smt: %s refutes %s; counterexample: %s", name, text, a.Model)
		case "unsat":
			for _, n := range a.Core {
				inCore[n] = true
			}
		default:
			return nil, fmt.Errorf("core: smt: %s cannot decide %s (%s)", name, text, a.Status)
		}
	}
	var used []string
	for i, h := range c.hyps {
		if inCore["h"+strconv.Itoa(i)] {
			used = append(used, h)
		}
	}
	opts := proveOpts{mode: decideCEGIS, budget: tp.budget}
	cert, _, err := certifyWith(text, used, ints, tp.source, opts)
	if err != nil && !errors.Is(err, errBudget) && len(used) < len(c.hyps) {
		cert, _, err = certifyWith(text, c.hyps, ints, tp.source, opts)
	}
	if err != nil {
		return nil, fmt.Errorf("core: smt: %s proves %s, but no certificate the kernel replays was found: %w", strings.Join(names, " and "), text, err)
	}
	return &Proof{Kind: PSMT, Goal: text, Cert: cert, Span: t.Span}, nil
}

// relevantInts restricts the Int atoms to those the problem mentions.
func relevantInts(goal *Formula, c *pctx) []string {
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	for _, h := range c.hyps {
		if f, err := decodeFormula(h); err == nil {
			formulaAtoms(f, atoms)
		}
	}
	var out []string
	for _, x := range c.ints {
		if atoms[x] && !slices.Contains(out, x) {
			out = append(out, x)
		}
	}
	return out
}

func inductionVar(goal *Formula, c *pctx, t syntax.Tactic) (string, error) {
	if len(t.Args) > 0 {
		return t.Args[0], nil
	}
	vars := map[string]bool{}
	formulaVars(goal, vars)
	var cands []string
	for x := range vars {
		if ty, ok := c.vars[x]; ok && (isNatType(ty) || typeBase(ty).Kind == KCon && !isIntType(ty)) {
			cands = append(cands, x)
		}
	}
	sort.Strings(cands)
	if len(cands) != 1 {
		return "", fmt.Errorf("core: name the induction variable (candidates: %s)", strings.Join(cands, ", "))
	}
	return cands[0], nil
}

// rewrites runs simp (searching hypotheses, definitions and the named
// laws) or the explicit rewrite/unfold steps named by the tactic.
func (tp *tacticProver) rewrites(goal *Formula, c *pctx, t syntax.Tactic) ([]*Proof, *Formula, error) {
	env := tp.env
	if t.Name != "simp" {
		cur := goal
		var steps []*Proof
		for _, name := range t.Args {
			kind := stepLaw
			if t.Name == "unfold" || env.decls.At(name) != nil && env.decls.At(name).Kind == "fn" {
				kind = stepUnfold
			}
			step := &Proof{Kind: PRewrite, Tactic: kind, Formula: name, Span: t.Span}
			if err := env.locate(cur, step, c); err != nil {
				return nil, nil, err
			}
			next, err := env.rewrite(cur, step, c)
			if err != nil {
				return nil, nil, err
			}
			steps, cur = append(steps, step), next
		}
		// unfold (f a₁ … aₙ) unfolds that application, whether or not its
		// case is decided; the hypotheses that mention it are reverted
		// into the goal first, so it unfolds there too. After an
		// induction the script runs on every case: an application a case
		// does not have is left out there.
		for i := range t.Terms {
			if t.Name != "unfold" {
				return nil, nil, fmt.Errorf("core: %s takes the names of the laws or functions to use", t.Name)
			}
			head, args, err := tp.haveTerm(&t.Terms[i], c)
			if err != nil {
				return nil, nil, err
			}
			if len(args) == 0 || slices.Contains(args, nil) {
				return nil, nil, fmt.Errorf("core: unfold (%s …) names an application in full", head)
			}
			// The head as the logic names it: an imported function by its
			// qualified name, array_len by its atom len.
			if tp.canon != nil {
				head = tp.canon(head)
			}
			head = logicalBuiltin(head)
			at := appKey(head, args)
			for _, h := range c.hyps {
				f, err := decodeFormula(h)
				if err != nil || !mentionsAtom(f, at) {
					continue
				}
				step := &Proof{Kind: PRewrite, Tactic: stepRevert, Formula: h, Span: t.Span}
				next, err := env.rewrite(cur, step, c)
				if err != nil {
					return nil, nil, err
				}
				steps, cur, c = append(steps, step), next, c.without(h)
			}
			if tp.shared && !mentionsAtom(cur, at) {
				continue
			}
			step := &Proof{Kind: PRewrite, Tactic: stepUnfold, Formula: head, Goal: at, Span: t.Span}
			if _, ok := env.theoryCases(at); ok && env.decls.At(head) == nil {
				// A builtin unfolds by its axioms.
				step = &Proof{Kind: PRewrite, Tactic: stepTheory, Goal: at, Span: t.Span}
			} else if step.Args, _, err = env.proposeUnfold(cur, head, c, at); err != nil {
				return nil, nil, err
			}
			next, err := env.rewrite(cur, step, c)
			if err != nil {
				return nil, nil, err
			}
			steps, cur = append(steps, step), next
		}
		if len(steps) == 0 && !(tp.shared && len(t.Terms) > 0) {
			return nil, nil, fmt.Errorf("core: %s needs the names of the laws or functions to use", t.Name)
		}
		return steps, cur, nil
	}
	cur := goal
	seen := map[string]bool{formulaKey(cur): true}
	var steps []*Proof
	for len(steps) < maxSimpSteps && !trivial(cur) {
		var applied bool
		for _, step := range simpCandidates(env, cur, c, t.Args) {
			if err := tp.step(); err != nil {
				return nil, nil, err
			}
			if err := env.locate(cur, step, c); err != nil {
				continue
			}
			next, err := env.rewrite(cur, step, c)
			if err != nil {
				continue
			}
			if step.Tactic == stepTheory && mentionsAtom(next, step.Goal) {
				// The guards the axioms leave open under every context of
				// the application would only split the goal around it.
				continue
			}
			key := formulaKey(next)
			if seen[key] {
				continue
			}
			seen[key] = true
			steps, cur, applied = append(steps, step), next, true
			break
		}
		if !applied {
			break
		}
	}
	if !trivial(cur) {
		// What is left is simplified under its own conditions and the
		// hypotheses.
		step := &Proof{Kind: PRewrite, Tactic: stepDecide}
		if next, err := env.rewrite(cur, step, c); err == nil && formulaKey(next) != formulaKey(cur) {
			steps, cur = append(steps, step), next
		}
	}
	return steps, cur, nil
}

// calls counts the applications of functions (not constructors) in an
// atom's text.
func (env *proofEnv) calls(text string) int {
	n := 0
	for i := 0; i < len(text); i++ {
		if text[i] != '(' {
			continue
		}
		j := i
		for j > 0 && !strings.ContainsRune(" (,*+-", rune(text[j-1])) {
			j--
		}
		if head := text[j:i]; head != "" {
			if _, ctor := env.k.ctors.Get(head); !ctor {
				n++
			}
		}
	}
	return n
}

// simpCandidates lists the rewrites simp tries, in order: the laws named
// by the tactic (what the proof asks for comes first), hypothesis
// equations whose atom side occurs in the goal (and not in its other
// side), the axioms of the builtins applied in the goal, and unfoldings
// of the functions applied in it.
func simpCandidates(env *proofEnv, goal *Formula, c *pctx, laws []string) []*Proof {
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	var out []*Proof
	for _, l := range laws {
		out = append(out, &Proof{Kind: PRewrite, Tactic: stepLaw, Formula: l})
	}
	for _, h := range c.hyps {
		f, err := decodeFormula(h)
		if err != nil || f.Kind != FormAtom || f.Comp != CompEq {
			continue
		}
		for _, dir := range []string{stepHyp, stepHypRev} {
			from, to := f.Left, f.Right
			if dir == stepHypRev {
				from, to = to, from
			}
			x, ok := singleAtom(from)
			if !ok || !atoms[x] {
				continue
			}
			if env.calls(to.String()) > env.calls(x) {
				// Simplification does not replace an atom by a term with
				// more function calls: a hypothesis is not used to undo
				// evaluation.
				continue
			}
			inner := map[string]bool{}
			formulaAtoms(&Formula{Kind: FormAtom, Left: to, Right: &LinExpr{}}, inner)
			if inner[x] {
				continue
			}
			out = append(out, &Proof{Kind: PRewrite, Tactic: dir, Formula: h})
		}
	}
	out = append(out, env.theoryCandidates(atoms)...)
	heads := map[string]bool{}
	for k := range atoms {
		if h, _, ok := splitApp(k); ok {
			heads[h] = true
		} else if d := env.decls.At(k); d != nil && d.Kind == "fn" && len(d.Params) == 0 {
			heads[k] = true
		}
	}
	names := make([]string, 0, len(heads))
	for h := range heads {
		names = append(names, h)
	}
	sort.Strings(names)
	for _, h := range names {
		if _, err := env.unfoldable(h); err == nil {
			out = append(out, &Proof{Kind: PRewrite, Tactic: stepUnfold, Formula: h})
		}
	}
	return out
}

// congr proves f(a₁ … aₙ) = f(b₁ … bₙ) by congruence from the equations
// aᵢ = bᵢ of the arguments that differ (each an atom), each proved
// automatically.
func (tp *tacticProver) congr(goal *Formula, c *pctx, t syntax.Tactic) (*Proof, error) {
	fail := fmt.Errorf("core: congr proves an equation between applications of one function, not %s", goal)
	if goal.Kind != FormAtom || goal.Comp != CompEq {
		return nil, fail
	}
	l, lok := singleAtom(goal.Left)
	r, rok := singleAtom(goal.Right)
	hl, al, ok1 := splitApp(l)
	hr, ar, ok2 := splitApp(r)
	if !lok || !rok || !ok1 || !ok2 || hl != hr || len(al) != len(ar) {
		return nil, fail
	}
	p := &Proof{Kind: PCongr, Span: t.Span}
	for i := range al {
		if al[i] == ar[i] {
			continue
		}
		a, err := parseLinText(al[i])
		if err != nil {
			return nil, err
		}
		b, err := parseLinText(ar[i])
		if err != nil {
			return nil, err
		}
		if _, ok := singleAtom(a); !ok {
			return nil, fmt.Errorf("core: congr: the argument %s is not an atom", a)
		}
		eq := atomF(a, CompEq, b)
		sub, err := tp.prove(eq, c, nil)
		if err != nil {
			return nil, fmt.Errorf("core: congr: %w", err)
		}
		if sub.Goal, err = canonText(eq); err != nil {
			return nil, err
		}
		p.Args = append(p.Args, sub)
	}
	if len(p.Args) == 0 {
		return &Proof{Kind: PRefl, Span: t.Span}, nil
	}
	return p, nil
}

// locate names the application a law or unfolding step rewrites: the
// search half of the step, whose choice the kernel's check of the step
// takes as given (lawIn, unfoldIn), so its replay does not depend on how
// atoms sort.
func (env *proofEnv) locate(goal *Formula, step *Proof, c *pctx) error {
	var err error
	switch step.Tactic {
	case stepLaw:
		step.Goal, err = env.findLaw(goal, step.Formula, c)
	case stepUnfold:
		step.Goal, step.Args, err = env.findUnfold(goal, step.Formula, c)
	}
	return err
}

// sortedAtoms are the atoms of goal in key order.
func sortedAtoms(goal *Formula) []string {
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	keys := make([]string, 0, len(atoms))
	for k := range atoms {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// findLaw finds the first instance in goal of law's left side.
func (env *proofEnv) findLaw(goal *Formula, law string, c *pctx) (string, error) {
	err := fmt.Errorf("core: no instance of law %s in the goal", law)
	for _, k := range sortedAtoms(goal) {
		if _, _, isApp := splitApp(k); !isApp {
			continue
		}
		if _, err = env.lawIn(goal, law, k, c); err == nil {
			return k, nil
		}
	}
	return "", err
}

// findUnfold finds the first application of fn in goal, in key order,
// that unfolds, and the scrutinee calls its unfolding resolves
// (proposeUnfold); an application of a function (not a class method)
// whose remaining cases still split and call fn again stays folded, or
// unfolding would not end (Lean 4's smart unfolding).
func (env *proofEnv) findUnfold(goal *Formula, fn string, c *pctx) (string, []*Proof, error) {
	var last error = fmt.Errorf("core: no application of %s to unfold", fn)
	method := false
	if info, _, _, ok := projectionOf(env.k, fn); ok && info.class {
		method = true
	}
	for _, k := range sortedAtoms(goal) {
		head, args, ok := splitApp(k)
		if !(ok && head == fn) && k != fn {
			continue
		}
		resolved, alts, err := env.proposeUnfold(goal, fn, c, k)
		if err != nil {
			last = err
			continue
		}
		if len(alts) > 1 {
			alts = pruneCases(alts, env.knownFacts(goal, c))
		}
		if !method && len(alts) > 1 && recursesIn(alts, fn) && !env.hasCtorArg(args) {
			last = fmt.Errorf("core: %s is recursive and its case is not decided", k)
			continue
		}
		return k, resolved, nil
	}
	return "", nil, last
}

// pruneCases drops the cases whose guard the facts refute, as the
// kernel's simplification of an unfolding (splitAt) does; a single case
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

// proposeUnfold unfolds the application at of fn in goal as the kernel
// does (unfoldIn), resolving every match scrutinee call whose evaluation
// succeeds (speculativeResolution). It returns the calls it resolved, for
// the unfold step to name, and the cases.
func (env *proofEnv) proposeUnfold(goal *Formula, fn string, c *pctx, at string) ([]*Proof, []gval, error) {
	resolved := map[string]bool{}
	saved := env.speculate
	env.speculate = env.speculativeResolution(resolved)
	_, alts, err := env.unfoldIn(goal, fn, c, at, nil)
	env.speculate = saved
	if err != nil {
		return nil, nil, err
	}
	keys := make([]string, 0, len(resolved))
	for k := range resolved {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	steps := make([]*Proof, len(keys))
	for i, k := range keys {
		steps[i] = &Proof{Kind: PRewrite, Tactic: stepUnfold, Goal: k}
	}
	return steps, alts, nil
}

// speculativeResolution is the proposer's resolveCall: it evaluates each
// match scrutinee that calls a function whose definition is an equation
// of the logic, as the kernel evaluates a named one, and records the
// calls it resolves in resolved. A call it cannot evaluate, or beyond
// maxResolve calls in one resolution, stays as it is.
func (env *proofEnv) speculativeResolution(resolved map[string]bool) func(gval) ([]gval, error) {
	var resolve func(gval) ([]gval, error)
	resolve = func(s gval) ([]gval, error) {
		if env.resolving == 0 {
			env.resolved = 0
		}
		key, ok := singleAtom(s.val)
		if !ok || env.resolved >= maxResolve {
			return []gval{s}, nil
		}
		body, bind, err := env.callDefinition(key)
		if err != nil {
			return []gval{s}, nil
		}
		env.resolving++
		env.resolved++
		defer func() { env.resolving-- }()
		vs, err := env.evalDefinition(body, bind)
		if err != nil {
			return []gval{s}, nil
		}
		var out []gval
		for _, v := range vs {
			rs, err := resolve(gval{guardAnd(s.guard, v.guard), v.val})
			if err != nil {
				return nil, err
			}
			if out = append(out, rs...); len(out) > maxUnfoldCases {
				return []gval{s}, nil
			}
		}
		resolved[key] = true
		return out, nil
	}
	return resolve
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
		if _, ctor := env.k.ctors.Get(head); ctor {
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
