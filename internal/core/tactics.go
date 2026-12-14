package core

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/hash"
	"hilang/internal/syntax"
)

// Tactics build proof terms; the kernel (proofcheck.go) checks them. A
// tactic block runs left to right: induction splits the goal and the
// remaining tactics prove every case; simp rewrites the goal and, unless
// it is closed, passes the rewritten goal on; refl, assumption and the
// arithmetic deciders (omega, linarith, smt, cegis) close it and must
// come last.

const maxSimpSteps = 128

type tacticProver struct {
	env    *proofEnv
	source hash.Hash
	// shared is set while the script after an induction runs on each of
	// its cases: a case its tactics close early does not need the rest.
	shared bool
	// splits is the depth of automatic case analyses in progress.
	splits int
}

// maxAutoSplits bounds the nested case analyses auto tries.
const maxAutoSplits = 2

func (tp *tacticProver) prove(goal *Formula, c *pctx, tactics []syntax.Tactic) (*Proof, error) {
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
	case "omega", "linarith", "smt", "cegis":
		return closing(tp.decide(goal, c, t))
	case "simp", "rewrite", "rw", "unfold":
		steps, cur, err := tp.rewrites(goal, c, t)
		if err != nil {
			return nil, err
		}
		p := &Proof{Kind: PSimp, Args: steps, Span: t.Span}
		if trivial(cur) {
			return closing(p, nil)
		}
		if len(rest) == 0 {
			if t.Name == "simp" {
				return nil, fmt.Errorf("core: simp could not prove %s (it reduces to %s)", goal, cur)
			}
			return nil, fmt.Errorf("core: %s leaves %s to prove", t.Name, cur)
		}
		next, err := tp.prove(cur, c, rest)
		if err != nil {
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
		cases, err := tp.env.inductionCases(goal, c, x)
		if err != nil {
			return nil, err
		}
		p := &Proof{Kind: PInduction, Tactic: x, Span: t.Span}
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
	case "coinduction":
		return nil, errors.New("core: coinduction needs a coinductive goal; the refinement logic has none")
	}
	return nil, fmt.Errorf("core: unsupported proof tactic %q", t.Name)
}

// auto proves a goal with no tactics left: by normalization, a hypothesis,
// rewriting, or the arithmetic decision procedure.
func (tp *tacticProver) auto(goal *Formula, c *pctx) (*Proof, error) {
	if trivial(goal) {
		return &Proof{Kind: PRefl}, nil
	}
	if p, err := tp.prove(goal, c, []syntax.Tactic{{Name: "assumption"}}); err == nil {
		return p, nil
	}
	if p, err := tp.decide(goal, c, syntax.Tactic{Name: "omega"}); err == nil {
		return p, nil
	}
	p, err := tp.simpClose(goal, c, nil)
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
	closing, err := tp.decide(cur, c, syntax.Tactic{Name: "omega"})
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
		if b := typeBase(ty); b != nil && b.Kind == KCon && len(tp.env.data[b.Name]) > 0 {
			cands = append(cands, x)
		}
	}
	sort.Strings(cands)
	tp.splits++
	defer func() { tp.splits-- }()
	for _, x := range cands {
		cases, err := tp.env.inductionCases(goal, c, x)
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

func (tp *tacticProver) decide(goal *Formula, c *pctx, t syntax.Tactic) (*Proof, error) {
	text, err := canonText(goal)
	if err != nil {
		return nil, err
	}
	cert, _, err := certify(text, c.hyps, relevantInts(goal, c), tp.source)
	if err != nil {
		return nil, fmt.Errorf("core: %s cannot prove %s: %w", t.Name, text, err)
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
			if t.Name == "unfold" || env.decls[name] != nil && env.decls[name].Kind == "fn" {
				kind = stepUnfold
			}
			step := &Proof{Kind: PRewrite, Tactic: kind, Formula: name, Span: t.Span}
			next, err := env.rewrite(cur, step, c)
			if err != nil {
				return nil, nil, err
			}
			steps, cur = append(steps, step), next
		}
		if len(steps) == 0 {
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
			if step.Tactic == stepUnfold {
				// unfoldIn keeps recursive definitions whose case the
				// arguments do not decide folded, so unfolding ends.
				at, _, err := env.unfoldIn(cur, step.Formula, c.hyps, "")
				if err != nil {
					continue
				}
				// The step names the application it unfolds: its replay
				// does not depend on how atoms sort.
				step.Goal = at
			}
			next, err := env.rewrite(cur, step, c)
			if err != nil {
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
			if _, ctor := env.k.ctors[head]; !ctor {
				n++
			}
		}
	}
	return n
}

// simpCandidates lists the rewrites simp tries, in order: the laws named
// by the tactic (what the proof asks for comes first), hypothesis
// equations whose atom side occurs in the goal (and not in its other
// side), and unfoldings of the functions applied in the goal.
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
	heads := map[string]bool{}
	for k := range atoms {
		if h, _, ok := splitApp(k); ok {
			heads[h] = true
		} else if d := env.decls[k]; d != nil && d.Kind == "fn" && len(d.Params) == 0 {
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
