// Package agentloop implements the verified agent-loop passes of §13.7
// over the module's own artifacts: counterexample-guided repair of the
// candidates an agent proposed for a std::synth problem, CEGIS against a
// std::synth Spec (a HILANG predicate relating inputs and output), loop plans
// whose program and invariant (std::synth Plan, all HILANG functions) are
// checked as one obligation, admission of learned rules (`@[learned]`
// theorems) only when the kernel proves them from satisfiable hypotheses,
// and the verified-generation rate of the module's synthesis tasks.
package agentloop

import (
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/synth"
	"hilang/internal/domains/typed"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the agent-loop passes.
const DiagCode = "domain-agentloop"

// Spec is a CEGIS task.
type Spec struct {
	Decl    *core.Decl
	Problem synth.Problem
	holds   domains.Value
	Bound   int64
	Rounds  int
}

// Plan is a loop planned with its proof.
type Plan struct {
	Decl                               *core.Decl
	Vars                               int
	init, step, guard, invariant, post domains.Value
	Bound                              int64
}

// Program is the agent-loop content of a module.
type Program struct {
	View     *domains.View
	Problems []synth.Problem
	Specs    []Spec
	Plans    []Plan
	Learned  []*core.Decl
	// Tasks are the Verina-format tasks: `@[verina]` functions.
	Tasks []*core.Decl
}

// Extract reads the module's synthesis problems, specifications, plans
// and learned rules; ok is false when it has none.
func Extract(v *domains.View) (*Program, bool, error) {
	g := &Program{View: v}
	var err error
	if g.Problems, err = synth.Extract(v); err != nil {
		return nil, true, err
	}
	r := typed.Reader{V: v, Code: DiagCode}
	for _, gl := range typed.Globals(v, "std::synth::Spec") {
		at := gl.Decl.Span
		if !gl.Constant {
			return nil, true, domains.Diagnostic(DiagCode, at, "%s: a specification must be a constant", gl.Decl.Name)
		}
		pv, err := r.Field(gl.Value, "problem", at)
		if err != nil {
			return nil, true, err
		}
		ps, err := synth.ExtractValue(v, gl.Decl, pv)
		if err != nil {
			return nil, true, err
		}
		s := Spec{Decl: gl.Decl, Problem: ps}
		if s.holds, err = r.Field(gl.Value, "holds", at); err != nil {
			return nil, true, err
		}
		if s.Bound, err = r.IntField(gl.Value, "bound", at); err != nil {
			return nil, true, err
		}
		rounds, err := r.IntField(gl.Value, "rounds", at)
		if err != nil {
			return nil, true, err
		}
		s.Rounds = int(rounds)
		g.Specs = append(g.Specs, s)
	}
	for _, gl := range typed.Globals(v, "std::synth::Plan") {
		at := gl.Decl.Span
		if !gl.Constant {
			return nil, true, domains.Diagnostic(DiagCode, at, "%s: a plan must be a constant", gl.Decl.Name)
		}
		p := Plan{Decl: gl.Decl}
		vars, err := r.IntField(gl.Value, "vars", at)
		if err != nil {
			return nil, true, err
		}
		p.Vars = int(vars)
		if p.Bound, err = r.IntField(gl.Value, "bound", at); err != nil {
			return nil, true, err
		}
		for _, f := range []struct {
			name string
			dst  *domains.Value
		}{{"init", &p.init}, {"step", &p.step}, {"guard", &p.guard}, {"invariant", &p.invariant}, {"post", &p.post}} {
			if *f.dst, err = r.Field(gl.Value, f.name, at); err != nil {
				return nil, true, err
			}
		}
		g.Plans = append(g.Plans, p)
	}
	for _, d := range v.Attributed("learned") {
		if d.Kind == "theorem" || d.Kind == "lemma" {
			g.Learned = append(g.Learned, d)
		}
	}
	g.Tasks = v.Attributed("verina")
	ok := len(g.Problems)+len(g.Specs)+len(g.Plans)+len(g.Learned)+len(g.Tasks) > 0
	return g, ok, nil
}

// apply evaluates a HILANG function value on argument values.
func (g *Program) apply(f domains.Value, args ...domains.Value) (domains.Value, bool) {
	return g.View.Evaluator().Apply(f, args...)
}

func intValue(x int64) domains.Value { return domains.Value{Kind: domains.VInt, Int: x} }

func list(xs []int64) domains.Value { return domains.IntList(xs) }

func ints(r typed.Reader, v domains.Value, at ir.Span) ([]int64, error) {
	return r.Ints(v, at, "state")
}

// Repairs runs the bounded repair loop (hirepair) on every candidate an
// agent proposed: a verified candidate is admitted as it is; a failing
// one is repaired from the counterexamples it fails, and every repair is
// re-verified on all examples.
func (g *Program) Repairs() (map[string]any, error) {
	out := map[string]any{}
	for _, p := range g.Problems {
		var items []any
		for _, c := range p.Candidates {
			if synth.Counterexample(c.Expr, p.Spec()) == nil {
				items = append(items, map[string]any{"candidate": c.Expr.String(), "verified": true})
				continue
			}
			r, fed, err := p.Repair(c.Expr, 8)
			if err != nil {
				return nil, domains.Diagnostic(DiagCode, c.Span, "%v", err)
			}
			cex := make([]any, len(fed))
			for i, e := range fed {
				cex[i] = map[string]any{"inputs": e.In, "output": e.Out}
			}
			items = append(items, map[string]any{"candidate": c.Expr.String(), "verified": false, "repaired": r.String(), "counterexamples": cex})
		}
		if len(items) > 0 {
			out[p.Decl.Name] = items
		}
	}
	return out, nil
}

// CEGIS synthesizes every specification's function (cegis-loop): a
// candidate is synthesized from the examples so far, verified against the
// specification on every input in the box, and a failing input becomes a
// new example (its output the specification's least admissible one in
// [-outBound, outBound]), until a candidate verifies or the rounds run
// out.
func (g *Program) CEGIS() (map[string]any, error) {
	out := map[string]any{}
	for _, s := range g.Specs {
		p := s.Problem
		var e *synth.Expr
		var err error
		rounds := 0
		for ; rounds < s.Rounds; rounds++ {
			if e, err = p.Synthesize(); err != nil {
				return nil, domains.Diagnostic(DiagCode, s.Decl.Span, "%s: round %d: %v", s.Decl.Name, rounds+1, err)
			}
			in, failed, err := g.verify(s, e)
			if err != nil {
				return nil, err
			}
			if !failed {
				break
			}
			y, err := g.output(s, in)
			if err != nil {
				return nil, err
			}
			p.Examples = append(p.Examples, synth.Example{In: in, Out: y})
			e = nil
		}
		if e == nil {
			return nil, domains.Diagnostic(DiagCode, s.Decl.Span, "%s: no candidate verifies within %d rounds", s.Decl.Name, s.Rounds)
		}
		out[s.Decl.Name] = map[string]any{"program": e.String(), "rounds": uint64(rounds + 1), "examples": uint64(len(p.Spec())), "bound": s.Bound}
	}
	return out, nil
}

const outBound = 64

// verify checks e against the specification on the box; it returns the
// first failing input.
func (g *Program) verify(s Spec, e *synth.Expr) ([]int64, bool, error) {
	in := make([]int64, s.Problem.Arity)
	var rec func(k int) (bool, error)
	rec = func(k int) (bool, error) {
		if k == len(in) {
			y, ok := e.Eval(in, nil)
			if !ok {
				return true, nil
			}
			h, ok := g.apply(s.holds, list(in), intValue(y))
			if !ok || h.Kind != domains.VBool {
				return false, domains.Diagnostic(DiagCode, s.Decl.Span, "%s: the specification does not evaluate on %v", s.Decl.Name, in)
			}
			return !h.Bool, nil
		}
		for x := -s.Bound; x <= s.Bound; x++ {
			in[k] = x
			if bad, err := rec(k + 1); bad || err != nil {
				return bad, err
			}
		}
		return false, nil
	}
	bad, err := rec(0)
	return slices.Clone(in), bad, err
}

// output finds the least output the specification admits for in.
func (g *Program) output(s Spec, in []int64) (int64, error) {
	for d := int64(0); d <= outBound; d++ {
		for _, y := range []int64{-d, d} {
			h, ok := g.apply(s.holds, list(in), intValue(y))
			if ok && h.Kind == domains.VBool && h.Bool {
				return y, nil
			}
		}
	}
	return 0, domains.Diagnostic(DiagCode, s.Decl.Span, "%s: the specification admits no output in [-%d, %d] for %v", s.Decl.Name, outBound, outBound, in)
}

// JointCheck verifies every plan's program and proof together (joint-
// proof-plan): initiation (the invariant holds on init n for every n in
// [0, bound]), consecution (invariant and guard imply the invariant after
// the step, for every state in [-bound, bound]^vars and every such n) and
// exit (invariant and not guard imply the postcondition). The bound is
// part of the result; a failure is rejected at the plan with its state.
func (g *Program) JointCheck() (map[string]any, error) {
	out := map[string]any{}
	r := typed.Reader{V: g.View, Code: DiagCode}
	for _, p := range g.Plans {
		at := p.Decl.Span
		boolOf := func(f domains.Value, what string, args ...domains.Value) (bool, error) {
			v, ok := g.apply(f, args...)
			if !ok || v.Kind != domains.VBool {
				return false, domains.Diagnostic(DiagCode, at, "%s: the %s does not evaluate to a Bool", p.Decl.Name, what)
			}
			return v.Bool, nil
		}
		for n := int64(0); n <= p.Bound; n++ {
			s, ok := g.apply(p.init, intValue(n))
			if !ok {
				return nil, domains.Diagnostic(DiagCode, at, "%s: init does not evaluate on %d", p.Decl.Name, n)
			}
			holds, err := boolOf(p.invariant, "invariant", intValue(n), s)
			if err != nil {
				return nil, err
			}
			if !holds {
				return nil, domains.Diagnostic(DiagCode, at, "%s: the invariant does not hold initially for n = %d", p.Decl.Name, n)
			}
		}
		states := 0
		st := make([]int64, p.Vars)
		var rec func(k int, n int64) error
		rec = func(k int, n int64) error {
			if k < len(st) {
				for x := -p.Bound; x <= p.Bound; x++ {
					st[k] = x
					if err := rec(k+1, n); err != nil {
						return err
					}
				}
				return nil
			}
			sv := list(st)
			inv, err := boolOf(p.invariant, "invariant", intValue(n), sv)
			if err != nil || !inv {
				return err
			}
			states++
			guard, err := boolOf(p.guard, "guard", intValue(n), sv)
			if err != nil {
				return err
			}
			if !guard {
				post, err := boolOf(p.post, "postcondition", intValue(n), sv)
				if err != nil {
					return err
				}
				if !post {
					return domains.Diagnostic(DiagCode, at, "%s: invariant and exit do not imply the postcondition at n = %d, state %v", p.Decl.Name, n, st)
				}
				return nil
			}
			next, ok := g.apply(p.step, intValue(n), sv)
			if !ok {
				return domains.Diagnostic(DiagCode, at, "%s: the step does not evaluate on %v", p.Decl.Name, st)
			}
			if _, err := ints(r, next, at); err != nil {
				return err
			}
			inv, err = boolOf(p.invariant, "invariant", intValue(n), next)
			if err != nil {
				return err
			}
			if !inv {
				return domains.Diagnostic(DiagCode, at, "%s: the invariant is not inductive: it holds at n = %d, state %v, but not after the step", p.Decl.Name, n, st)
			}
			return nil
		}
		for n := int64(0); n <= p.Bound; n++ {
			if err := rec(0, n); err != nil {
				return nil, err
			}
		}
		out[p.Decl.Name] = map[string]any{"bound": p.Bound, "invariant_states": uint64(states)}
	}
	return out, nil
}

// Admit admits each learned rule (rule-evolve) only on a proof: the
// kernel replays the theorem's proof, and its hypotheses must be
// satisfiable — a rule proved from contradictory hypotheses was admitted
// on no evidence and is rejected at its declaration. How often a rule was
// observed (`@[learned(n)]`) never counts.
func (g *Program) Admit() (map[string]any, error) {
	if len(g.Learned) == 0 {
		return map[string]any{}, nil
	}
	p := core.NewProver(g.View.Data)
	out := map[string]any{}
	for _, d := range g.Learned {
		if err := p.Check(d.Name); err != nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "learned rule %s has no kernel-checked proof: %v", d.Name, err)
		}
		vac, err := p.Vacuous(d.Name)
		if err != nil {
			return nil, err
		}
		if vac {
			return nil, domains.Diagnostic(DiagCode, d.Span, "learned rule %s is proved only from contradictory hypotheses; it is not admitted", d.Name)
		}
		goal, _, _, err := p.Statement(d.Name)
		if err != nil {
			return nil, err
		}
		out[d.Name] = goal
	}
	return out, nil
}

// Suite reports the module's Verina-format tasks (verina-suite; Ye et
// al., "VERINA: Benchmarking Verifiable Code Generation", 2025): a task is
// an `@[verina]` function whose `requires`/`ensures` contracts are its
// specification, whose body is its implementation and whose proof is the
// kernel's certificates for every obligation inside it. A task counts as
// verified only when it has a postcondition and every one of its
// obligations is discharged with a certificate the module carries;
// examples, candidates and synthesized programs never count. The record
// lists per task its contracts and certificate digests.
func (g *Program) Suite() (map[string]any, error) {
	if len(g.Tasks) == 0 {
		return map[string]any{}, nil
	}
	md := g.View.Data
	certified := map[string]bool{}
	for i := range md.Certificates {
		certified[md.Certificates[i].Hash().String()] = true
	}
	per := map[string]any{}
	verified := 0
	for _, d := range g.Tasks {
		if d.Kind != "fn" || d.Body == nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "verina task %s is not a function with an implementation", d.Name)
		}
		var pre, post []string
		for _, c := range d.Contracts {
			switch c.Kind {
			case "requires":
				pre = append(pre, c.Text)
			case "ensures":
				post = append(post, c.Text)
			}
		}
		if len(post) == 0 {
			return nil, domains.Diagnostic(DiagCode, d.Span, "verina task %s has no postcondition: its specification is an ensures contract", d.Name)
		}
		var certs []string
		proved := true
		for _, ob := range md.Obligations {
			if ob.Span.File != d.Span.File || ob.Span.Lo < d.Span.Lo || ob.Span.Hi > d.Span.Hi {
				continue
			}
			if !ob.Discharged || ob.CertHash == (hash.Hash{}) || !certified[ob.CertHash.String()] {
				proved = false
				continue
			}
			certs = append(certs, ob.CertHash.String())
		}
		if proved {
			verified++
		}
		per[d.Name] = map[string]any{"requires": pre, "ensures": post, "obligations": certs, "verified": proved}
	}
	return map[string]any{"tasks": uint64(len(g.Tasks)), "verified": uint64(verified), "rate_permille": uint64(1000 * verified / len(g.Tasks)), "problems": per}, nil
}
