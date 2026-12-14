package core

import (
	"fmt"

	"hilang/internal/ir"
)

// checkHandler admits handler d from the payload alone (Check): every
// clause handles a declared operation of the handler's effect instance
// (d.Fields: the effect's parameters and their arguments) and binds its
// arguments with variables or _ at the operation's parameter types; its
// body is well typed with k : B → A, B the operation's result type and A
// the handler's answer type (d.Result; opaque when the handler is
// answer-polymorphic); every resume passes a B and, with `with`, one
// value per handler parameter of its type; a clause of a one-shot
// handler resumes at most once on every path, and never under a lambda;
// a clause that does not end in resume answers an A. k is the
// environment binding d's parameters.
func checkHandler(k *kenv, d *Decl) error {
	inst := make([]*Binding, len(d.Fields))
	for i, f := range d.Fields {
		if f == nil || f.Type == nil {
			return fmt.Errorf("handler instance argument %d has no type", i)
		}
		if err := checkType(k, f.Type); err != nil {
			return err
		}
		inst[i] = &Binding{Name: f.Name, Mult: ir.Erased, Type: f.Type}
	}
	answer := d.Result
	if answer == nil {
		answer = answerPlaceholder(d.Name)
	}
	multishot := IsMultishot(d)
	seen := map[string]bool{}
	for _, c := range d.Clauses {
		if c == nil || c.Body == nil {
			return fmt.Errorf("a clause has no body")
		}
		if seen[c.Name] {
			return fmt.Errorf("two clauses handle %s", c.Name)
		}
		seen[c.Name] = true
		op := findOperation(k.effects, c.Name)
		if op == nil {
			return fmt.Errorf("clause %s handles no declared operation", c.Name)
		}
		if eff, _ := splitLabel(c.Name); eff != "" && eff != instanceLabel(effectBase(eff), inst) {
			return fmt.Errorf("clause %s handles an instance other than the handler's %s", c.Name, instanceLabel(effectBase(eff), inst))
		}
		ty := instantiateEffect(op.Type, inst)
		for {
			b, rest, ok := piHead(ty)
			if !ok || !b.Implicit {
				break
			}
			ty = rest
		}
		ck := k
		for i, p := range c.Patterns {
			b, rest, ok := piHead(ty)
			if !ok {
				return fmt.Errorf("clause %s binds %d arguments; the operation takes %d", c.Name, len(c.Patterns), i)
			}
			switch {
			case p != nil && p.Kind == PatVar:
				ck = ck.bind(p.Name, b.Type, ir.Unrestricted)
				ty = substTerm(rest, b.Name, &Term{Kind: KVar, Name: p.Name, Type: b.Type})
			case p != nil && p.Kind == PatWildcard:
				ty = rest
			default:
				return fmt.Errorf("clause %s binds an argument with other than a variable or _", c.Name)
			}
		}
		if b, _, ok := piHead(ty); ok && !b.Implicit {
			return fmt.Errorf("clause %s binds %d arguments; the operation takes more", c.Name, len(c.Patterns))
		}
		kMult := ir.Linear
		if multishot {
			kMult = ir.Unrestricted
		}
		// k : Π(_ : B, _ : P₁, …, _ : Pₙ) → A, one Π node: resume k v
		// with p₁, …, pₙ.
		kTy := &Term{Kind: KPi, Binds: []*Binding{{Name: "_", Mult: ir.Unrestricted, Type: unwrapComputation(ty)}}, Args: []*Term{answer}}
		for _, p := range d.Params {
			kTy.Binds = append(kTy.Binds, &Binding{Name: "_", Mult: ir.Unrestricted, Type: p.Type})
		}
		ck = ck.bind("k", kTy, kMult)
		if !multishot && maxResumes(c.Body) > 1 {
			return fmt.Errorf("clause %s resumes its one-shot continuation more than once", c.Name)
		}
		var bad error
		walkTerms(c.Body, func(t *Term) {
			if t.Kind != KResume || bad != nil {
				return
			}
			params := t.Args[1:]
			if len(params) != 0 && len(params) != len(d.Params) {
				bad = fmt.Errorf("clause %s resumes with %d parameter values; the handler has %d", c.Name, len(params), len(d.Params))
			}
		})
		if bad != nil {
			return bad
		}
		got, err := infer(ck, c.Body)
		if err != nil {
			return fmt.Errorf("clause %s: %w", c.Name, err)
		}
		if d.Result != nil && !isAnswerPlaceholder(got) {
			if g := unwrapComputation(got); !subsumes(ck, g, d.Result) && !subsumes(ck, d.Result, g) {
				return fmt.Errorf("clause %s answers %s; the handler answers %s", c.Name, g, d.Result)
			}
		}
	}
	return nil
}
