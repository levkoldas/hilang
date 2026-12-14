package types

import (
	"fmt"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
)

// LensType is the qualified name of std::lens's structure.
const LensType = "std::lens::Lens"

// domain are the values the finite-model checks give each Int field.
var domain = []int64{-2, -1, 0, 1, 3}

// typeArgs are the arguments of an applied type constructor.
func typeArgs(t *core.Term) []*core.Term {
	switch {
	case t == nil:
		return nil
	case t.Kind == core.KApp && len(t.Args) > 0:
		return t.Args[1:]
	case t.Kind == core.KCon:
		return t.Args
	}
	return nil
}

// valuesOf samples the values of a type: Int (the domain), Nat (its
// non-negative part), Bool, or a structure of those.
func valuesOf(v *domains.View, t *core.Term) ([]domains.Value, error) {
	b, _ := base(t)
	if b == nil || b.Kind != core.KCon {
		return nil, fmt.Errorf("%s is not a type the check samples", t)
	}
	switch b.Name {
	case "Int", "Nat":
		var out []domains.Value
		for _, x := range domain {
			if b.Name == "Nat" && x < 0 {
				continue
			}
			out = append(out, domains.Value{Kind: domains.VInt, Int: x})
		}
		return out, nil
	case "Bool":
		return []domains.Value{{Kind: domains.VBool}, {Kind: domains.VBool, Bool: true}}, nil
	}
	d := v.Decl(b.Name)
	if d == nil {
		return nil, fmt.Errorf("%s is not a type the check samples", t)
	}
	return sample(v, d, domain)
}

// CheckLenses checks the three lens laws of every std::lens constant
// (lens-law-check) on every whole and part value of a finite model of its
// types (structures of Int, Nat and Bool fields, each Int field ranging
// over a fixed domain), running the lens's own get and put. The check
// is exhaustive over the model, not a proof over all values; a violated
// law is rejected at the lens with its counterexample. It returns the
// number of cases checked.
func CheckLenses(v *domains.View) (map[string]any, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	out := map[string]any{}
	for _, g := range typed.Globals(v, LensType) {
		at := g.Decl.Span
		args := typeArgs(g.Decl.Result)
		if !g.Constant || len(args) != 2 {
			return nil, domains.Diagnostic(DiagCode, at, "%s must be a constant lens of a whole and a part type", g.Decl.Name)
		}
		get, err := r.Field(g.Value, "get", at)
		if err != nil {
			return nil, err
		}
		put, err := r.Field(g.Value, "put", at)
		if err != nil {
			return nil, err
		}
		wholes, err := valuesOf(v, args[0])
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, at, "%s: %v", g.Decl.Name, err)
		}
		parts, err := valuesOf(v, args[1])
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, at, "%s: %v", g.Decl.Name, err)
		}
		ev := v.Evaluator()
		apply := func(f domains.Value, xs ...domains.Value) (domains.Value, error) {
			y, ok := ev.Apply(f, xs...)
			if !ok {
				return y, domains.Diagnostic(DiagCode, at, "%s does not evaluate on %v", g.Decl.Name, xs)
			}
			return y, nil
		}
		cases := 0
		for _, s := range wholes {
			a, err := apply(get, s)
			if err != nil {
				return nil, err
			}
			back, err := apply(put, s, a)
			if err != nil {
				return nil, err
			}
			if !equal(back, s) {
				return nil, domains.Diagnostic(DiagCode, at, "%s breaks GetPut: put s (get s) = %s for s = %s", g.Decl.Name, show(back), show(s))
			}
			for _, x := range parts {
				s2, err := apply(put, s, x)
				if err != nil {
					return nil, err
				}
				got, err := apply(get, s2)
				if err != nil {
					return nil, err
				}
				if !equal(got, x) {
					return nil, domains.Diagnostic(DiagCode, at, "%s breaks PutGet: get (put s %s) = %s for s = %s", g.Decl.Name, show(x), show(got), show(s))
				}
				for _, y := range parts {
					s3, err := apply(put, s2, y)
					if err != nil {
						return nil, err
					}
					direct, err := apply(put, s, y)
					if err != nil {
						return nil, err
					}
					if !equal(s3, direct) {
						return nil, domains.Diagnostic(DiagCode, at, "%s breaks PutPut: put (put s %s) %s ≠ put s %s for s = %s", g.Decl.Name, show(x), show(y), show(y), show(s))
					}
					cases++
				}
			}
		}
		out[g.Decl.Name] = uint64(cases)
	}
	return out, nil
}

// CheckReversible checks every @[reversible(inverse)] function f : S → S
// (reversible-check): on every state of the finite model of S, inverse
// undoes f and f undoes inverse, so f is a bijection on the model's
// states and the block can be rolled back. A state where either fails is
// rejected at f. It returns the states checked per function.
func CheckReversible(v *domains.View) (map[string]any, error) {
	out := map[string]any{}
	for _, d := range v.Attributed("reversible") {
		inv := attrArg(d, "reversible")
		id := v.Decl(inv)
		if id == nil || id.Kind != "fn" {
			return nil, domains.Diagnostic(DiagCode, d.Span, "@[reversible(%s)]: %s is not a function", inv, inv)
		}
		if len(d.Params) != 1 || d.Params[0] == nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: a reversible function takes one state", d.Name)
		}
		states, err := valuesOf(v, d.Params[0].Type)
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: %v", d.Name, err)
		}
		ev := v.Evaluator()
		fv := domains.Value{Kind: domains.VGlobal, Name: d.Name}
		gv := domains.Value{Kind: domains.VGlobal, Name: id.Name}
		for _, s := range states {
			for _, pair := range [][2]domains.Value{{fv, gv}, {gv, fv}} {
				y, ok := ev.Apply(pair[0], s)
				if !ok {
					return nil, domains.Diagnostic(DiagCode, d.Span, "%s does not evaluate on %s", pair[0].Name, show(s))
				}
				back, ok := ev.Apply(pair[1], y)
				if !ok || !equal(back, s) {
					return nil, domains.Diagnostic(DiagCode, d.Span, "%s is not reversible: %s (%s %s) = %s", d.Name, pair[1].Name, pair[0].Name, show(s), show(back))
				}
			}
		}
		out[d.Name] = uint64(len(states))
	}
	return out, nil
}
