package fusion

import (
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// The rewrites of this package reorder or skip evaluations of pure
// functions. That is invisible exactly when the functions perform no
// effect, terminate, and agree on how they fail: the only observable
// event of a pure total computation is the trap (choices.md C2) that ends
// it. trapSet over-approximates the traps a function's evaluation may
// end in.

// Trap exit codes (choices.md C2) a pure computation may end with.
const (
	trapBounds   = 1 << iota // 70: array, string or matrix index out of bounds
	trapOverflow             // 74: integer overflow
	trapDivZero              // 76: division by zero
)

// trapSet is the traps an evaluation may end in. unknown marks a trap of
// an exit code the analysis does not track.
type trapSet struct {
	codes   uint8
	unknown bool
}

func (s trapSet) union(o trapSet) trapSet {
	return trapSet{codes: s.codes | o.codes, unknown: s.unknown || o.unknown}
}

func (s trapSet) none() bool { return s.codes == 0 && !s.unknown }

// single reports whether every trap of s has the same exit code.
func (s trapSet) single() bool { return !s.unknown && s.codes&(s.codes-1) == 0 }

// reorderable reports whether evaluations with these trap sets may be
// interleaved in another order: at most one of them can trap at all
// (each keeps its own order of calls), or they all trap with one code.
func reorderable(sets ...trapSet) bool {
	var all trapSet
	trapping := 0
	for _, s := range sets {
		if !s.none() {
			trapping++
		}
		all = all.union(s)
	}
	return trapping <= 1 || all.single()
}

// purity analyses functions of a module: whether evaluating them is
// pure and terminates, and how it may trap.
type purity struct {
	v    *domains.View
	memo map[string]purityResult
}

type purityResult struct {
	traps trapSet
	ok    bool
}

func newPurity(v *domains.View) *purity {
	return &purity{v: v, memo: map[string]purityResult{}}
}

// noTrapBuiltins are builtins whose calls neither trap nor perform.
var noTrapBuiltins = map[string]bool{"float_sqrt": true, "float_of_int": true, "int_of_float": true, "float_bits": true,
	"float_from_bits": true, "array_len": true, "matrix_rows": true, "matrix_cols": true}

// boundsBuiltins are builtins whose calls trap only on an index out of bounds.
var boundsBuiltins = map[string]bool{"array_get": true, "matrix_get": true}

// function analyses a function value: a lambda, or a reference to a total,
// effect-free global function. ok is false for anything else (a function
// parameter, a partial application, a closure computed at run time).
func (p *purity) function(t *core.Term) (trapSet, bool) {
	switch t.Kind {
	case core.KLam:
		if len(t.Args) != 1 {
			return trapSet{}, false
		}
		return p.term(t.Args[0], bound(nil, t.Binds))
	case core.KVar:
		return p.global(t.Name)
	}
	return trapSet{}, false
}

// global analyses a global function's body; recursion contributes nothing
// beyond the body's own traps.
func (p *purity) global(name string) (trapSet, bool) {
	if r, ok := p.memo[name]; ok {
		return r.traps, r.ok
	}
	d := p.v.Decl(name)
	if d == nil || d.Kind != "fn" || d.Body == nil || !slices.Contains(d.Modifiers, "total") || len(d.Effect.Labels) > 0 || d.Effect.Tail != "" {
		p.memo[name] = purityResult{}
		return trapSet{}, false
	}
	p.memo[name] = purityResult{ok: true}
	traps, ok := p.term(d.Body, bound(nil, d.Params))
	p.memo[name] = purityResult{traps: traps, ok: ok}
	return traps, ok
}

func bound(locals map[string]bool, binds []*core.Binding) map[string]bool {
	out := make(map[string]bool, len(locals)+len(binds))
	for k := range locals {
		out[k] = true
	}
	for _, b := range binds {
		if b != nil {
			out[b.Name] = true
		}
	}
	return out
}

func patternBound(locals map[string]bool, p *core.Pattern) map[string]bool {
	out := bound(locals, nil)
	var visit func(p *core.Pattern)
	visit = func(p *core.Pattern) {
		if p == nil {
			return
		}
		if p.Kind == core.PatVar {
			out[p.Name] = true
		}
		for _, a := range p.Args {
			visit(a)
		}
	}
	visit(p)
	return out
}

// primTraps is the traps of a primitive operator on its operands' type.
func primTraps(t *core.Term) (trapSet, bool) {
	switch t.Name {
	case "+", "-", "*", "pow":
		return trapSet{codes: trapOverflow}, true
	case "/", "%":
		// A literal divisor other than 0 and −1 never traps.
		if len(t.Args) == 2 && t.Args[1].Kind == core.KLit && t.Args[1].Name == "int" {
			switch t.Args[1].Text {
			case "0":
				return trapSet{codes: trapDivZero}, true
			case "-1":
				return trapSet{codes: trapOverflow}, true
			}
			return trapSet{}, true
		}
		return trapSet{codes: trapOverflow | trapDivZero}, true
	case "<<", ">>":
		return trapSet{unknown: true}, true
	case core.PrimAddWrap, core.PrimSubWrap, core.PrimMulWrap, core.DivUnchecked, core.ModUnchecked,
		"&", "|", "^", "=", "≡", "≠", "≤", "≥", "<", ">", "==", "!=", "<=", ">=", "&&", "||", "∧", "∨", "fneg":
		return trapSet{}, true
	}
	for _, f := range core.FloatPrim {
		if t.Name == f {
			return trapSet{}, true
		}
	}
	return trapSet{}, false
}

// term analyses an expression with the given local variables.
func (p *purity) term(t *core.Term, locals map[string]bool) (trapSet, bool) {
	if t == nil || t.IsType() {
		return trapSet{}, true
	}
	var acc trapSet
	sub := func(x *core.Term, l map[string]bool) bool {
		s, ok := p.term(x, l)
		acc = acc.union(s)
		return ok
	}
	args := func(xs []*core.Term) bool {
		for _, x := range xs {
			if !sub(x, locals) {
				return false
			}
		}
		return true
	}
	switch t.Kind {
	case core.KLit, core.KUnit:
		return trapSet{}, true
	case core.KVar:
		// A parameterless global is evaluated where it is named.
		if d := p.v.Decl(t.Name); !locals[t.Name] && d != nil && d.Kind == "fn" && len(d.Params) == 0 {
			return p.global(t.Name)
		}
		return trapSet{}, true
	case core.KPrim:
		s, known := primTraps(t)
		if !known {
			return trapSet{}, false
		}
		acc = s
		ok := args(t.Args)
		return acc, ok
	case core.KLam:
		if len(t.Args) != 1 {
			return trapSet{}, false
		}
		return p.term(t.Args[0], bound(locals, t.Binds))
	case core.KLet:
		if len(t.Args) != 2 || !sub(t.Args[0], locals) {
			return trapSet{}, false
		}
		ok := sub(t.Args[1], bound(locals, t.Binds))
		return acc, ok
	case core.KIf, core.KProd, core.KProj, core.KInl, core.KInr, core.KTick, core.KCast:
		ok := args(t.Args)
		return acc, ok
	case core.KMatch:
		if !args(t.Args) {
			return trapSet{}, false
		}
		for _, c := range t.Cases {
			if !sub(c.Body, patternBound(locals, c.Pattern)) {
				return trapSet{}, false
			}
		}
		return acc, true
	case core.KApp:
		if len(t.Args) == 0 {
			return trapSet{}, false
		}
		callee := t.Args[0]
		if !args(t.Args[1:]) {
			return trapSet{}, false
		}
		switch {
		case callee.Kind == core.KLam:
			ok := sub(callee, locals)
			return acc, ok
		case callee.Kind != core.KVar || locals[callee.Name]:
			return trapSet{}, false
		}
		name := callee.Name
		if _, ok := p.v.Ctor(name); ok {
			return acc, true
		}
		if p.v.Decl(name) != nil {
			s, ok := p.global(name)
			return acc.union(s), ok
		}
		switch {
		case noTrapBuiltins[name]:
			return acc, true
		case boundsBuiltins[name]:
			return acc.union(trapSet{codes: trapBounds}), true
		}
	}
	return trapSet{}, false
}
