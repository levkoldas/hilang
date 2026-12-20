package core

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/ir"
)

// The closure ABI. Within one module closures are defunctionalized: a
// closure is a constructor of Fn% and applying it is a direct call of
// apply%k. A closure that crosses to code another object compiled — an
// argument of a function another HILANG object exports (separate
// compilation) or a callback a C function takes — is a pair of machine
// words instead: a code address and an environment. The code is called
// with the closure's k arguments followed by the environment and returns
// its result:
//
//   - Passing a closure out: the environment is the closure value itself
//     (a Fn% word) and the code the address of closure%entry%k (args…,
//     env) = apply%k env args…, a function defunctionalization generates
//     for every such k and marks ModifierAddressTaken: it is entered by
//     an indirect call, so the effect lowering takes it as a root whose
//     environment may hold any closure that escaped.
//   - Receiving a closure: a function exported with closure parameters is
//     compiled as a wrapper under the exported name taking each closure as
//     its two words, which wraps them in an imported-closure constructor
//     of Fn% and calls the function itself (renamed name%ho). apply%k on
//     that constructor is the indirect call call%indirect code args… env,
//     whose head carries the closure type's declared row: the call's
//     mod/ref summary (A10).
//
// Only first-order closures cross: every argument and the result of the
// function type are first-order values, and its row has no effect a
// caller handles (the compiler's exportable).

const (
	// ModifierExtern marks a function another object defines (separate
	// compilation); a call to one is a relocation.
	ModifierExtern = "extern"
	// ModifierAddressTaken marks a generated function entered by an
	// indirect call: a closure ABI entry.
	ModifierAddressTaken = "address-taken"
	// CallIndirectBuiltin is call%indirect code a1 … ak env: the call of an
	// imported closure's code. The head's Effect is the closure type's
	// declared row.
	CallIndirectBuiltin = "call%indirect"

	closureEntryPrefix = "closure%entry%"
	higherOrderSuffix  = "%ho"
	codeField          = "code%"
	envField           = "env%"
)

// ClosureEntryName is the closure ABI entry of closures applied to k
// arguments: closure%entry%k (a1 … ak) (env) = apply%k env a1 … ak.
func ClosureEntryName(k int) string { return fmt.Sprintf("%s%d", closureEntryPrefix, k) }

// ClosureArity is the number of arguments a value of function type t
// takes (the binders of its arrows, curried ones included) and the row
// its application performs; ok is false when t is not a function type.
func ClosureArity(t *Term) (k int, row Row, ok bool) {
	params, _, row, ok := ClosureType(t)
	return len(params), row, ok && len(params) > 0
}

// ClosureType splits function type t into the binders of its arrows
// that are not erased (curried ones included), the result after them and
// the row their application performs; ok is false when t is not a
// function type.
func ClosureType(t *Term) (params []*Binding, result *Term, row Row, ok bool) {
	t = unwrapComputation(t)
	if t == nil || t.Kind != KPi {
		return nil, nil, Row{}, false
	}
	for t != nil && t.Kind == KPi {
		for _, b := range t.Binds {
			if b != nil && b.Mult != ir.Erased {
				params = append(params, b)
			}
		}
		row = rowUnion(row, t.Effect)
		if len(t.Args) == 0 {
			return params, nil, row, true
		}
		next := t.Args[0]
		if next != nil && next.Kind == KComputation {
			row = rowUnion(row, next.Effect)
		}
		t = unwrapComputation(next)
	}
	return params, t, row, true
}

// ClosureParams is, for each parameter of a function that passes
// closures by the closure ABI (one marked ModifierExtern or
// ModifierExport, or a foreign function), the number of arguments its
// closure takes, 0 for a parameter that is not a closure.
func ClosureParams(d *Decl) []int {
	out := make([]int, len(d.Params))
	for i, p := range d.Params {
		if p == nil || p.Mult == ir.Erased || p.Implicit || p.Instance {
			continue
		}
		if k, _, ok := ClosureArity(p.Type); ok {
			out[i] = k
		}
	}
	return out
}

// passesClosures reports whether d takes a closure by the closure ABI:
// another object's function (separate compilation) or C's.
func passesClosures(d *Decl) bool {
	if !slices.Contains(d.Modifiers, ModifierExtern) {
		if _, _, foreign, _ := ForeignAttr(d); !foreign {
			return false
		}
	}
	return slices.ContainsFunc(ClosureParams(d), func(k int) bool { return k > 0 })
}

// exportsClosures reports whether d is exported with closure parameters.
func exportsClosures(d *Decl) bool {
	return d.Kind == "fn" && d.Body != nil && slices.Contains(d.Modifiers, ModifierExport) &&
		slices.ContainsFunc(ClosureParams(d), func(k int) bool { return k > 0 })
}

// rowLabels is a row's labels, sorted, and whether it is open.
func rowLabels(r Row) ([]string, bool) {
	labels := slices.Clone(r.Labels)
	sort.Strings(labels)
	return slices.Compact(labels), r.Tail != ""
}

// splitClosureExports rewrites every function exported with closure
// parameters into the wrapper the closure ABI calls and the function
// itself, renamed name%ho, whose callers in md call it directly. The
// wrapper takes each closure parameter as two words; the imported
// closure constructors it builds are registered with d.
func (d *defunc) splitClosureExports(md *ModuleData) {
	renamed := map[string]string{}
	for i := range md.Decls {
		if exportsClosures(&md.Decls[i]) {
			renamed[md.Decls[i].Name] = md.Decls[i].Name + higherOrderSuffix
		}
	}
	if len(renamed) == 0 {
		return
	}
	for i := range md.Decls {
		decl := &md.Decls[i]
		decl.Clauses = slices.Clone(decl.Clauses) // shared with the input module
		for from, to := range renamed {
			if decl.Body != nil {
				decl.Body = substTerm(decl.Body, from, varTerm(to))
			}
			for ci, c := range decl.Clauses {
				nc := *c
				nc.Body = substTerm(c.Body, from, varTerm(to))
				decl.Clauses[ci] = &nc
			}
		}
	}
	n := len(md.Decls)
	for i := range n {
		inner := &md.Decls[i]
		to, ok := renamed[inner.Name]
		if !ok {
			continue
		}
		wrapper := Decl{Kind: "fn", Name: inner.Name, Result: inner.Result, Effect: inner.Effect,
			Modifiers: slices.Clone(inner.Modifiers), Span: inner.Span}
		call := &Term{Kind: KApp, Args: []*Term{varTerm(to)}}
		for pi, p := range inner.Params {
			k, row, isClosure := 0, Row{}, false
			if p != nil && p.Mult != ir.Erased && !p.Implicit && !p.Instance {
				k, row, isClosure = ClosureArity(p.Type)
			}
			if !isClosure {
				wrapper.Params = append(wrapper.Params, p)
				call.Args = append(call.Args, varTerm(p.Name))
				continue
			}
			code, env := fmt.Sprintf("%s%%code%d", p.Name, pi), fmt.Sprintf("%s%%env%d", p.Name, pi)
			for _, w := range []string{code, env} {
				wrapper.Params = append(wrapper.Params, &Binding{Name: w, Mult: ir.Unrestricted, Type: con("Int")})
			}
			c := d.newClosure(&closure{arity: k, fields: []string{codeField, envField}, imported: true, row: row})
			call.Args = append(call.Args, construct(c, []string{code, env}))
		}
		wrapper.Body = call
		inner.Name = to
		inner.Modifiers = slices.DeleteFunc(slices.Clone(inner.Modifiers), func(m string) bool { return m == ModifierExport })
		md.Decls = append(md.Decls, wrapper)
	}
}

// indirectCall is the body of apply on an imported closure: its code
// called with args and its environment.
func indirectCall(c *closure, args []*Term) *Term {
	head := varTerm(CallIndirectBuiltin)
	head.Effect = c.row
	return &Term{Kind: KApp, Args: append(append([]*Term{head, varTerm(codeField)}, args...), varTerm(envField))}
}

// closureEntries declares closure%entry%k for every k some closure ABI
// call passes a closure of k arguments to.
func (d *defunc) closureEntries() []Decl {
	ks := make([]int, 0, len(d.entries))
	for k := range d.entries {
		ks = append(ks, k)
	}
	sort.Ints(ks)
	out := make([]Decl, 0, len(ks))
	for _, k := range ks {
		var params []*Binding
		args := make([]*Term, 0, k)
		for i := range k {
			name := fmt.Sprintf("a%%%d", i+1)
			params = append(params, &Binding{Name: name, Mult: ir.Unrestricted, Type: con("Int")})
			args = append(args, varTerm(name))
		}
		params = append(params, &Binding{Name: envField, Mult: ir.Unrestricted, Type: con(fnDataName)})
		out = append(out, Decl{Kind: "fn", Name: ClosureEntryName(k), Params: params, Result: con("Int"),
			Modifiers: []string{ModifierAddressTaken},
			Body:      d.applyCall(varTerm(envField), args)})
	}
	return out
}

// IsClosureEntry reports whether name is a closure ABI entry.
func IsClosureEntry(name string) bool { return strings.HasPrefix(name, closureEntryPrefix) }
