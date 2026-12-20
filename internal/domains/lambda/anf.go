// Package lambda implements the typed-lowering passes of §20.8 on the
// module's CORE: the bridge from higher-order, effectful CORE to the
// first-order MIR the backend compiles. HILANG's pipeline already performs
// each stage, so the passes certify the stages the compiler runs instead
// of re-implementing them on a model language:
//
//   - anf-convert converts the effectful functions to A-normal form as a
//     typed CORE→CORE transformation and has the kernel re-admit the
//     result, proving the evaluation order the backend's SSA construction
//     makes explicit is type-preserving. The converted module is not
//     substituted: SSA construction names the same intermediates in the
//     same order, so ANF in CORE would change no instruction.
//   - cps-convert certifies the effect lowering (core.LowerEffects): HILANG
//     lowers handlers by generalized evidence passing with defunctionalized
//     continuations only for clauses that do not resume in tail position
//     (choices.md C17), a selective CPS that never allocates a continuation
//     for a tail-resumptive operation. Full CPS would heap-allocate a
//     continuation per call and is not used.
//   - closure-convert and defunctionalize certify core.Defunctionalize,
//     which converts closures to records and removes higher-order calls in
//     one step: every closure captures exactly the free variables of its
//     λ (space safety), and the result is first-order.
//   - variant-gen adds provably equivalent variants of @[diverse(n)]
//     functions; wasm-lower and ebpf-lower validate the backend's Wasm and
//     eBPF output.
package lambda

import (
	"fmt"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the typed-lowering passes.
const DiagCode = "domain-lambda"

// Effectful lists the module's own functions whose bodies perform an
// operation or call an effectful function: the functions whose evaluation
// order the effect rows make observable.
func Effectful(md *core.ModuleData) []*core.Decl {
	var out []*core.Decl
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind == "fn" && d.Body != nil && (len(d.Effect.Labels) > 0 || d.Effect.Tail != "") && !foreign(d.Name) {
			out = append(out, d)
		}
	}
	return out
}

func foreign(name string) bool {
	for i := 0; i+1 < len(name); i++ {
		if name[i] == ':' && name[i+1] == ':' {
			return true
		}
	}
	return false
}

// ANFResult is the A-normal form of the effectful functions.
type ANFResult struct {
	Module *core.ModuleData
	// Named is the number of intermediates each function's ANF names.
	Named map[string]int
}

// ANF converts the effectful functions of md to A-normal form: every
// operand of an application, a primitive, a perform or a tuple that
// performs an effect is bound by a let to a fresh variable, in evaluation
// order (left to right); effectful conditions and scrutinees are bound
// before the branch. Branches, λ bodies and let bodies are converted in
// place, and the operands of the short-circuit connectives stay where they
// are. The result is re-admitted by the kernel.
func ANF(md *core.ModuleData) (ANFResult, error) {
	fns := Effectful(md)
	if len(fns) == 0 {
		return ANFResult{}, nil
	}
	out := *md
	out.Decls = slices.Clone(md.Decls)
	res := ANFResult{Module: &out, Named: map[string]int{}}
	for i := range out.Decls {
		d := &out.Decls[i]
		if !slices.ContainsFunc(fns, func(f *core.Decl) bool { return f.Name == d.Name }) {
			continue
		}
		a := &anf{}
		d.Body = a.term(d.Body)
		if !IsANF(d.Body) {
			return ANFResult{}, fmt.Errorf("lambda: %s is not in A-normal form after conversion", d.Name)
		}
		res.Named[d.Name] = a.n
	}
	rc, err := core.Recertify(out)
	if err != nil {
		return ANFResult{}, fmt.Errorf("lambda: the A-normal form needs new obligations: %w", err)
	}
	data := core.Encode(rc)
	if err := core.Check(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)}); err != nil {
		return ANFResult{}, fmt.Errorf("lambda: the kernel rejects the A-normal form: %w", err)
	}
	return res, nil
}

type anf struct{ n int }

type binding struct {
	name string
	val  *core.Term
}

func (a *anf) fresh() string {
	a.n++
	return fmt.Sprintf("anf%%%d", a.n)
}

// atomic reports whether t needs no name: a variable, a literal, a λ (a
// value) or a type, proof or unit.
func atomic(t *core.Term) bool {
	switch t.Kind {
	case core.KVar, core.KLit, core.KUnit, core.KLam, core.KProof:
		return true
	}
	return t.IsType()
}

// operand converts t and, when it performs an effect, binds it to a
// fresh variable appended to binds. Effect-free operands stay in place:
// their evaluation order is unobservable, and leaving them keeps the
// arguments the kernel's termination and refinement checks read (the
// decreasing argument of a recursive call) as written.
func (a *anf) operand(t *core.Term, binds *[]binding) *core.Term {
	if t == nil {
		return nil
	}
	c := a.term(t)
	if atomic(c) || len(c.Effect.Labels) == 0 && c.Effect.Tail == "" {
		return c
	}
	name := a.fresh()
	*binds = append(*binds, binding{name, c})
	return &core.Term{Kind: core.KVar, Name: name, Type: c.Type, Span: c.Span}
}

// wrap nests body under the bindings, the first outermost.
func wrap(binds []binding, body *core.Term) *core.Term {
	for i := len(binds) - 1; i >= 0; i-- {
		b := binds[i]
		body = &core.Term{Kind: core.KLet, Span: b.val.Span,
			Binds:  []*core.Binding{{Name: b.name, Mult: ir.Unrestricted, Type: b.val.Type, Span: b.val.Span}},
			Args:   []*core.Term{b.val, body},
			Type:   body.Type,
			Effect: domains.UnionRow(b.val.Effect, body.Effect)}
	}
	return body
}

func (a *anf) term(t *core.Term) *core.Term {
	if t == nil || atomic(t) && t.Kind != core.KLam {
		return t
	}
	c := *t
	switch t.Kind {
	case core.KLam:
		c.Args = slices.Clone(t.Args)
		for i := range c.Args {
			c.Args[i] = a.term(c.Args[i])
		}
		return &c
	case core.KPrim:
		if t.Name == "&&" || t.Name == "||" || t.Name == "∧" || t.Name == "∨" {
			c.Args = slices.Clone(t.Args)
			for i := range c.Args {
				c.Args[i] = a.term(c.Args[i])
			}
			return &c
		}
		fallthrough
	case core.KApp, core.KPerform, core.KProd:
		var binds []binding
		c.Args = slices.Clone(t.Args)
		for i, arg := range t.Args {
			if t.Kind == core.KApp && i == 0 {
				c.Args[i] = a.term(arg)
				continue
			}
			c.Args[i] = a.operand(arg, &binds)
		}
		return wrap(binds, &c)
	case core.KIf, core.KMatch:
		var binds []binding
		c.Args = slices.Clone(t.Args)
		if len(c.Args) > 0 {
			c.Args[0] = a.operand(t.Args[0], &binds)
		}
		for i := 1; i < len(c.Args); i++ {
			c.Args[i] = a.term(t.Args[i])
		}
		if len(t.Cases) > 0 {
			c.Cases = make([]*core.Case, len(t.Cases))
			for i, k := range t.Cases {
				nk := *k
				nk.Body = a.term(k.Body)
				c.Cases[i] = &nk
			}
		}
		return wrap(binds, &c)
	}
	// Any other construct (let, handle, region, …): convert its parts in
	// place.
	if len(t.Args) > 0 {
		c.Args = slices.Clone(t.Args)
		for i := range c.Args {
			c.Args[i] = a.term(c.Args[i])
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = make([]*core.Case, len(t.Cases))
		for i, k := range t.Cases {
			nk := *k
			nk.Body = a.term(k.Body)
			c.Cases[i] = &nk
		}
	}
	return &c
}

// IsANF reports whether every operand position of t holds an atom or an
// effect-free term.
func IsANF(t *core.Term) bool {
	if t == nil {
		return true
	}
	switch t.Kind {
	case core.KPrim:
		if t.Name == "&&" || t.Name == "||" || t.Name == "∧" || t.Name == "∨" {
			break
		}
		fallthrough
	case core.KApp, core.KPerform, core.KProd:
		for i, arg := range t.Args {
			if t.Kind == core.KApp && i == 0 {
				continue
			}
			if !named(arg) {
				return false
			}
		}
	case core.KIf, core.KMatch:
		if len(t.Args) > 0 && !named(t.Args[0]) {
			return false
		}
	}
	for _, arg := range t.Args {
		if !IsANF(arg) {
			return false
		}
	}
	for _, k := range t.Cases {
		if !IsANF(k.Body) {
			return false
		}
	}
	return true
}

// named reports an operand ANF leaves in place.
func named(t *core.Term) bool {
	return t == nil || atomic(t) || len(t.Effect.Labels) == 0 && t.Effect.Tail == ""
}
