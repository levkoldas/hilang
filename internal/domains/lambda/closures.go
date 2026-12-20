package lambda

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/query"
)

// Closure is one closure the compiler builds: its constructor, the
// variables it captures, and the apply function that dispatches on it.
type Closure struct {
	Ctor     string   `json:"ctor"`
	Captures []string `json:"captures"`
	Apply    string   `json:"apply"`
}

// Closures is the certified defunctionalization of a module.
type Closures struct {
	Module   core.ModuleData
	Closures []Closure
	Lambdas  int // λ terms in the module's own declarations
	// LinearCaptures are the linear variables some λ captures: the
	// closure carrying one is used linearly (the kernel's QTT check).
	LinearCaptures []string
}

// HigherOrder reports whether the module's own code builds closures: a λ
// or a function used as a value.
func HigherOrder(md *core.ModuleData) bool {
	_, n, err := core.Defunctionalize(*md)
	return err == nil && n > 0
}

// Defunctionalize runs the compiler's closure conversion and
// defunctionalization (core.Defunctionalize) and certifies the result:
// no λ remains and every application's head is a top-level function, a
// constructor, a builtin or an apply function (first-order); every
// closure's apply arm uses each captured field (the closure is space-safe:
// it keeps nothing its code does not need); and every apply arm matches a
// closure constructor of the generated data type.
func Defunctionalize(md *core.ModuleData) (Closures, error) {
	out, n, err := core.Defunctionalize(*md)
	if err != nil {
		return Closures{}, err
	}
	c := Closures{Module: out}
	if n == 0 {
		return c, nil
	}
	ctors := map[string]bool{}
	fns := map[string]bool{}
	for i := range out.Decls {
		d := &out.Decls[i]
		for _, k := range d.Ctors {
			ctors[k.Name] = true
		}
		if d.Kind == "fn" {
			fns[d.Name] = true
		}
	}
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Body == nil {
			continue
		}
		if err := firstOrder(d.Body, ctors, fns, locals(d)); err != nil {
			return Closures{}, fmt.Errorf("lambda: %s after defunctionalization: %w", d.Name, err)
		}
		if !strings.HasPrefix(d.Name, "apply%") || d.Body.Kind != core.KMatch {
			continue
		}
		for _, k := range d.Body.Cases {
			if k.Pattern == nil || k.Pattern.Kind != core.PatCtor || !ctors[k.Pattern.Name] {
				return Closures{}, fmt.Errorf("lambda: %s dispatches on %v, not a closure constructor", d.Name, k.Pattern)
			}
			var fields []string
			for _, p := range k.Pattern.Args {
				if p != nil && p.Kind == core.PatVar {
					fields = append(fields, p.Name)
				}
			}
			used := map[string]bool{}
			freeVars(k.Body, map[string]bool{}, used)
			for _, f := range fields {
				if !used[f] {
					return Closures{}, fmt.Errorf("lambda: closure %s captures %s, which its code never reads: the closure is not space-safe", k.Pattern.Name, f)
				}
			}
			if !slices.ContainsFunc(c.Closures, func(x Closure) bool { return x.Ctor == k.Pattern.Name }) {
				c.Closures = append(c.Closures, Closure{Ctor: k.Pattern.Name, Captures: nonNil(fields), Apply: d.Name})
			}
		}
	}
	sort.Slice(c.Closures, func(i, j int) bool { return c.Closures[i].Ctor < c.Closures[j].Ctor })
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Body == nil || foreign(d.Name) {
			continue
		}
		mults := map[string]ir.Mult{}
		for _, p := range d.Params {
			if p != nil {
				mults[p.Name] = p.Mult
			}
		}
		lambdas(d.Body, mults, func(lam *core.Term, captured []string) {
			c.Lambdas++
			for _, x := range captured {
				if mults[x] == ir.Linear && !slices.Contains(c.LinearCaptures, x) {
					c.LinearCaptures = append(c.LinearCaptures, x)
				}
			}
		})
	}
	return c, nil
}

func nonNil(xs []string) []string {
	if xs == nil {
		return []string{}
	}
	return xs
}

// locals are the names a declaration binds: its parameters and every
// binder and pattern variable of its body.
func locals(d *core.Decl) map[string]bool {
	out := map[string]bool{}
	for _, p := range d.Params {
		if p != nil {
			out[p.Name] = true
		}
	}
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil {
			return
		}
		for _, b := range t.Binds {
			if b != nil {
				out[b.Name] = true
			}
		}
		for _, a := range t.Args {
			walk(a)
		}
		for _, k := range t.Cases {
			for _, n := range patternVars(k.Pattern) {
				out[n] = true
			}
			walk(k.Body)
		}
	}
	walk(d.Body)
	return out
}

func patternVars(p *core.Pattern) []string {
	if p == nil {
		return nil
	}
	var out []string
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, a := range p.Args {
		out = append(out, patternVars(a)...)
	}
	return out
}

// firstOrder checks that no λ remains and every head is known.
func firstOrder(t *core.Term, ctors, fns, locals map[string]bool) error {
	if t == nil {
		return nil
	}
	if t.Kind == core.KLam {
		return fmt.Errorf("a λ remains at %v", t.Span)
	}
	if t.Kind == core.KApp && len(t.Args) > 0 {
		h := t.Args[0]
		switch {
		case h.Kind != core.KVar:
			return fmt.Errorf("an application of a computed function remains at %v", t.Span)
		case locals[h.Name] && !fns[h.Name]:
			return fmt.Errorf("an application of the local %s remains at %v", h.Name, t.Span)
		}
	}
	for _, a := range t.Args {
		if err := firstOrder(a, ctors, fns, locals); err != nil {
			return err
		}
	}
	for _, k := range t.Cases {
		if err := firstOrder(k.Body, ctors, fns, locals); err != nil {
			return err
		}
	}
	return nil
}

// freeVars adds the variables t reads that bound does not bind.
func freeVars(t *core.Term, bound map[string]bool, out map[string]bool) {
	if t == nil {
		return
	}
	if t.Kind == core.KVar && !bound[t.Name] {
		out[t.Name] = true
	}
	inner := bound
	if len(t.Binds) > 0 {
		inner = make(map[string]bool, len(bound)+len(t.Binds))
		for k := range bound {
			inner[k] = true
		}
		for _, b := range t.Binds {
			if b != nil {
				inner[b.Name] = true
			}
		}
	}
	for i, a := range t.Args {
		// A let's value is outside its binder's scope.
		if t.Kind == core.KLet && i == 0 {
			freeVars(a, bound, out)
			continue
		}
		freeVars(a, inner, out)
	}
	for _, k := range t.Cases {
		pv := patternVars(k.Pattern)
		b := make(map[string]bool, len(inner)+len(pv))
		for x := range inner {
			b[x] = true
		}
		for _, x := range pv {
			b[x] = true
		}
		freeVars(k.Body, b, out)
	}
}

// lambdas visits every λ of t with the enclosing locals it captures.
func lambdas(t *core.Term, scope map[string]ir.Mult, visit func(*core.Term, []string)) {
	if t == nil {
		return
	}
	if t.Kind == core.KLam {
		free := map[string]bool{}
		freeVars(t, map[string]bool{}, free)
		var captured []string
		for x := range free {
			if _, local := scope[x]; local {
				captured = append(captured, x)
			}
		}
		sort.Strings(captured)
		visit(t, captured)
	}
	inner := scope
	if len(t.Binds) > 0 {
		inner = make(map[string]ir.Mult, len(scope)+len(t.Binds))
		for k, m := range scope {
			inner[k] = m
		}
		for _, b := range t.Binds {
			if b != nil {
				inner[b.Name] = b.Mult
			}
		}
	}
	for _, a := range t.Args {
		lambdas(a, inner, visit)
	}
	for _, k := range t.Cases {
		ks := inner
		if pv := patternVars(k.Pattern); len(pv) > 0 {
			ks = make(map[string]ir.Mult, len(inner)+len(pv))
			for x, m := range inner {
				ks[x] = m
			}
			for _, x := range pv {
				ks[x] = ir.Unrestricted
			}
		}
		lambdas(k.Body, ks, visit)
	}
}

// Validation is the end-to-end check of the lowering chain on an entry.
type Validation struct {
	Entry  string    `json:"entry"`
	Inputs [][]int64 `json:"inputs"`
	Values []int64   `json:"values"`
}

// Validate runs the module's entry through the whole lowering chain —
// defunctionalization, effect lowering, SSA construction — with the
// backend's reference interpreter on the MIR, and compares it with the
// evaluation of the CORE entry on the same arguments. It applies when the
// entry is a total, effect-free function of at most two Int parameters
// whose results the CORE evaluator computes; ok is false otherwise.
func Validate(md *core.ModuleData, v *domains.View) (Validation, bool, error) {
	entry := backend.EntryOf(*md)
	if entry == nil || len(entry.Params) > 2 || len(entry.Effect.Labels) > 0 || entry.Effect.Tail != "" || !slices.Contains(entry.Modifiers, "total") {
		return Validation{}, false, nil
	}
	for _, p := range entry.Params {
		if p == nil || p.Type == nil || p.Type.Kind != core.KCon || p.Type.Name != "Int" && p.Type.Name != "Nat" {
			return Validation{}, false, nil
		}
	}
	store, err := query.NewStore("")
	if err != nil {
		return Validation{}, false, err
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	mod, rep, err := backend.Lower(*md, hash.Bytes(core.Encode(*md)), backend.Options{Target: backend.X86_64, Opt: 0}, engine)
	if err != nil {
		return Validation{}, false, fmt.Errorf("lambda: lowering %s: %w", entry.Name, err)
	}
	v.NoteRefused(rep.ChangesRefused)
	val := Validation{Entry: entry.Name}
	inputs := [][]int64{{}}
	for range entry.Params {
		var next [][]int64
		for _, in := range inputs {
			for _, x := range []int64{0, 1, 5} {
				next = append(next, append(slices.Clone(in), x))
			}
		}
		inputs = next
	}
	ev := v.Evaluator()
	for _, in := range inputs {
		app := &core.Term{Kind: core.KVar, Name: entry.Name, Type: entry.Result}
		env := map[string]domains.Value{}
		if len(in) > 0 {
			app = &core.Term{Kind: core.KApp, Args: []*core.Term{app}, Type: entry.Result}
			for i, x := range in {
				name := fmt.Sprintf("arg%%%d", i)
				env[name] = domains.Value{Kind: domains.VInt, Int: x}
				app.Args = append(app.Args, &core.Term{Kind: core.KVar, Name: name})
			}
		}
		want, ok := ev.Eval(app, env)
		if !ok || want.Kind != domains.VInt && want.Kind != domains.VNat {
			return Validation{}, false, nil
		}
		args := make([]uint64, len(in))
		for i, x := range in {
			args[i] = uint64(x)
		}
		run, err := backend.Interpret(mod, args, 1<<22, nil)
		if err != nil {
			return Validation{}, false, fmt.Errorf("lambda: running the lowered %s on %v: %w", entry.Name, in, err)
		}
		if run.Trapped || int64(run.Exit) != want.Int {
			return Validation{}, false, fmt.Errorf("lambda: the lowered %s computes %d on %v, its CORE %d", entry.Name, int64(run.Exit), in, want.Int)
		}
		val.Inputs = append(val.Inputs, in)
		val.Values = append(val.Values, want.Int)
	}
	return val, true, nil
}

// Diagnostic is a lowering failure at a declaration.
func Diagnostic(d *core.Decl, format string, args ...any) error {
	return domains.Diagnostic(DiagCode, d.Span, format, args...)
}
