package lang

import (
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// GenRefs is what generational-ref decided for one function's reads
// through generational references.
type GenRefs struct {
	Decl string
	// Checked counts the reads that keep their generation check: the
	// reference may have been taken before a free of its slot.
	Checked int
	// Proved counts the reads whose check was removed: the reference was
	// taken from the same generation table value it is read through.
	Proved int
}

// The std::genref operations the pass reads.
const (
	genModule = "std::genref::"
	genRefFn  = genModule + "genRef"
	genGetFn  = genModule + "genGet"
	genFreeFn = genModule + "genFree"
	genLiveFn = genModule + "genLive"
)

// GenerationalRef is generational-ref (IMPLEMENTATION.md §14.3) over the
// std::genref references a module uses. It proves epoch monotonicity —
// std::genref::genFree, the one write of a generation table, adds one
// with checked arithmetic (so a generation never wraps back), and no
// other code of the module writes an array it uses as a generation
// table — and it removes the generation check of every read
// `genGet g vals r` whose reference was bound by `genRef g s` to the same
// table variable g: tables are values, so g still holds the generation r
// recorded and the check cannot fail. Every other read keeps its single
// bounded check, which traps (exit 79) on a stale reference. A module
// that uses no generational reference has nothing for the pass.
func GenerationalRef(v *domains.View) (*core.ModuleData, []GenRefs, error) {
	get := v.Decl(genGetFn)
	if get == nil {
		return nil, nil, nil
	}
	if err := monotoneFree(v); err != nil {
		return nil, nil, err
	}
	fresh, ok := freshRead(get)
	if !ok {
		return nil, nil, domains.Diagnostic(DiagCode, get.Span, "%s is not the generation-checked read of std::genref", genGetFn)
	}
	var report []GenRefs
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Body == nil || d.Kind != "fn" || strings.HasPrefix(d.Name, genModule) {
			continue
		}
		if err := noTableWrites(d); err != nil {
			return nil, nil, err
		}
		rec := GenRefs{Decl: d.Name}
		d.Body = elide(d.Body, map[string]string{}, fresh, &rec)
		if rec.Checked+rec.Proved > 0 {
			report = append(report, rec)
		}
	}
	return &out, report, nil
}

// monotoneFree checks that genFree, when the module has it, is
// `array_set gens s (array_get gens s + 1)` with a checked +.
func monotoneFree(v *domains.View) error {
	free := v.Decl(genFreeFn)
	if free == nil {
		return nil
	}
	bad := domains.Diagnostic(DiagCode, free.Span, "%s does not add one to the slot's generation with checked arithmetic: generations could go back", genFreeFn)
	if len(free.Params) != 2 {
		return bad
	}
	g, s := free.Params[0].Name, free.Params[1].Name
	name, args, ok := core.ArrayCall(free.Body)
	if !ok || name != "array_set" || len(args) != 3 || !isVar(args[0], g) || !isVar(args[1], s) {
		return bad
	}
	inc := args[2]
	if inc.Kind != core.KPrim || inc.Name != "+" || len(inc.Args) != 2 || inc.Args[1].Kind != core.KLit || inc.Args[1].Value != 1 {
		return bad
	}
	name, args, ok = core.ArrayCall(inc.Args[0])
	if !ok || name != "array_get" || len(args) != 2 || !isVar(args[0], g) || !isVar(args[1], s) {
		return bad
	}
	return nil
}

func isVar(t *core.Term, name string) bool { return t != nil && t.Kind == core.KVar && t.Name == name }

// noTableWrites rejects a function that updates an array it also uses as
// a generation table other than through genFree.
func noTableWrites(d *core.Decl) error {
	tables := map[string]bool{}
	rewrite.Walk(d.Body, func(t *core.Term) bool {
		head, args := rewrite.Head(t)
		switch head {
		case genRefFn, genGetFn, genFreeFn, genLiveFn:
			if values := runtimeArgs(head, args); len(values) > 0 && values[0].Kind == core.KVar {
				tables[values[0].Name] = true
			}
		}
		return true
	})
	var err error
	rewrite.Walk(d.Body, func(t *core.Term) bool {
		name, args, ok := core.ArrayCall(t)
		if err == nil && ok && len(args) > 0 && args[0].Kind == core.KVar && tables[args[0].Name] {
			switch name {
			case "array_set", core.ArraySetUnchecked, core.ArraySetInPlace, core.ArraySetInPlaceUnchecked:
				err = domains.Diagnostic(DiagCode, t.Span, "%s: %s writes generation table %s outside %s: a generation could go back and a stale reference pass its check", d.Name, name, args[0].Name, genFreeFn)
			}
		}
		return err == nil
	})
	return err
}

// runtimeArgs drops the erased type arguments of an application of a
// std::genref function: genGet takes its element type first.
func runtimeArgs(head string, args []*core.Term) []*core.Term {
	if head == genGetFn && len(args) > 0 {
		return args[1:]
	}
	return args
}

// freshRead returns genGet's read without its check: the term x of its
// body `generation_check g e x`, with genGet's parameters free.
func freshRead(get *core.Decl) (*readTemplate, bool) {
	head, args := rewrite.Head(get.Body)
	if head != "generation_check" || len(args) < core.BuiltinTypeArgs(head) {
		return nil, false
	}
	values := args[core.BuiltinTypeArgs(head):]
	if len(values) != 3 || len(get.Params) != 4 {
		return nil, false
	}
	return &readTemplate{read: values[2], params: get.Params}, true
}

// readTemplate is genGet's unchecked read over its parameters (the
// element type, the table, the values, the reference).
type readTemplate struct {
	read   *core.Term
	params []*core.Binding
}

// instantiate is the unchecked read for one call's arguments.
func (r *readTemplate) instantiate(args []*core.Term, span ir.Span) *core.Term {
	sub := map[string]*core.Term{}
	for i, p := range r.params {
		if i < len(args) {
			sub[p.Name] = args[i]
		}
	}
	return rewrite.Deep(r.read, func(n *core.Term) *core.Term {
		if n.Kind == core.KVar {
			if a, ok := sub[n.Name]; ok {
				return a
			}
		}
		n.Span = span
		return n
	}, nil)
}

// elide removes the checks of reads proved fresh. env maps a reference
// variable to the table variable it was taken from, for the references
// bound by `let r = genRef g s` in scope whose table has not been
// rebound since.
func elide(t *core.Term, env map[string]string, fresh *readTemplate, rec *GenRefs) *core.Term {
	return rewrite.Term(t, func(n *core.Term) (*core.Term, bool) {
		switch {
		case n.Kind == core.KLet && len(n.Binds) == 1 && len(n.Args) == 2:
			name := n.Binds[0].Name
			value := elide(n.Args[0], env, fresh, rec)
			inner := shadow(env, name)
			if head, args := rewrite.Head(n.Args[0]); head == genRefFn {
				if values := runtimeArgs(head, args); len(values) == 2 && values[0].Kind == core.KVar && values[0].Name != name {
					inner[name] = values[0].Name
				}
			}
			l := *n
			l.Args = []*core.Term{value, elide(n.Args[1], inner, fresh, rec)}
			return &l, true
		case n.Kind == core.KApp:
			head, args := rewrite.Head(n)
			if head != genGetFn {
				break
			}
			values := runtimeArgs(head, args)
			if len(values) == 3 && values[0].Kind == core.KVar && values[2].Kind == core.KVar && env[values[2].Name] == values[0].Name {
				rec.Proved++
				return fresh.instantiate(args, n.Span), true
			}
			rec.Checked++
		case len(n.Binds) > 0 || len(n.Cases) > 0:
			// Any other binder may shadow a table or a reference.
			inner := env
			for _, b := range n.Binds {
				if b != nil {
					inner = shadow(inner, b.Name)
				}
			}
			for _, c := range n.Cases {
				if c != nil {
					for _, x := range patternVars(c.Pattern, nil) {
						inner = shadow(inner, x)
					}
				}
			}
			if len(inner) == len(env) {
				break
			}
			out := *n
			out.Args = slices.Clone(n.Args)
			for i, a := range n.Args {
				out.Args[i] = elide(a, inner, fresh, rec)
			}
			out.Cases = slices.Clone(n.Cases)
			for i, c := range n.Cases {
				if c != nil {
					nc := *c
					nc.Body = elide(c.Body, inner, fresh, rec)
					out.Cases[i] = &nc
				}
			}
			return &out, true
		}
		return nil, false
	})
}

// shadow is env without the references a new binding of name hides: the
// reference itself, or every reference taken from a table named name.
func shadow(env map[string]string, name string) map[string]string {
	out := make(map[string]string, len(env))
	for r, g := range env {
		if r != name && g != name {
			out[r] = g
		}
	}
	return out
}

func patternVars(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, a := range p.Args {
		out = patternVars(a, out)
	}
	return out
}
