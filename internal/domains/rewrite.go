package domains

import (
	"fmt"
	"slices"
	"sort"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Helpers for Transform passes that add generated code to a module and
// rewrite terms of its declarations.

// Generate elaborates src, a HILANG module whose declarations use only the
// builtins, and returns the named declarations with every span set to
// span (the source construct they implement).
func Generate(src string, span ir.Span, names ...string) ([]core.Decl, error) {
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		return nil, fmt.Errorf("generated code: %w", err)
	}
	md, err := core.Decode(m)
	if err != nil {
		return nil, err
	}
	out := make([]core.Decl, 0, len(names))
	for _, n := range names {
		i := slices.IndexFunc(md.Decls, func(d core.Decl) bool { return d.Name == n })
		if i < 0 {
			return nil, fmt.Errorf("generated code: %s is missing", n)
		}
		d := md.Decls[i]
		respan(&d, span)
		out = append(out, d)
	}
	return out, nil
}

// FreshName is base, or base with the smallest suffix 2, 3, … that no
// declaration of md uses.
func FreshName(md *core.ModuleData, base string) string {
	name := base
	for k := 2; slices.ContainsFunc(md.Decls, func(d core.Decl) bool { return d.Name == name }); k++ {
		name = fmt.Sprintf("%s%d", base, k)
	}
	return name
}

// FnRef is a reference to the function d, typed by its signature.
func FnRef(d *core.Decl, span ir.Span) *core.Term {
	result := d.Result
	for i := len(d.Params) - 1; i >= 0; i-- {
		result = &core.Term{Kind: core.KPi, Binds: []*core.Binding{d.Params[i]}, Args: []*core.Term{result},
			Effect: d.Effect, Grade: d.Grade, Type: &core.Term{Kind: core.KType}}
	}
	return &core.Term{Kind: core.KVar, Name: d.Name, Type: result, Span: span}
}

// Call applies the function d to args.
func Call(d *core.Decl, span ir.Span, args ...*core.Term) *core.Term {
	return &core.Term{Kind: core.KApp, Args: append([]*core.Term{FnRef(d, span)}, args...), Type: d.Result, Effect: d.Effect, Span: span}
}

// Replace copies the path of t down to old (by identity) with old replaced
// by new; subterms off the path are shared.
func Replace(t, old, new *core.Term) *core.Term {
	if t == nil {
		return nil
	}
	if t == old {
		return new
	}
	c := *t
	changed := false
	if len(t.Args) > 0 {
		c.Args = slices.Clone(t.Args)
		for i, a := range t.Args {
			if r := Replace(a, old, new); r != a {
				c.Args[i], changed = r, true
			}
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = slices.Clone(t.Cases)
		for i, k := range t.Cases {
			if r := Replace(k.Body, old, new); r != k.Body {
				nk := *k
				nk.Body = r
				c.Cases[i], changed = &nk, true
			}
		}
	}
	if !changed {
		return t
	}
	return &c
}

// UnionRow is the row with the labels of a and b, sorted.
func UnionRow(a, b core.Row) core.Row {
	out := core.Row{Labels: slices.Clone(a.Labels), Tail: a.Tail}
	for _, l := range b.Labels {
		if !slices.Contains(out.Labels, l) {
			out.Labels = append(out.Labels, l)
		}
	}
	sort.Strings(out.Labels)
	return out
}

// ReplaceLabel rewrites every row recorded in t (on terms and their
// types) that holds label: label is removed and the labels of with are
// added.
func ReplaceLabel(t *core.Term, label string, with core.Row) *core.Term {
	if t == nil {
		return nil
	}
	c := *t
	changed := false
	if slices.Contains(t.Effect.Labels, label) {
		c.Effect = UnionRow(withoutLabel(t.Effect, label), with)
		changed = true
	}
	if r := ReplaceLabel(t.Type, label, with); r != t.Type {
		c.Type, changed = r, true
	}
	if len(t.Args) > 0 {
		args := slices.Clone(t.Args)
		for i, a := range t.Args {
			if r := ReplaceLabel(a, label, with); r != a {
				args[i], changed = r, true
			}
		}
		c.Args = args
	}
	if len(t.Cases) > 0 {
		cases := slices.Clone(t.Cases)
		for i, k := range t.Cases {
			if r := ReplaceLabel(k.Body, label, with); r != k.Body {
				nk := *k
				nk.Body = r
				cases[i], changed = &nk, true
			}
		}
		c.Cases = cases
	}
	if !changed {
		return t
	}
	return &c
}

// ReplaceLabelInModule applies ReplaceLabel to every declaration's row and
// body.
func ReplaceLabelInModule(md *core.ModuleData, label string, with core.Row) {
	for i := range md.Decls {
		d := &md.Decls[i]
		if slices.Contains(d.Effect.Labels, label) {
			d.Effect = UnionRow(withoutLabel(d.Effect, label), with)
		}
		d.Body = ReplaceLabel(d.Body, label, with)
	}
}

func withoutLabel(r core.Row, label string) core.Row {
	return core.Row{Labels: slices.DeleteFunc(slices.Clone(r.Labels), func(l string) bool { return l == label }), Tail: r.Tail}
}

func respan(d *core.Decl, span ir.Span) {
	d.Span = span
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil {
			return
		}
		t.Span = span
		walk(t.Type)
		for _, a := range t.Args {
			walk(a)
		}
		for _, b := range t.Binds {
			if b != nil {
				b.Span = span
				walk(b.Type)
			}
		}
		for _, c := range t.Cases {
			walk(c.Body)
		}
	}
	for _, p := range d.Params {
		p.Span = span
		walk(p.Type)
	}
	walk(d.Result)
	walk(d.Body)
}
