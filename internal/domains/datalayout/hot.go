package datalayout

import (
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// Hot is the field order field-hotness chose for one structure.
type Hot struct {
	Structure string
	Order     []string // fields in their new order
	HotLines  int      // cache lines the hot fields occupy
	Lines     int      // cache lines of the whole record
}

const lineWords = 8 // 64-byte lines of 8-byte words

// HotFields moves the fields a structure declares hot with
// `@[hot_fields(f, …)]` to the front of its record ("field-hotness",
// Chilimbi, Davidson & Larus, PLDI 1999): the record's words follow the
// constructor's field order (backend/data.go), so a loop reading only the
// hot fields touches the first ⌈hot/8⌉ cache lines of each record and the
// cold fields leave those lines. The constructor's type, every
// application of it and every pattern on it are permuted; arguments that
// are not variables or literals are let-bound first, so they are still
// evaluated in source order. A dependent field (one whose type mentions
// another) keeps the order and is an error.
func HotFields(v *domains.View) (*core.ModuleData, []Hot, error) {
	type plan struct {
		ctor string
		perm []int // new position i holds old field perm[i]
	}
	plans := map[string]plan{}
	var report []Hot
	var out *core.ModuleData
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		hot, ok := attr(d, "hot_fields")
		if !ok {
			continue
		}
		if d.Kind != "data" || !slices.Contains(d.Modifiers, "structure") || len(d.Ctors) != 1 {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[hot_fields] applies to structures", d.Name)
		}
		var names []string
		var types []*core.Term
		erased := 0
		for t := d.Ctors[0].Type; t != nil && t.Kind == core.KPi && len(t.Binds) > 0 && len(t.Args) > 0; t = t.Args[0] {
			b := t.Binds[0]
			if b.Mult == ir.Erased {
				erased++
				continue
			}
			names = append(names, b.Name)
			types = append(types, b.Type)
		}
		for j, ty := range types {
			for _, n := range names {
				if n != names[j] && mentionsVar(ty, n) {
					return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: field %s depends on field %s, so the fields keep their order", d.Name, names[j], n)
				}
			}
		}
		var perm []int
		for _, h := range hot {
			j := slices.Index(names, h)
			if j < 0 {
				return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s has no field %s", d.Name, h)
			}
			if slices.Contains(perm, j) {
				return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: hot field %s is listed twice", d.Name, h)
			}
			perm = append(perm, j)
		}
		for j := range names {
			if !slices.Contains(perm, j) {
				perm = append(perm, j)
			}
		}
		order := make([]string, len(perm))
		for k, j := range perm {
			order[k] = names[j]
		}
		lines := func(n int) int { return (n + lineWords - 1) / lineWords }
		report = append(report, Hot{Structure: d.Name, Order: order, HotLines: lines(len(hot)), Lines: lines(len(names))})
		if slices.IsSorted(perm) {
			continue
		}
		if out == nil {
			md := *v.Data
			md.Decls = slices.Clone(v.Data.Decls)
			out = &md
		}
		// The constructor type: the erased prefix, then the permuted fields.
		var binds []*core.Binding
		var result *core.Term
		t := d.Ctors[0].Type
		for t != nil && t.Kind == core.KPi && len(t.Binds) > 0 && len(t.Args) > 0 {
			binds = append(binds, t.Binds[0])
			t = t.Args[0]
		}
		result = t
		fields := binds[erased:]
		newBinds := append(slices.Clone(binds[:erased]), make([]*core.Binding, len(fields))...)
		for k, j := range perm {
			newBinds[erased+k] = fields[j]
		}
		ty := result
		for k := len(newBinds) - 1; k >= 0; k-- {
			ty = &core.Term{Kind: core.KPi, Binds: []*core.Binding{newBinds[k]}, Args: []*core.Term{ty}, Type: &core.Term{Kind: core.KType}, Span: d.Ctors[0].Span}
		}
		nc := *d.Ctors[0]
		nc.Type = ty
		out.Decls[i].Ctors = []*core.Ctor{&nc}
		plans[nc.Name] = plan{ctor: nc.Name, perm: perm}
	}
	if out == nil {
		if len(report) == 0 {
			return nil, nil, nil
		}
		return v.Data, report, nil
	}
	fresh := 0
	permutePat := func(p *core.Pattern) *core.Pattern {
		var walk func(p *core.Pattern) *core.Pattern
		walk = func(p *core.Pattern) *core.Pattern {
			if p == nil {
				return nil
			}
			np := *p
			np.Args = make([]*core.Pattern, len(p.Args))
			for i, a := range p.Args {
				np.Args[i] = walk(a)
			}
			if pl, ok := plans[p.Name]; ok && p.Kind == core.PatCtor && len(np.Args)-p.Implicit == len(pl.perm) {
				rest := np.Args[p.Implicit:]
				permuted := make([]*core.Pattern, len(rest))
				for k, j := range pl.perm {
					permuted[k] = rest[j]
				}
				np.Args = append(np.Args[:p.Implicit:p.Implicit], permuted...)
			}
			return &np
		}
		return walk(p)
	}
	var err error
	rewriteTerm := func(t *core.Term) *core.Term {
		head, args := rewrite.Head(t)
		pl, ok := plans[head]
		if !ok || t.Kind != core.KApp {
			if ok && t.Kind == core.KVar && err == nil {
				// A bare reference is a partial application: permuting its
				// arguments is not possible here.
				return t
			}
			return t
		}
		k := len(pl.perm)
		if len(args) < k {
			err = domains.Diagnostic(DiagCode, t.Span, "%s is applied partially; its fields cannot be reordered", head)
			return t
		}
		pre, vals := args[:len(args)-k], args[len(args)-k:]
		bound := make([]*core.Term, k)
		var lets []*core.Term // values to bind, in source order
		var names []string
		for j, a := range vals {
			if a.Kind == core.KVar || a.Kind == core.KLit || a.IsType() {
				bound[j] = a
				continue
			}
			fresh++
			n := "hot·" + strconv.Itoa(fresh)
			lets = append(lets, a)
			names = append(names, n)
			bound[j] = rewrite.Var(n, a.Type, a.Span)
		}
		permuted := make([]*core.Term, k)
		for i, j := range pl.perm {
			permuted[i] = bound[j]
		}
		app := *t
		app.Args = append(append([]*core.Term{t.Args[0]}, pre...), permuted...)
		var body *core.Term = &app
		for i := len(lets) - 1; i >= 0; i-- {
			body = rewrite.Let(names[i], lets[i], body)
		}
		return body
	}
	for i := range out.Decls {
		if out.Decls[i].Body != nil {
			out.Decls[i].Body = rewrite.Deep(out.Decls[i].Body, rewriteTerm, permutePat)
		}
	}
	if err != nil {
		return nil, nil, err
	}
	return out, report, nil
}
