// Package rewrite is the CORE rewriting the domain transforms share: a
// copy-on-write map over terms, applied to every declaration body of a
// module, and the term builders a rewrite needs. The input module is
// never changed (a domains.View shares it).
package rewrite

import (
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// Func rewrites one term. It returns the replacement and true, or false to
// leave the term and rewrite inside it.
type Func func(t *core.Term) (*core.Term, bool)

// Term rewrites t top-down with f: a replaced term is not visited again.
// Unchanged subtrees are shared with the input.
func Term(t *core.Term, f Func) *core.Term {
	if t == nil {
		return nil
	}
	if r, ok := f(t); ok {
		return r
	}
	var out *core.Term
	clone := func() {
		if out == nil {
			c := *t
			c.Args = slices.Clone(t.Args)
			c.Cases = slices.Clone(t.Cases)
			out = &c
		}
	}
	for i, a := range t.Args {
		if n := Term(a, f); n != a {
			clone()
			out.Args[i] = n
		}
	}
	for i, c := range t.Cases {
		if c == nil {
			continue
		}
		if n := Term(c.Body, f); n != c.Body {
			clone()
			nc := *c
			nc.Body = n
			out.Cases[i] = &nc
		}
	}
	if out == nil {
		return t
	}
	return out
}

// Module rewrites every declaration body of md with the function mk
// returns for it (nil skips the declaration) and returns the new module
// with the number of declarations changed. md is not modified.
func Module(md *core.ModuleData, mk func(d *core.Decl) Func) (core.ModuleData, int) {
	out := *md
	changed := 0
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Body == nil {
			continue
		}
		f := mk(d)
		if f == nil {
			continue
		}
		body := Term(d.Body, f)
		if body == d.Body {
			continue
		}
		if changed == 0 {
			out.Decls = slices.Clone(md.Decls)
		}
		changed++
		out.Decls[i].Body = body
	}
	return out, changed
}

// Walk visits every term of t top-down; visit returns false to skip a
// term's children.
func Walk(t *core.Term, visit func(*core.Term) bool) {
	if t == nil || !visit(t) {
		return
	}
	for _, a := range t.Args {
		Walk(a, visit)
	}
	for _, c := range t.Cases {
		if c != nil {
			Walk(c.Body, visit)
		}
	}
}

// Con is the type constructor name applied to args.
func Con(name string, args ...*core.Term) *core.Term {
	return &core.Term{Kind: core.KCon, Name: name, Args: args, Type: &core.Term{Kind: core.KType}}
}

// Int is the Int literal n with the given span.
func Int(n int64, span ir.Span) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(n, 10), Value: uint64(n), Type: Con("Int"), Span: span}
}

// Nat is the Nat literal n.
func Nat(n int64, span ir.Span) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "nat", Text: strconv.FormatInt(n, 10), Value: uint64(n), Type: Con("Nat"), Span: span}
}

// Bool is the Bool literal b.
func Bool(b bool, span ir.Span) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "bool", Text: strconv.FormatBool(b), Type: Con("Bool"), Span: span}
}

// Var is a reference to name of type ty.
func Var(name string, ty *core.Term, span ir.Span) *core.Term {
	return &core.Term{Kind: core.KVar, Name: name, Type: ty, Span: span}
}

// App applies head to args; ty is the application's type.
func App(head *core.Term, ty *core.Term, span ir.Span, args ...*core.Term) *core.Term {
	return &core.Term{Kind: core.KApp, Args: append([]*core.Term{head}, args...), Type: ty, Span: span}
}

// Head returns the global a term applies and its arguments (a bare
// reference has none), or "" when the head is not a variable.
func Head(t *core.Term) (string, []*core.Term) {
	switch {
	case t == nil:
		return "", nil
	case t.Kind == core.KVar:
		return t.Name, nil
	case t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar:
		return t.Args[0].Name, t.Args[1:]
	}
	return "", nil
}

// Deep rewrites every node of t bottom-up, types included: the children,
// case bodies, binder types and the node's own type are rewritten before
// f sees a copy of the node. f returns the node to use (the copy itself
// to keep it). Patterns are copied by patterns, when it is not nil.
func Deep(t *core.Term, f func(*core.Term) *core.Term, patterns func(*core.Pattern) *core.Pattern) *core.Term {
	if t == nil {
		return nil
	}
	c := *t
	if len(t.Args) > 0 {
		c.Args = make([]*core.Term, len(t.Args))
		for i, a := range t.Args {
			c.Args[i] = Deep(a, f, patterns)
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = make([]*core.Case, len(t.Cases))
		for i, k := range t.Cases {
			if k == nil {
				continue
			}
			nk := *k
			nk.Body = Deep(k.Body, f, patterns)
			if patterns != nil {
				nk.Pattern = patterns(k.Pattern)
			}
			c.Cases[i] = &nk
		}
	}
	c.Binds = DeepBinds(t.Binds, f, patterns)
	c.Type = Deep(t.Type, f, patterns)
	return f(&c)
}

// DeepBinds rewrites the types of binders with Deep.
func DeepBinds(bs []*core.Binding, f func(*core.Term) *core.Term, patterns func(*core.Pattern) *core.Pattern) []*core.Binding {
	if len(bs) == 0 {
		return bs
	}
	out := make([]*core.Binding, len(bs))
	for i, b := range bs {
		if b == nil {
			continue
		}
		nb := *b
		nb.Type = Deep(b.Type, f, patterns)
		out[i] = &nb
	}
	return out
}

// Let is `let name = value in body` (name unrestricted).
func Let(name string, value, body *core.Term) *core.Term {
	return &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: name, Mult: ir.Unrestricted, Type: value.Type, Span: value.Span}},
		Args: []*core.Term{value, body}, Type: body.Type, Effect: value.Effect, Span: value.Span}
}
