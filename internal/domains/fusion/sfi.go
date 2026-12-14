package fusion

import (
	"fmt"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Software fault isolation (sfi-lower, §15.6): a `@[sfi]` function is
// untrusted code compiled into a sandbox. Every array and matrix access
// it makes goes through a generated guard that masks the index into the
// accessed object (Wahbe et al., SOSP 1993; LFI, ASPLOS 2024): an index
// out of bounds is reduced modulo the length instead of ending the whole
// program with a trap, so the untrusted code can neither read outside its
// own objects nor crash its host; only an access to an object with no
// element still traps. Its closure calls dispatch over the target set the
// defunctionalization derives, so it makes no unchecked jump. A sandboxed
// function may call another function only when that one is sandboxed
// too or makes no access, so every access the untrusted code reaches is
// guarded.

// sfiAccess are the guarded builtins with the positions of their index
// arguments and the length each is bounded by.
var sfiAccess = map[string][][2]string{
	"array_get":  {{"1", "array_len"}},
	"array_set":  {{"1", "array_len"}},
	"matrix_get": {{"1", "matrix_rows"}, {"2", "matrix_cols"}},
	"matrix_set": {{"1", "matrix_rows"}, {"2", "matrix_cols"}},
}

// Sandboxed is one guarded function.
type Sandboxed struct {
	Decl    string
	Guarded int // accesses guarded
	Span    ir.Span
}

// accesses reports whether t makes an array or matrix access.
func accesses(t *core.Term) bool {
	found := false
	walkTerm(t, func(x *core.Term) {
		if _, ok := sfiAccess[calleeName(x)]; ok {
			found = true
		}
	})
	return found
}

func walkTerm(t *core.Term, f func(*core.Term)) {
	if t == nil || t.IsType() {
		return
	}
	f(t)
	for _, a := range t.Args {
		walkTerm(a, f)
	}
	for _, c := range t.Cases {
		walkTerm(c.Body, f)
	}
}

// Sandbox guards every access of the module's `@[sfi]` functions.
func Sandbox(v *domains.View) (*core.ModuleData, []Sandboxed, error) {
	decls := v.Attributed("sfi")
	if len(decls) == 0 {
		return nil, nil, nil
	}
	sandboxed := map[string]bool{}
	for _, d := range decls {
		if d.Kind != "fn" || d.Body == nil {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "@[sfi] %s is not a function", d.Name)
		}
		sandboxed[d.Name] = true
	}
	// reach memoizes whether a function makes an access, itself or through
	// the functions it calls.
	reach := map[string]bool{}
	var reaches func(name string) bool
	reaches = func(name string) bool {
		if r, ok := reach[name]; ok {
			return r
		}
		reach[name] = false
		d := v.Decl(name)
		if d == nil || d.Body == nil {
			return false
		}
		r := accesses(d.Body)
		walkTerm(d.Body, func(x *core.Term) {
			if x.Kind == core.KVar && x.Name != name && v.Decl(x.Name) != nil && v.Decl(x.Name).Kind == "fn" && reaches(x.Name) {
				r = true
			}
		})
		reach[name] = r
		return r
	}
	for _, d := range decls {
		var err error
		walkTerm(d.Body, func(x *core.Term) {
			if err != nil || x.Kind != core.KVar || sandboxed[x.Name] {
				return
			}
			if c := v.Decl(x.Name); c != nil && c.Kind == "fn" && reaches(x.Name) {
				err = domains.Diagnostic(DiagCode, x.Span, "@[sfi] %s calls %s, which accesses memory outside the sandbox: mark it @[sfi]", d.Name, x.Name)
			}
		})
		if err != nil {
			return nil, nil, err
		}
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	mask := domains.FreshName(&out, "sfiMask")
	// i itself when in bounds or when the object has no element (the
	// access then traps: there is nothing to reach); else i modulo n.
	// The probe gives the typed references of the length builtins.
	src := fmt.Sprintf(`module sfi::generated where
  total fn %s (i : Int) (n : Int) : Int
    = if 0 ≤ i ∧ i < n then i else if n ≤ 0 then i else (let r = i %% n in if r < 0 then r + n else r)

  total fn probe (a : Array Int) (m : Matrix) : Int = array_len a + matrix_rows m + matrix_cols m
`, mask)
	gen, err := domains.Generate(src, decls[0].Span, mask, "probe")
	if err != nil {
		return nil, nil, fmt.Errorf("fusion: the sandbox guard: %w", err)
	}
	g := &guarder{mask: &gen[0], lengths: map[string]*core.Term{}}
	walkTerm(gen[1].Body, func(x *core.Term) {
		if n := calleeName(x); n == "array_len" || n == "matrix_rows" || n == "matrix_cols" {
			g.lengths[n] = x.Args[0]
		}
	})
	out.Decls = append(out.Decls, gen[0])
	var record []Sandboxed
	for i := range out.Decls[:len(v.Data.Decls)] {
		d := &out.Decls[i]
		if !sandboxed[d.Name] {
			continue
		}
		g.n = 0
		d.Body = g.guard(d.Body)
		record = append(record, Sandboxed{Decl: d.Name, Guarded: g.n, Span: d.Span})
	}
	return &out, record, nil
}

// guarder rewrites accesses to index through the mask.
type guarder struct {
	mask    *core.Decl
	lengths map[string]*core.Term // typed references of the length builtins
	n       int                   // accesses guarded
}

// guard rewrites every access in t.
func (g *guarder) guard(t *core.Term) *core.Term {
	if t == nil || t.IsType() {
		return t
	}
	c := *t
	changed := false
	if len(t.Args) > 0 {
		c.Args = slices.Clone(t.Args)
		for i, a := range t.Args {
			if r := g.guard(a); r != a {
				c.Args[i], changed = r, true
			}
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = slices.Clone(t.Cases)
		for i, k := range t.Cases {
			if r := g.guard(k.Body); r != k.Body {
				nk := *k
				nk.Body = r
				c.Cases[i], changed = &nk, true
			}
		}
	}
	spec, ok := sfiAccess[calleeName(t)]
	if !ok {
		if !changed {
			return t
		}
		return &c
	}
	// The erased type arguments come first, then the object and its
	// indices.
	erased := core.BuiltinTypeArgs(calleeName(t))
	obj := c.Args[1+erased]
	for _, s := range spec {
		pos := 1 + erased + int(s[0][0]-'0')
		length := &core.Term{Kind: core.KApp, Args: append(append([]*core.Term{g.lengths[s[1]]}, c.Args[1:1+erased]...), obj),
			Type: &core.Term{Kind: core.KCon, Name: "Int", Span: t.Span}, Span: t.Span}
		c.Args[pos] = domains.Call(g.mask, t.Span, c.Args[pos], length)
	}
	g.n++
	return &c
}
