package verify

import (
	"fmt"
	"strings"

	"hilang/internal/compiler"
	"hilang/internal/syntax"
)

// Metamorphic checks relations between a program's behaviour and that of
// semantics-preserving variants (implementation.md §25.3): every
// optimization level, let-introduction around the entry body, the
// inversion of single-line conditionals (`if c then a else b` becomes
// `if ¬ (c) then b else a`) and the insertion of dead code. Each variant
// is compiled — passing translation validation — and run natively; its
// exit status and stdout must equal the original's.
func Metamorphic(p Program) []Case {
	p = p.Shared()
	base := Case{Name: p.Path, Mode: "metamorphic"}
	want, err := p.Native()
	if err != nil {
		return skipOrFail(base, err)
	}
	f, err := parse(p.Src)
	if err != nil {
		base.Status, base.Detail = "fail", err.Error()
		return []Case{base}
	}
	host, err := HostTriple()
	if err != nil {
		base.Status, base.Detail = "fail", err.Error()
		return []Case{base}
	}
	type variant struct {
		name   string
		src    []byte
		mutate func(*compiler.Options)
	}
	var variants []variant
	for level := range 5 {
		variants = append(variants, variant{name: fmt.Sprintf("opt=%d", level), src: p.Src,
			mutate: func(o *compiler.Options) { o.Opt, o.OptSet = level, true }})
	}
	// Let-introduction wraps a single-line entry body; a multi-line body's
	// layout would need re-indenting.
	if e := entryDecl(f); e != nil && e.Body != nil && !strings.Contains(string(p.Src[e.Body.Span.Lo:e.Body.Span.Hi]), "\n") {
		lo := int(e.Body.Span.Lo)
		variants = append(variants, variant{name: "let-introduction",
			src: apply(p.Src, []edit{{lo, lo, "let hilang_unused = 41 + 1 in "}})})
	}
	if edits := invertConditionals(p.Src, f); len(edits) > 0 {
		variants = append(variants, variant{name: fmt.Sprintf("branch-inversion(%d)", len(edits)), src: apply(p.Src, edits)})
	}
	dead := strings.TrimRight(string(p.Src), "\n") + "\n" + declIndent(p.Src, f) +
		"total fn hilang_dead (x : Int) (y : Int) : Int = if x > y then x - y else 0\n"
	variants = append(variants, variant{name: "dead-code", src: []byte(dead)})

	var out []Case
	for _, v := range variants {
		c := Case{Name: p.Path, Mode: "metamorphic", Target: v.name, Status: "pass"}
		q := p
		q.Src = v.src
		bin, err := q.Build(host, v.mutate)
		if err == nil {
			var got Outcome
			if got, err = Run(host, bin); err == nil && (got.Exit != want.Exit || got.Stdout != want.Stdout) {
				err = fmt.Errorf("%s, original %s", describe(got), describe(want))
			}
		}
		if err != nil {
			c.Status, c.Detail = "fail", err.Error()
		}
		out = append(out, c)
	}
	return out
}

// invertConditionals rewrites every outermost single-line conditional.
func invertConditionals(src []byte, f *syntax.File) []edit {
	var edits []edit
	text := func(e *syntax.Expr) string { return string(src[e.Span.Lo:e.Span.Hi]) }
	var walk func(e *syntax.Expr)
	walk = func(e *syntax.Expr) {
		if e == nil {
			return
		}
		if e.Kind == syntax.ExprIf && e.Value != nil && e.Then != nil && e.Else != nil &&
			!strings.Contains(text(e), "\n") && e.Value.Span.Hi > e.Value.Span.Lo {
			edits = append(edits, edit{int(e.Span.Lo), int(e.Span.Hi),
				fmt.Sprintf("(if ¬ (%s) then (%s) else (%s))", text(e.Value), text(e.Else), text(e.Then))})
			return
		}
		for _, c := range []*syntax.Expr{e.Fn, e.Value, e.Body, e.Then, e.Else, e.Scrut} {
			walk(c)
		}
		for _, a := range e.Args {
			walk(a)
		}
		for _, mc := range e.Cases {
			walk(mc.Body)
		}
	}
	for i := range f.Decls {
		walk(f.Decls[i].Body)
	}
	return edits
}
