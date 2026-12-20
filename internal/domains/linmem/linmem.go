// Package linmem implements footprint-grade (§13.2) over the module's
// CORE. The other deterministic-reclamation passes of §13.2 are the CORE
// mid-end's (linear-drop-insert is lifetime-place, fp2-inplace is
// inplace-update) and the backend's (region-reset-place is the regions
// stage); internal/passes/registry.go maps them.
package linmem

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of footprint-grade.
const DiagCode = "domain-linmem"

// Unbounded marks a footprint no static bound covers.
const Unbounded = int64(-1)

// word is the size of an arena word.
const word = 8

// Footprint is the arena footprint bound of one function.
type Footprint struct {
	Decl   string
	Bytes  int64 // Unbounded when no bound is known
	Budget int64 // the declared @[footprint(n)], or 0
	Why    string
	Span   ir.Span
}

// grader computes footprint bounds with memoization over the call graph.
type grader struct {
	v     *domains.View
	memo  map[string]bound
	stack map[string]bool
	hit   map[string]bool  // functions on the stack a recursive call reached
	boxed map[string]int64 // constructor → arena bytes of one value
	uniq  *core.Uniqueness // which updates the mid-end makes in place
	// The locals in scope of the function being graded: how many
	// bindings of each name, and the unique bindings among them.
	locals map[string]int
	unique map[string]bool
}

type bound struct {
	bytes int64
	why   string
	span  ir.Span
}

var unbounded = func(why string, span ir.Span) bound { return bound{Unbounded, why, span} }

func add(a, b bound) bound {
	switch {
	case a.bytes == Unbounded:
		return a
	case b.bytes == Unbounded:
		return b
	case a.bytes > math.MaxInt64-b.bytes:
		return unbounded("the bound overflows", b.span)
	}
	return bound{a.bytes + b.bytes, "", ir.Span{}}
}

func maxb(a, b bound) bound {
	if a.bytes == Unbounded || b.bytes == Unbounded {
		return add(a, b)
	}
	return bound{max(a.bytes, b.bytes), "", ir.Span{}}
}

// Grades computes, for every function with a body, an upper bound on the
// bytes of arena memory one call allocates ("footprint-grade"): arrays of
// constant length (a length word and the elements), boxed constructor
// values (a word per field, plus a tag word when the type has several
// constructors; enums, single-field, sentinel and packed types are
// unboxed), and the bounds of the functions it calls; a conditional or
// match costs its dearest arm. The bound covers the peak: memory is only
// ever released, never collected. Recursion that allocates on each call,
// a length not known at compile time, closures, updates that may copy a
// shared array and the string and matrix builtins make the bound
// unknown. A function declaring `@[footprint(n)]` is rejected at
// its declaration unless its bound is known and at most n bytes.
func Grades(v *domains.View) ([]Footprint, error) {
	g, err := newGrader(v)
	if err != nil {
		return nil, err
	}
	var out []Footprint
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || d.Body == nil {
			continue
		}
		b := g.fn(d.Name)
		f := Footprint{Decl: d.Name, Bytes: b.bytes, Why: b.why, Span: d.Span}
		if args, ok := d.Attr("footprint"); ok {
			n, err := strconv.ParseInt(args[0], 10, 64)
			if err != nil {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: footprint budget %q is not a byte count", d.Name, args[0])
			}
			f.Budget = n
			switch {
			case b.bytes == Unbounded:
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: footprint has no static bound (%s), budget %d bytes", d.Name, b.why, n)
			case b.bytes > n:
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: footprint is up to %d bytes, over its budget of %d", d.Name, b.bytes, n)
			}
		}
		out = append(out, f)
	}
	return out, nil
}

// TermBytes bounds the arena bytes evaluating t allocates, as Grades
// bounds a function body; why explains an unbounded result.
func TermBytes(v *domains.View, t *core.Term) (bytes int64, why string, err error) {
	g, err := newGrader(v)
	if err != nil {
		return 0, "", err
	}
	g.locals, g.unique = map[string]int{}, map[string]bool{}
	b := g.term(t)
	return b.bytes, b.why, nil
}

// newGrader prepares a grader: the arena bytes of one value of each
// boxed constructor.
func newGrader(v *domains.View) (*grader, error) {
	boxed, err := core.ConstructorBytes(v.Data.Decls)
	if err != nil {
		var d core.Diagnostic
		errors.As(err, &d)
		return nil, domains.Diagnostic(DiagCode, d.Span, "%v", err)
	}
	return &grader{v: v, memo: map[string]bound{}, stack: map[string]bool{}, hit: map[string]bool{}, boxed: boxed,
		uniq: core.ModuleUniqueness(*v.Data)}, nil
}

// fn grades a function. A recursive call counts nothing while its
// function is graded: if no activation on the cycle allocates, the
// recursion allocates nothing at any depth; otherwise the depth is not
// known and neither is the bound. A result that assumed a function still
// on the stack is not memoized.
func (g *grader) fn(name string) bound {
	if b, ok := g.memo[name]; ok {
		return b
	}
	d := g.v.Decl(name)
	if g.stack[name] {
		g.hit[name] = true
		return bound{}
	}
	outerLocals, outerUnique := g.locals, g.unique
	g.locals, g.unique = map[string]int{}, map[string]bool{}
	for i, p := range d.Params {
		if p != nil {
			g.locals[p.Name]++
			g.unique[p.Name] = p.Mult == ir.Linear && g.uniq.Param(name, i)
		}
	}
	g.stack[name] = true
	b := g.term(d.Body)
	delete(g.stack, name)
	g.locals, g.unique = outerLocals, outerUnique
	recursive := g.hit[name]
	delete(g.hit, name)
	if recursive && b.bytes != 0 && b.bytes != Unbounded {
		b = unbounded(name+" is recursive and allocates on each call", d.Span)
	}
	if len(g.hit) == 0 {
		g.memo[name] = b
	}
	return b
}

func (g *grader) term(t *core.Term) bound {
	if t == nil {
		return bound{}
	}
	switch t.Kind {
	case core.KLam:
		return unbounded("a closure is allocated", t.Span)
	case core.KLet:
		if len(t.Args) == 2 && len(t.Binds) == 1 {
			rhs := g.term(t.Args[0])
			b := t.Binds[0]
			unique := b.Mult == ir.Linear && g.uniq.Value(t.Args[0], g.local)
			body := g.bound(t.Args[1], []string{b.Name}, []bool{unique})
			return add(rhs, body)
		}
	case core.KIf:
		if len(t.Args) == 3 {
			return add(g.term(t.Args[0]), maxb(g.term(t.Args[1]), g.term(t.Args[2])))
		}
	case core.KMatch:
		// A pattern variable is not a unique binding here: an update of
		// one counts as a copy.
		arms := bound{}
		for _, c := range t.Cases {
			if c != nil {
				names := patternVars(c.Pattern, nil)
				arms = maxb(arms, g.bound(c.Body, names, make([]bool, len(names))))
			}
		}
		b := arms
		for _, a := range t.Args {
			b = add(b, g.term(a))
		}
		return b
	case core.KProd, core.KInl, core.KInr:
		// Boxed blocks, as the allocation bound counts them.
		n, _ := core.BuiltBytes(t)
		b := bound{bytes: n}
		for _, a := range t.Args {
			b = add(b, g.term(a))
		}
		return b
	case core.KPerform:
		b := bound{}
		for _, a := range t.Args {
			b = add(b, g.term(a))
		}
		// Only std::io's native Io operations are non-allocating; a user
		// effect shadowing Io runs an unknown handler.
		userIo := false
		if d := g.v.Decl("Io"); d != nil && d.Kind == "effect" && !d.HasAttr("native") {
			userIo = true
		}
		if userIo || core.OperationAllocates(t.Name) {
			return unbounded("operation "+t.Name+" runs a handler not known here", t.Span)
		}
		return b
	case core.KApp, core.KVar:
		head, args := rewrite.Head(t)
		if head == "" {
			break
		}
		b := bound{}
		var values []*core.Term
		for _, a := range args {
			if !a.IsType() {
				values = append(values, a)
				b = add(b, g.term(a))
			}
		}
		return add(b, g.call(head, values, t))
	}
	names := make([]string, 0, len(t.Binds))
	for _, b := range t.Binds {
		if b != nil {
			names = append(names, b.Name)
		}
	}
	shadow := make([]bool, len(names))
	b := bound{}
	for _, a := range t.Args {
		b = add(b, g.bound(a, names, shadow))
	}
	for _, c := range t.Cases {
		if c != nil {
			vars := patternVars(c.Pattern, slices.Clone(names))
			b = add(b, g.bound(c.Body, vars, make([]bool, len(vars))))
		}
	}
	return b
}

// bound grades t with names bound, each unique as given.
func (g *grader) bound(t *core.Term, names []string, unique []bool) bound {
	type saved struct{ unique, had bool }
	prev := make([]saved, len(names))
	for i, n := range names {
		u, had := g.unique[n]
		prev[i] = saved{u, had}
		g.locals[n]++
		g.unique[n] = unique[i]
	}
	b := g.term(t)
	for i := len(names) - 1; i >= 0; i-- {
		n := names[i]
		if g.locals[n]--; g.locals[n] == 0 {
			delete(g.locals, n)
		}
		if prev[i].had {
			g.unique[n] = prev[i].unique
		} else {
			delete(g.unique, n)
		}
	}
	return b
}

// local is the uniqueness judgment's view of the locals in scope.
func (g *grader) local(name string) (unique, ok bool) {
	if g.locals[name] == 0 {
		return false, false
	}
	return g.unique[name], true
}

// patternVars appends the variables p binds to out.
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

func (g *grader) call(head string, args []*core.Term, at *core.Term) bound {
	if n, ok := g.boxed[head]; ok {
		return bound{bytes: n}
	}
	switch {
	case head == "array_new":
		if len(args) == 0 {
			break
		}
		n, ok := g.v.Eval(args[0])
		if !ok || (n.Kind != domains.VInt && n.Kind != domains.VNat) || n.Int < 0 || n.Int > (math.MaxInt64/word)-1 {
			return unbounded(fmt.Sprintf("array length %s is not a compile-time constant", args[0]), at.Span)
		}
		return bound{bytes: (n.Int + 1) * word}
	case head == "array_set" || head == core.ArraySetUnchecked:
		// A unique array is updated in place (inplace-update); a shared
		// one is copied.
		if len(args) > 0 && g.uniq.Value(args[0], g.local) {
			return bound{}
		}
		return unbounded("array_set may copy an array of unknown length", at.Span)
	case !core.BuiltinAllocates(head):
		return bound{}
	}
	if d := g.v.Decl(head); d != nil && d.Kind == "fn" {
		if d.Body == nil {
			return unbounded(head+" has no body", at.Span)
		}
		return g.fn(head)
	}
	if g.v.Decl(head) != nil {
		return bound{}
	}
	if _, local := g.v.Ctor(head); local {
		return bound{}
	}
	if core.IsBuiltin(head) {
		return unbounded("builtin "+head+" allocates an amount not known at compile time", at.Span)
	}
	if len(args) > 0 {
		return unbounded("a call of the function value "+head, at.Span)
	}
	return bound{} // a local variable
}
