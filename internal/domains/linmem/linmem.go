// Package linmem implements footprint-grade (§13.2) over the module's
// CORE. The other deterministic-reclamation passes of §13.2 are the CORE
// mid-end's (linear-drop-insert is lifetime-place, fp2-inplace is
// inplace-update) and the backend's (region-reset-place is the regions
// stage); internal/passes/registry.go maps them.
package linmem

import (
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
	v      *domains.View
	memo   map[string]bound
	stack  map[string]bool
	hit    map[string]bool  // functions on the stack a recursive call reached
	boxed  map[string]int64 // constructor → arena bytes of one value
	linear map[string]bool  // linear parameters of the function being graded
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
		if args, ok := attr(d, "footprint"); ok {
			if len(args) != 1 {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[footprint(n)] takes one byte count", d.Name)
			}
			n, err := strconv.ParseInt(args[0], 10, 64)
			if err != nil || n < 0 {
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

func attr(d *core.Decl, name string) ([]string, bool) {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return domains.AttributeArgs(a), true
		}
	}
	return nil, false
}

func fieldCount(t *core.Term) int {
	n := 0
	for t != nil && t.Kind == core.KPi && len(t.Binds) > 0 && len(t.Args) > 0 {
		if t.Binds[0].Mult != ir.Erased {
			n++
		}
		t = t.Args[0]
	}
	return n
}

// TermBytes bounds the arena bytes evaluating t allocates, as Grades
// bounds a function body; why explains an unbounded result.
func TermBytes(v *domains.View, t *core.Term) (bytes int64, why string, err error) {
	g, err := newGrader(v)
	if err != nil {
		return 0, "", err
	}
	g.linear = map[string]bool{}
	b := g.term(t)
	return b.bytes, b.why, nil
}

// newGrader prepares a grader: the arena bytes of one value of each
// boxed constructor.
func newGrader(v *domains.View) (*grader, error) {
	g := &grader{v: v, memo: map[string]bound{}, stack: map[string]bool{}, hit: map[string]bool{}, boxed: map[string]int64{}}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "data" || len(d.Ctors) == 0 {
			continue
		}
		hint, err := core.ReprOf(d)
		if err != nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: %v", d.Name, err)
		}
		nullary := true
		arity := map[string]int{}
		for _, c := range d.Ctors {
			arity[c.Name] = fieldCount(c.Type)
			nullary = nullary && arity[c.Name] == 0
		}
		for _, c := range d.Ctors {
			n := int64(arity[c.Name])
			switch {
			case hint != nil, nullary, len(d.Ctors) == 1 && n == 1:
				n = 0
			case len(d.Ctors) > 1:
				n++
			}
			g.boxed[c.Name] = n * word
		}
	}
	return g, nil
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
	outer := g.linear
	g.linear = map[string]bool{}
	for _, p := range d.Params {
		if p != nil && p.Mult == ir.Linear {
			g.linear[p.Name] = true
		}
	}
	g.stack[name] = true
	b := g.term(d.Body)
	delete(g.stack, name)
	g.linear = outer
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

// noAlloc are the builtins that never allocate.
var noAlloc = []string{"array_len", "array_get", core.ArrayGetUnchecked, core.ArrayGetLast, core.ArrayGetLastUnchecked,
	core.ArraySetInPlace, core.ArraySetInPlaceUnchecked, "matrix_rows", "matrix_cols", "matrix_get",
	"string_len", "string_byte", "string_eq", "print_int", "print_string", "file_open", "file_close",
	"atomic_get", "atomic_set", "atomic_add", "atomic_cas", "join", "channel_peer",
	"float_of_int", "int_of_float", "float_sqrt", "float_bits", "float_from_bits",
	"popcount", "clz", "ctz", "mulhi", "umulhi",
	// The prefetch hint and the generation check allocate nothing;
	// numa_bind releases its scratch word at once.
	"array_prefetch", "generation_check", "numa_bind"}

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
			name := t.Binds[0].Name
			prev, had := g.linear[name]
			isFresh := false
			if head, _ := rewrite.Head(t.Args[0]); head == "array_new" {
				isFresh = true
			}
			if t.Binds[0].Mult == ir.Linear || isFresh {
				g.linear[name] = true
			} else {
				delete(g.linear, name)
			}
			body := g.term(t.Args[1])
			if had {
				g.linear[name] = prev
			} else {
				delete(g.linear, name)
			}
			return add(rhs, body)
		}
	case core.KIf:
		if len(t.Args) == 3 {
			return add(g.term(t.Args[0]), maxb(g.term(t.Args[1]), g.term(t.Args[2])))
		}
	case core.KMatch:
		arms := bound{}
		for _, c := range t.Cases {
			if c != nil {
				arms = maxb(arms, g.term(c.Body))
			}
		}
		b := arms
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
		if d := g.v.Decl("Io"); d != nil && d.Kind == "effect" && !slices.Contains(d.Attributes, "native") {
			userIo = true
		}
		if userIo || !nonAllocatingOps[t.Name] {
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
	b := bound{}
	for _, a := range t.Args {
		b = add(b, g.term(a))
	}
	for _, c := range t.Cases {
		if c != nil {
			b = add(b, g.term(c.Body))
		}
	}
	return b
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
		// A linear array is updated in place (inplace-update); a shared
		// one may be copied.
		if len(args) > 0 && args[0].Kind == core.KVar && g.linear[args[0].Name] {
			return bound{}
		}
		return unbounded("array_set may copy an array of unknown length", at.Span)
	case slices.Contains(noAlloc, head):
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

// nonAllocatingOps are the operations of std::io's default handler that
// write through the static output buffer without allocating.
var nonAllocatingOps = map[string]bool{"Io.write": true, "Io.writeInt": true, "Io.poll": true}
