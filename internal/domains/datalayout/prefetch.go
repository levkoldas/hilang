package datalayout

import (
	"fmt"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// Prefetch is one array read of a loop prefetch-place considered: the
// loop, the array, the access shape, and either the distance of the
// prefetch it placed or why the cost model kept none.
type Prefetch struct {
	Decl  string
	Array string
	// Kind is "indirect" (the index is read from another array) or
	// "strided" (the index is affine in an induction variable).
	Kind string
	// Stride is the induction variable's step per iteration.
	Stride int64
	// Distance is how many iterations ahead the prefetch reads; 0 when
	// none was placed.
	Distance int64
	// IterationCost is the estimated cycles of one iteration.
	IterationCost int
	// Declined says why the cost model placed no prefetch.
	Declined string
}

// The cost model, fitted to measurements on x86-64 (Raptor Lake, one
// core, arrays of 128–256 MiB, a scan of 128M elements): a software
// prefetch costs an issue slot and an address computation on every
// iteration, and pays only for a line the hardware prefetchers would not
// have fetched in time.
//
//   - A gather through an index array misses on every element and the
//     hardware cannot predict it: prefetching 16–64 iterations ahead
//     saved 17–19% (8 ahead: 3%).
//   - A constant stride of less than a cache line is streamed by the
//     hardware already: a prefetch per element lost 55% at stride 1 and
//     2–11% at stride 4 (half a line).
//   - A stride of a line or more gained 7–9% (one line) and 3–4%
//     (512 bytes); at a page per element (4 KiB) it gained 3% with the
//     prefetch 32 KiB ahead and lost 3.5% at 128 KiB ahead, where the
//     TLB misses the prefetches add outweigh the lines they bring.
//
// So a strided read is prefetched only when each iteration reaches a new
// line, never more than maxAheadBytes ahead, and the distance is the miss
// latency over the cost of one iteration, so the line arrives when the
// read reaches it.
const (
	missLatency    = 300 // cycles of a DRAM access
	maxAheadBytes  = 32 << 10
	minDistance    = 4
	maxDistance    = 64
	issueCycles    = 1 // estimated cycles per CORE operation of a loop body
	loopOverheadOp = 3 // compare, branch and induction update
)

// PlacePrefetch is prefetch-place (IMPLEMENTATION.md §13.3) for the loops
// of functions marked @[prefetch] or @[prefetch(d)]: a self-recursive
// function is a loop, a parameter every self-call advances by a constant
// is an induction variable with that stride, and a parameter every
// self-call passes unchanged is invariant. A read `array_get A e` of an
// invariant array A gets `array_prefetch A e'` placed before it, with e'
// the index of the iteration distance iterations ahead, when the cost
// model predicts a miss the hardware does not hide:
//
//   - indirect: e reads another invariant array at an affine index; the
//     prefetch reads that array distance iterations ahead under a guard
//     that keeps the read in bounds, so it never traps;
//   - strided: e is affine in the induction variable and the stride is
//     at least a cache line.
//
// The prefetched index uses wrapping arithmetic and divides only by a
// divisor the guard proves positive, so computing it never traps, and
// array_prefetch never faults for any address: the rewrite changes no
// value and no trap, and the kernel re-admits it. d in @[prefetch(d)]
// fixes the distance; the cost model still decides where a prefetch pays
// (the measurements behind it are above).
func PlacePrefetch(v *domains.View) (*core.ModuleData, []Prefetch, error) {
	var report []Prefetch
	var out *core.ModuleData
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		args, ok := attr(d, "prefetch")
		if !ok {
			continue
		}
		fixed := int64(0)
		switch len(args) {
		case 0:
		case 1:
			n, err := strconv.ParseInt(args[0], 10, 64)
			if err != nil || n < 1 || n > 1024 {
				return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[prefetch(d)] takes a distance 1 ≤ d ≤ 1024, not %q", d.Name, args[0])
			}
			fixed = n
		default:
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[prefetch] takes at most one distance", d.Name)
		}
		if d.Kind != "fn" && d.Kind != "def" || d.Body == nil || len(d.Params) == 0 {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[prefetch] applies to loop functions", d.Name)
		}
		lp, err := analyseLoop(d)
		if err != nil {
			return nil, nil, err
		}
		body, recs := lp.place(d.Body, fixed)
		report = append(report, recs...)
		if body == d.Body {
			continue
		}
		if out == nil {
			md := *v.Data
			md.Decls = append([]core.Decl(nil), v.Data.Decls...)
			out = &md
		}
		out.Decls[i].Body = body
	}
	return out, report, nil
}

// loop is the induction structure of a self-recursive function.
type loop struct {
	decl      string
	stride    map[string]int64 // induction variables
	invariant map[string]bool  // parameters every self-call passes unchanged
	bound     map[string]bool  // names bound inside the body (shadowing)
	cost      int
	span      ir.Span
}

func analyseLoop(d *core.Decl) (*loop, error) {
	lp := &loop{decl: d.Name, stride: map[string]int64{}, invariant: map[string]bool{}, bound: map[string]bool{}, span: d.Span}
	var calls [][]*core.Term
	ops := 0
	rewrite.Walk(d.Body, func(t *core.Term) bool {
		switch t.Kind {
		case core.KApp, core.KPrim, core.KIf, core.KMatch:
			ops++
		}
		for _, b := range t.Binds {
			if b != nil {
				lp.bound[b.Name] = true
			}
		}
		for _, c := range t.Cases {
			if c != nil {
				for _, n := range patternNames(c.Pattern, nil) {
					lp.bound[n] = true
				}
			}
		}
		if name, args := rewrite.Head(t); name == d.Name && t.Kind == core.KApp {
			calls = append(calls, args)
		}
		return true
	})
	if len(calls) == 0 {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[prefetch] needs a loop: the function never calls itself", d.Name)
	}
	lp.cost = ops*issueCycles + loopOverheadOp
	for k, p := range d.Params {
		if lp.bound[p.Name] {
			continue
		}
		step, inv := int64(0), true
		for _, args := range calls {
			if len(args) != len(d.Params) {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: a self-call passes %d arguments, not %d", d.Name, len(args), len(d.Params))
			}
			a := args[k]
			if a.Kind == core.KVar && a.Name == p.Name {
				step = -1 << 62 // passed unchanged: not an induction variable
				continue
			}
			inv = false
			s, ok := affineStep(a, p.Name)
			if !ok || step != 0 && step != s {
				step = -1 << 62
				continue
			}
			step = s
		}
		switch {
		case inv:
			lp.invariant[p.Name] = true
		case step != -1<<62 && step != 0:
			lp.stride[p.Name] = step
		}
	}
	if len(lp.stride) == 0 {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[prefetch] needs an induction variable: a parameter every self-call advances by a constant", d.Name)
	}
	return lp, nil
}

// affineStep recognizes x + c, x +% c, x - c and x -% c for a constant c.
func affineStep(t *core.Term, x string) (int64, bool) {
	if t.Kind != core.KPrim || len(t.Args) != 2 || t.Args[0].Kind != core.KVar || t.Args[0].Name != x {
		return 0, false
	}
	c, ok := literal(t.Args[1])
	if !ok {
		return 0, false
	}
	switch t.Name {
	case "+", "+%":
		return c, true
	case "-", "-%":
		return -c, true
	}
	return 0, false
}

func literal(t *core.Term) (int64, bool) {
	if t == nil || t.Kind != core.KLit || t.Name != "int" && t.Name != "nat" {
		return 0, false
	}
	return int64(t.Value), true
}

// place inserts the prefetches of the reads of body.
func (lp *loop) place(body *core.Term, fixed int64) (*core.Term, []Prefetch) {
	var recs []Prefetch
	seen := map[string]bool{}
	out := rewrite.Term(body, func(t *core.Term) (*core.Term, bool) {
		name, args, ok := core.ArrayCall(t)
		if !ok || name != "array_get" && name != core.ArrayGetUnchecked || len(args) != 2 {
			return nil, false
		}
		arr, idx := args[0], args[1]
		if arr.Kind != core.KVar || !lp.invariant[arr.Name] {
			return nil, false
		}
		ix, ok := lp.index(idx)
		if !ok {
			return nil, false
		}
		key := arr.Name + "[" + idx.String() + "]"
		if seen[key] {
			return nil, false
		}
		seen[key] = true
		rec := Prefetch{Decl: lp.decl, Array: arr.Name, Kind: "strided", Stride: ix.stride, IterationCost: lp.cost}
		if ix.indirect {
			rec.Kind = "indirect"
		}
		if !ix.indirect && abs(ix.stride) < lineWords {
			rec.Declined = fmt.Sprintf("stride %d stays within a cache line: the hardware prefetcher streams it", ix.stride)
			recs = append(recs, rec)
			return nil, false
		}
		dist := fixed
		if dist == 0 {
			dist = int64(min(max((missLatency+lp.cost-1)/lp.cost, minDistance), maxDistance))
			if !ix.indirect {
				dist = max(min(dist, maxAheadBytes/(abs(ix.stride)*8)), 1)
			}
		}
		rec.Distance = dist
		recs = append(recs, rec)
		ahead := lp.ahead(idx, ix.iv, ix.stride*int64(dist))
		pf := arrayBuiltin("array_prefetch", rewrite.Con("Unit"), arrayElemArg(t), t.Span, arr, ahead)
		guard := lp.guard(ahead, idx.Span)
		if guard != nil {
			pf = &core.Term{Kind: core.KIf, Args: []*core.Term{guard, pf, {Kind: core.KUnit, Type: rewrite.Con("Unit"), Span: t.Span}},
				Type: rewrite.Con("Unit"), Span: t.Span}
		}
		return rewrite.Let(fmt.Sprintf("prefetch$%d", len(recs)), pf, t), true
	})
	return out, recs
}

func abs(n int64) int64 {
	if n < 0 {
		return -n
	}
	return n
}

// arrayElemArg is the erased element-type argument of an elaborated array
// builtin application.
func arrayElemArg(t *core.Term) *core.Term {
	if len(t.Args) > 1 && t.Args[1].IsType() {
		return t.Args[1]
	}
	return rewrite.Con("Int")
}

// indexShape is what prefetch-place knows about an index expression.
type indexShape struct {
	iv       string // the induction variable it depends on
	stride   int64
	indirect bool
}

// index classifies an index expression: built from one induction
// variable, invariant parameters, integer literals, + - * (checked or
// wrapping), % and / by an invariant or literal divisor, and reads of
// invariant arrays.
func (lp *loop) index(t *core.Term) (indexShape, bool) {
	var ix indexShape
	ok := true
	var visit func(t *core.Term)
	visit = func(t *core.Term) {
		if !ok {
			return
		}
		switch t.Kind {
		case core.KLit:
			_, ok = literal(t)
		case core.KVar:
			switch {
			case lp.stride[t.Name] != 0:
				if ix.iv != "" && ix.iv != t.Name {
					ok = false
				}
				ix.iv, ix.stride = t.Name, lp.stride[t.Name]
			case !lp.invariant[t.Name]:
				ok = false
			}
		case core.KPrim:
			if len(t.Args) != 2 {
				ok = false
				return
			}
			switch t.Name {
			case "+", "-", "*", "+%", "-%", "*%":
			case "%", "/":
				if d := t.Args[1]; !(d.Kind == core.KVar && lp.invariant[d.Name]) && !isArrayLen(d, lp) {
					if c, lit := literal(d); !lit || c <= 0 {
						ok = false
						return
					}
				}
			default:
				ok = false
				return
			}
			visit(t.Args[0])
			visit(t.Args[1])
		case core.KApp:
			name, args, isArr := core.ArrayCall(t)
			switch {
			case isArr && (name == "array_get" || name == core.ArrayGetUnchecked) && len(args) == 2 && args[0].Kind == core.KVar && lp.invariant[args[0].Name]:
				ix.indirect = true
				visit(args[1])
			case isArrayLen(t, lp):
			default:
				ok = false
			}
		default:
			ok = false
		}
	}
	visit(t)
	return ix, ok && ix.iv != ""
}

// isArrayLen recognizes array_len of an invariant array.
func isArrayLen(t *core.Term, lp *loop) bool {
	name, args, ok := core.ArrayCall(t)
	return ok && name == "array_len" && len(args) == 1 && args[0].Kind == core.KVar && lp.invariant[args[0].Name]
}

// ahead is t at iv + delta with wrapping arithmetic, so the prefetched
// index never traps on overflow.
func (lp *loop) ahead(t *core.Term, iv string, delta int64) *core.Term {
	return rewrite.Deep(t, func(n *core.Term) *core.Term {
		switch {
		case n.Kind == core.KVar && n.Name == iv:
			return wrapping("+%", n, rewrite.Int(delta, n.Span))
		case n.Kind == core.KPrim && (n.Name == "+" || n.Name == "-" || n.Name == "*"):
			n.Name += "%"
			n.Type = rewrite.Con("Int")
		}
		return n
	}, nil)
}

func wrapping(op string, a, b *core.Term) *core.Term {
	return &core.Term{Kind: core.KPrim, Name: op, Args: []*core.Term{a, b}, Type: rewrite.Con("Int"), Span: a.Span}
}

// guard is the condition under which computing the prefetched index t
// cannot trap: every array it reads is read in bounds and every divisor
// is positive (no division by zero, no MIN / -1). nil: nothing to guard.
func (lp *loop) guard(t *core.Term, span ir.Span) *core.Term {
	var conds []*core.Term
	rewrite.Walk(t, func(n *core.Term) bool {
		if name, args, ok := core.ArrayCall(n); ok && (name == "array_get" || name == core.ArrayGetUnchecked) && len(args) == 2 {
			length := arrayBuiltin("array_len", rewrite.Con("Int"), arrayElemArg(n), span, args[0])
			conds = append(conds, compare("≤", rewrite.Int(0, span), args[1]), compare("<", args[1], length))
		}
		if n.Kind == core.KPrim && (n.Name == "%" || n.Name == "/") && len(n.Args) == 2 {
			if c, lit := literal(n.Args[1]); !lit || c <= 0 {
				conds = append(conds, compare("<", rewrite.Int(0, span), n.Args[1]))
			}
		}
		return true
	})
	if len(conds) == 0 {
		return nil
	}
	// Divisors first: an index read is only computed once its own
	// divisors are known positive; the conjunction is evaluated left to
	// right as nested conditions.
	g := conds[len(conds)-1]
	for i := len(conds) - 2; i >= 0; i-- {
		g = &core.Term{Kind: core.KIf, Args: []*core.Term{conds[i], g, rewrite.Bool(false, span)}, Type: rewrite.Con("Bool"), Span: span}
	}
	return g
}

func compare(op string, a, b *core.Term) *core.Term {
	return &core.Term{Kind: core.KPrim, Name: op, Args: []*core.Term{a, b}, Type: rewrite.Con("Bool"), Span: a.Span}
}
