package poly

import (
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Attribute marks the outermost loop function of a nest: `@[poly]` lets
// poly-schedule choose the schedule, `@[poly(interchange)]`,
// `@[poly(skew)]` and `@[poly(tile, b)]` request one.
const Attribute = "poly"

// loopFn is a recognized loop function: `if hi ≤ k then a else f step …
// (k + 1) …` with a the array parameter, k the index parameter and every
// other parameter passed through unchanged.
type loopFn struct {
	decl  *core.Decl
	array int // parameter positions
	index int
	hi    *core.Term
	step  *core.Term // the array argument of the recursive call
	cond  *core.Term
}

// Extract lifts the loop nest of every `@[poly]` function of the view
// (poly-lift). A marked function that is not an affine nest is reported
// at the construct that is not.
func Extract(v *domains.View) ([]*Nest, error) {
	var out []*Nest
	for _, d := range v.Attributed(Attribute) {
		n, err := lift(v, d)
		if err != nil {
			return nil, err
		}
		out = append(out, n)
	}
	return out, nil
}

func diag(span ir.Span, format string, args ...any) error {
	return domains.Diagnostic(DiagCode, span, format, args...)
}

// recognize checks that d is a loop function.
func recognize(d *core.Decl) (loopFn, error) {
	l := loopFn{decl: d, array: -1, index: -1}
	if d.Kind != "fn" || d.Body == nil || !slices.Contains(d.Modifiers, "total") {
		return l, diag(d.Span, "%s is not a total function: loops are total recursive functions", d.Name)
	}
	for _, lab := range d.Effect.Labels {
		if lab != "alloc" {
			return l, diag(d.Span, "%s performs %s: a loop's row has only alloc", d.Name, lab)
		}
	}
	if d.Effect.Tail != "" {
		return l, diag(d.Span, "%s has an open effect row", d.Name)
	}
	for i, p := range d.Params {
		switch {
		case p.Mult == ir.Erased:
			return l, diag(p.Span, "%s: erased parameter %s in a loop function", d.Name, p.Name)
		case isArrayType(p.Type):
			if l.array >= 0 {
				return l, diag(p.Span, "%s: a loop updates one array; %s is a second", d.Name, p.Name)
			}
			l.array = i
		case !isIntType(p.Type):
			return l, diag(p.Span, "%s: parameter %s has type %s; loop parameters are Int or the array", d.Name, p.Name, p.Type)
		}
	}
	if l.array < 0 || !isArrayType(d.Result) {
		return l, diag(d.Span, "%s does not update an array: a loop takes and returns one Array", d.Name)
	}
	body := d.Body
	if body.Kind != core.KIf || len(body.Args) != 3 {
		return l, diag(body.Span, "%s: a loop is `if hi ≤ k then a else …`", d.Name)
	}
	cond, then, els := body.Args[0], body.Args[1], body.Args[2]
	var k *core.Term
	switch {
	case cond.Kind == core.KPrim && len(cond.Args) == 2 && (cond.Name == "≤" || cond.Name == "<="):
		l.hi, k = cond.Args[0], cond.Args[1]
	case cond.Kind == core.KPrim && len(cond.Args) == 2 && (cond.Name == "≥" || cond.Name == ">="):
		k, l.hi = cond.Args[0], cond.Args[1]
	default:
		return l, diag(cond.Span, "%s: the exit test is `hi ≤ k`", d.Name)
	}
	l.cond = cond
	if k.Kind == core.KVar {
		l.index = slices.IndexFunc(d.Params, func(p *core.Binding) bool { return p.Name == k.Name })
	}
	if l.index < 0 || l.index == l.array {
		return l, diag(k.Span, "%s: the exit test compares an Int parameter", d.Name)
	}
	if !isVar(then, d.Params[l.array].Name) {
		return l, diag(then.Span, "%s: the loop returns its array %s when it exits", d.Name, d.Params[l.array].Name)
	}
	if els.Kind != core.KApp || len(els.Args) != len(d.Params)+1 || !isVar(els.Args[0], d.Name) {
		return l, diag(els.Span, "%s: the loop continues with a call of %s on every parameter", d.Name, d.Name)
	}
	for i, p := range d.Params {
		a := els.Args[i+1]
		switch i {
		case l.array:
			l.step = a
		case l.index:
			if !isIncrement(a, p.Name) {
				return l, diag(a.Span, "%s: the loop continues with %s + 1", d.Name, p.Name)
			}
		default:
			if !isVar(a, p.Name) {
				return l, diag(a.Span, "%s: parameter %s changes between iterations; only the index may", d.Name, p.Name)
			}
		}
	}
	return l, nil
}

func isVar(t *core.Term, name string) bool { return t != nil && t.Kind == core.KVar && t.Name == name }

func isIntType(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && (t.Name == "Int" || t.Name == "Nat")
}

// isIncrement matches k + 1 (and its wrapping or checked-free forms).
func isIncrement(t *core.Term, k string) bool {
	if t.Kind != core.KPrim || len(t.Args) != 2 || (t.Name != "+" && t.Name != "+%") {
		return false
	}
	one := func(x *core.Term) bool { n, ok := intLit(x); return ok && n == 1 }
	return isVar(t.Args[0], k) && one(t.Args[1]) || one(t.Args[0]) && isVar(t.Args[1], k)
}

func intLit(t *core.Term) (int64, bool) {
	if t.Kind != core.KLit || (t.Name != "int" && t.Name != "nat") {
		return 0, false
	}
	n, err := strconv.ParseInt(t.Text, 0, 64)
	return n, err == nil
}

// affOf reads an affine form over the variables in scope: literals,
// variables, + and −, and products with a constant.
func affOf(t *core.Term, scope map[string]Aff) (Aff, bool) {
	switch t.Kind {
	case core.KLit:
		n, ok := intLit(t)
		return constAff(n), ok
	case core.KVar:
		a, ok := scope[t.Name]
		return a, ok
	case core.KPrim:
		if len(t.Args) == 1 && t.Name == "-" {
			a, ok := affOf(t.Args[0], scope)
			return a.scale(-1), ok
		}
		if len(t.Args) != 2 {
			return Aff{}, false
		}
		a, ok1 := affOf(t.Args[0], scope)
		b, ok2 := affOf(t.Args[1], scope)
		if !ok1 || !ok2 {
			return Aff{}, false
		}
		switch strings.TrimSuffix(t.Name, "%") {
		case "+":
			return a.add(b, 1), true
		case "-":
			return a.add(b, -1), true
		case "*":
			switch {
			case a.constant():
				return b.scale(a.Const), true
			case b.constant():
				return a.scale(b.Const), true
			}
		}
	}
	return Aff{}, false
}

// The array builtins a statement may use, as the mid-end leaves them.
func isArraySet(name string) bool {
	switch name {
	case "array_set", core.ArraySetUnchecked, core.ArraySetInPlace, core.ArraySetInPlaceUnchecked:
		return true
	}
	return false
}

func isArrayGet(name string) bool { return name == "array_get" || name == core.ArrayGetUnchecked }

// lifter carries the nest being lifted.
type lifter struct {
	v      *domains.View
	n      *Nest
	names  map[string]bool // every symbol and loop variable
	levels []loopFn
	// scopes are, per level, the loop function's parameters (the array
	// excluded) as affine forms over the symbols and loop variables.
	scopes []map[string]Aff
}

func (x *lifter) fresh(base string) string {
	name := base
	for k := 1; x.names[name]; k++ {
		name = base + strconv.Itoa(k)
	}
	x.names[name] = true
	return name
}

func lift(v *domains.View, d *core.Decl) (*Nest, error) {
	req, err := requested(d)
	if err != nil {
		return nil, err
	}
	x := &lifter{v: v, n: &Nest{Decl: d.Name, Span: d.Span, Requested: req}, names: map[string]bool{}}
	top, err := recognize(d)
	if err != nil {
		return nil, err
	}
	x.n.Array = d.Params[top.array].Name
	// The outermost function's parameters are the nest's symbols; its
	// index parameter is the first loop's start.
	scope := map[string]Aff{}
	for i, p := range d.Params {
		if i != top.array {
			scope[p.Name] = varAff(x.fresh(p.Name))
		}
	}
	for _, a := range scope {
		for s := range a.Coef {
			x.n.Params = append(x.n.Params, s)
		}
	}
	slices.Sort(x.n.Params)
	x.n.Context = context(d, scope)
	lo := scope[d.Params[top.index].Name]
	if err := x.loops(top, scope, lo); err != nil {
		return nil, err
	}
	x.n.Sample = sample(v, top, scope)
	symbol := make(map[string]string, len(scope))
	for name, a := range scope {
		for s := range a.Coef {
			symbol[name] = s
		}
	}
	x.n.code = &nestCode{decl: d, levels: x.levels, scopes: x.scopes, symbol: symbol}
	return x.n, nil
}

// loops lifts loop function l entered with its parameters at scope (the
// index excluded) and its index starting at lo.
func (x *lifter) loops(l loopFn, scope map[string]Aff, lo Aff) error {
	d := l.decl
	if slices.ContainsFunc(x.levels, func(o loopFn) bool { return o.decl == d }) {
		return diag(d.Span, "%s calls itself as an inner loop: loop nests are not mutually recursive", d.Name)
	}
	outer := maps.Clone(scope)
	delete(outer, d.Params[l.index].Name)
	hi, ok := affOf(l.hi, outer)
	if !ok {
		return diag(l.hi.Span, "%s: the bound %s is not affine in the parameters and outer indices", d.Name, l.hi)
	}
	idx := x.fresh(d.Params[l.index].Name)
	x.n.Loops = append(x.n.Loops, Loop{Var: idx, Lo: lo, Hi: hi, Fn: d.Name, Span: d.Body.Span})
	x.levels = append(x.levels, l)
	inner := maps.Clone(outer)
	inner[d.Params[l.index].Name] = varAff(idx)
	x.scopes = append(x.scopes, inner)
	array := d.Params[l.array].Name
	step := l.step
	if step.Kind != core.KApp || len(step.Args) == 0 || step.Args[0].Kind != core.KVar {
		return diag(step.Span, "%s: the loop body is an inner loop or one array_set", d.Name)
	}
	if name, args, ok := core.ArrayCall(step); ok && isArraySet(name) {
		return x.statement(d, step, args, array, inner)
	}
	g := x.v.Decl(step.Args[0].Name)
	if g == nil {
		return diag(step.Span, "%s: the loop body is an inner loop or one array_set", d.Name)
	}
	gl, err := recognize(g)
	if err != nil {
		return err
	}
	args := step.Args[1:]
	if len(args) != len(g.Params) || !isVar(args[gl.array], array) {
		return diag(step.Span, "%s: the inner loop %s is called on the array %s and every parameter", d.Name, g.Name, array)
	}
	gscope := map[string]Aff{}
	for i, p := range g.Params {
		if i == gl.array {
			continue
		}
		a, ok := affOf(args[i], inner)
		if !ok {
			return diag(args[i].Span, "%s: the argument %s of %s is not affine", d.Name, args[i], g.Name)
		}
		gscope[p.Name] = a
	}
	return x.loops(gl, gscope, gscope[g.Params[gl.index].Name])
}

// statement lifts `array_set a w e` (args: its runtime arguments a, w,
// e) with the reads `array_get a r` of e.
func (x *lifter) statement(d *core.Decl, st *core.Term, args []*core.Term, array string, scope map[string]Aff) error {
	if len(args) != 3 || !isVar(args[0], array) {
		return diag(st.Span, "%s: the statement updates the loop's array %s", d.Name, array)
	}
	w, ok := affOf(args[1], scope)
	if !ok {
		return diag(args[1].Span, "%s: the subscript %s is not affine in the parameters and indices", d.Name, args[1])
	}
	x.n.Write = Access{Index: []Aff{w}, Span: st.Span}
	return x.reads(d, args[2], array, scope)
}

// reads collects the reads of the statement's value; the value may use
// the array only through array_get and array_len, and binds no name the
// nest uses.
func (x *lifter) reads(d *core.Decl, t *core.Term, array string, scope map[string]Aff) error {
	switch t.Kind {
	case core.KMatch, core.KLam:
		return diag(t.Span, "%s: a statement's value is arithmetic over array reads", d.Name)
	case core.KVar:
		if t.Name == array {
			return diag(t.Span, "%s: the statement uses %s other than by array_get", d.Name, array)
		}
		return nil
	case core.KLet:
		for _, b := range t.Binds {
			if b != nil {
				if _, shadows := scope[b.Name]; shadows || b.Name == array {
					return diag(t.Span, "%s: the statement rebinds %s", d.Name, b.Name)
				}
			}
		}
	case core.KApp:
		name, args, ok := core.ArrayCall(t)
		if ok && isArrayGet(name) && len(args) == 2 && isVar(args[0], array) {
			r, ok := affOf(args[1], scope)
			if !ok {
				return diag(args[1].Span, "%s: the subscript %s is not affine in the parameters and indices", d.Name, args[1])
			}
			x.n.Reads = append(x.n.Reads, Access{Index: []Aff{r}, Span: t.Span})
			return nil
		}
		if ok && name == "array_len" && len(args) == 1 && isVar(args[0], array) {
			return nil
		}
	}
	for _, a := range t.Args {
		if err := x.reads(d, a, array, scope); err != nil {
			return err
		}
	}
	return nil
}

// requested reads the schedule `@[poly(…)]` names.
func requested(d *core.Decl) (*Schedule, error) {
	for _, attr := range d.Attributes {
		if domains.AttributeName(attr) != Attribute {
			continue
		}
		args := domains.AttributeArgs(attr)
		if len(args) == 0 {
			return nil, nil
		}
		bad := diag(d.Span, "%s: @[poly(%s)] names no schedule: interchange, skew or tile, b", d.Name, strings.Join(args, ", "))
		var s Schedule
		switch args[0] {
		case "identity":
			s.Kind = Identity
		case "interchange":
			s.Kind = Interchange
		case "skew":
			s.Kind = Skew
		case "tile":
			if len(args) != 2 {
				return nil, bad
			}
			b, err := strconv.ParseInt(args[1], 10, 64)
			if err != nil || b < 1 {
				return nil, bad
			}
			s = Schedule{Kind: Tile, Size: b}
			return &s, nil
		default:
			return nil, bad
		}
		if len(args) != 1 {
			return nil, bad
		}
		return &s, nil
	}
	return nil, nil
}

// sample finds a call of the nest's function whose parameter arguments
// are constants; without one every parameter is 8 and the start 0. scope
// maps the function's parameters to their symbols.
func sample(v *domains.View, top loopFn, scope map[string]Aff) map[string]int64 {
	d := top.decl
	var found map[string]int64
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil || found != nil {
			return
		}
		if t.Kind == core.KApp && len(t.Args) == len(d.Params)+1 && isVar(t.Args[0], d.Name) {
			vals := map[string]int64{}
			for i, p := range d.Params {
				if i == top.array {
					continue
				}
				c, ok := v.Eval(t.Args[i+1])
				if !ok || (c.Kind != domains.VInt && c.Kind != domains.VNat) {
					vals = nil
					break
				}
				vals[p.Name] = c.Int
			}
			if vals != nil {
				found = vals
				return
			}
		}
		for _, a := range t.Args {
			walk(a)
		}
		for _, c := range t.Cases {
			walk(c.Body)
		}
	}
	for i := range v.Data.Decls {
		if o := &v.Data.Decls[i]; o.Name != d.Name {
			walk(o.Body)
		}
	}
	out := make(map[string]int64, len(scope))
	for i, p := range d.Params {
		if i == top.array {
			continue
		}
		var sym string
		for s := range scope[p.Name].Coef {
			sym = s
		}
		switch {
		case found != nil:
			out[sym] = found[p.Name]
		case i == top.index:
			out[sym] = 0
		default:
			out[sym] = 8
		}
	}
	return out
}

// context collects the affine facts the refinements of d's parameters
// and its preconditions state, over the symbols of scope. Atoms outside
// the affine conjunctive fragment are left out: a weaker context only
// makes legality harder to prove.
func context(d *core.Decl, scope map[string]Aff) []Fact {
	var out []Fact
	for _, p := range d.Params {
		if p.Type != nil && p.Type.Kind == core.KRefine {
			own := maps.Clone(scope)
			own[p.Type.Name] = scope[p.Name]
			out = facts(p.Type.Formula, own, out)
		}
	}
	for _, c := range d.Contracts {
		if c.Kind == "requires" {
			out = facts(c.Formula, scope, out)
		}
	}
	return out
}

func facts(f *core.Formula, scope map[string]Aff, out []Fact) []Fact {
	if f == nil {
		return out
	}
	switch f.Kind {
	case core.FormAnd:
		for _, a := range f.Args {
			out = facts(a, scope, out)
		}
	case core.FormAtom:
		l, ok1 := linAff(f.Left, scope)
		r, ok2 := linAff(f.Right, scope)
		if !ok1 || !ok2 {
			return out
		}
		switch f.Comp {
		case core.CompLe:
			out = append(out, Fact{Aff: r.add(l, -1)})
		case core.CompLt:
			out = append(out, Fact{Aff: r.add(l, -1).add(constAff(1), -1)})
		case core.CompGe:
			out = append(out, Fact{Aff: l.add(r, -1)})
		case core.CompGt:
			out = append(out, Fact{Aff: l.add(r, -1).add(constAff(1), -1)})
		case core.CompEq:
			out = append(out, Fact{Aff: l.add(r, -1), Eq: true})
		}
	}
	return out
}

// linAff reads a refinement-logic linear expression over scope.
func linAff(l *core.LinExpr, scope map[string]Aff) (Aff, bool) {
	if l == nil {
		return Aff{}, true
	}
	if len(l.Terms) > 0 {
		return Aff{}, false
	}
	out := constAff(l.Const)
	for v, c := range l.Coeff {
		a, ok := scope[v]
		if !ok {
			return Aff{}, false
		}
		out = out.add(a, c)
	}
	return out, true
}
