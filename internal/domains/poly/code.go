package poly

import (
	"maps"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// nestCode is what code generation needs of a lifted nest: the loop
// functions and, per level, their parameters as affine forms.
type nestCode struct {
	decl   *core.Decl
	levels []loopFn
	scopes []map[string]Aff
	// symbol maps the outermost function's parameters (the array
	// excluded) to their symbols; its index's symbol is the start.
	symbol map[string]string
}

// newLoop is one loop of the generated nest: its variable runs from lo
// while below hi, by step.
type newLoop struct {
	v      string // the canonical variable
	lo, hi *core.Term
	step   int64
}

// Code rewrites the nest to run in the order of schedule s
// (poly-extract): it returns the generated loop functions and the new
// body of the outermost loop function, which calls them. Every original
// expression — bounds, subscripts, the statement — is kept as written,
// with the loop functions' parameters replaced by the generated
// functions' variables, so the rewritten nest evaluates exactly the
// statements of the original domain in the new order. nil means the
// schedule keeps the original order (identity, skewing).
func (n *Nest) Code(s Schedule, v *domains.View) ([]core.Decl, *core.Term, error) {
	if s.Kind != Interchange && s.Kind != Tile {
		return nil, nil, nil
	}
	if err := n.generatable(s); err != nil {
		return nil, nil, err
	}
	c := n.code
	f, g := c.levels[0], c.levels[1]
	fd, gd := f.decl, g.decl
	g0 := gen{span: fd.Span}
	// Parameter names of the generated functions: the canonical names,
	// renamed away from every name the copied expressions bind.
	bindings := map[string]bool{}
	binders(g.step, bindings)
	param := map[string]string{}
	taken := map[string]bool{fd.Params[f.array].Name: true}
	for b := range bindings {
		taken[b] = true
	}
	name := func(canon string) string {
		if p, ok := param[canon]; ok {
			return p
		}
		p := canon
		for k := 1; taken[p]; k++ {
			p = canon + "_" + strconv.Itoa(k)
		}
		taken[p], param[canon] = true, p
		return p
	}
	iv, jv := n.Loops[0].Var, n.Loops[1].Var
	for _, sym := range n.Params {
		name(sym)
	}
	name(iv)
	name(jv)
	array := fd.Params[f.array]
	// fmap expresses the outermost function's parameters in the generated
	// variables; index is the variable its index stands for.
	fmap := func(index string) map[string]*core.Term {
		m := map[string]*core.Term{array.Name: g0.v(array.Name, array.Type)}
		for i, p := range fd.Params {
			switch {
			case i == f.array:
			case i == f.index && index != "":
				m[p.Name] = g0.v(param[index], g0.intType())
			default:
				m[p.Name] = g0.v(param[c.symbol[p.Name]], g0.intType())
			}
		}
		return m
	}
	// gmap expresses the inner function's parameters: its index is j, the
	// others are the arguments the outer function passes.
	gmap := func(withI bool) map[string]*core.Term {
		idx := ""
		if withI {
			idx = iv
		}
		fm := fmap(idx)
		args := f.step.Args[1:]
		m := map[string]*core.Term{gd.Params[g.array].Name: g0.v(array.Name, array.Type)}
		for i, p := range gd.Params {
			switch i {
			case g.array:
			case g.index:
				m[p.Name] = g0.v(param[jv], g0.intType())
			default:
				m[p.Name] = substitute(args[i], fm)
			}
		}
		return m
	}
	lo0 := g0.v(param[c.symbol[fd.Params[f.index].Name]], g0.intType())
	hi0 := substitute(f.hi, fmap(""))
	lo1 := substitute(f.step.Args[1+g.index], fmap(""))
	hi1 := substitute(g.hi, gmap(false))
	body := substitute(g.step, gmap(true))
	// The outermost function enters the generated nest at the first
	// loop's start, written over its own parameters.
	var loops []newLoop
	var entryLo, entryHi *core.Term
	switch s.Kind {
	case Interchange:
		loops = []newLoop{{v: jv, lo: lo1, hi: hi1, step: 1}, {v: iv, lo: lo0, hi: hi0, step: 1}}
		entryLo = substitute(f.step.Args[1+g.index], nil)
		// The inner function's bound over the outer function's own
		// parameters (rectangular: it does not use the outer index).
		own := map[string]*core.Term{}
		for i, p := range gd.Params {
			if i != g.array {
				own[p.Name] = f.step.Args[1+i]
			}
		}
		entryHi = substitute(g.hi, own)
	case Tile:
		canon := map[string]bool{iv: true, jv: true}
		for _, sym := range n.Params {
			canon[sym] = true
		}
		ti, tj := "t"+iv, "t"+jv
		for k := 1; canon[ti] || canon[tj]; k++ {
			ti, tj = "t"+iv+strconv.Itoa(k), "t"+jv+strconv.Itoa(k)
		}
		name(ti)
		name(tj)
		entryLo = g0.v(fd.Params[f.index].Name, fd.Params[f.index].Type)
		entryHi = substitute(f.hi, nil)
		vi, vj := g0.v(param[ti], g0.intType()), g0.v(param[tj], g0.intType())
		loops = []newLoop{
			{v: ti, lo: lo0, hi: hi0, step: s.Size},
			{v: tj, lo: lo1, hi: hi1, step: s.Size},
			{v: iv, lo: vi, hi: g0.min(g0.add(vi, g0.lit(s.Size)), hi0), step: 1},
			{v: jv, lo: vj, hi: g0.min(g0.add(vj, g0.lit(s.Size)), hi1), step: 1},
		}
	}
	// Function names: F_poly1, F_poly2, … not yet declared.
	names := make([]string, len(loops))
	k := 1
	for i := range loops {
		for ; v.Decl(fd.Name+"_poly"+strconv.Itoa(k)) != nil; k++ {
		}
		names[i] = fd.Name + "_poly" + strconv.Itoa(k)
		k++
	}
	// Loop i's parameters: the array, its variable, its bound (computed
	// once on entry, so the bound minus the variable is the loop's
	// termination metric), every symbol, then the variables of the loops
	// around it.
	bound := "hi"
	for k := 1; taken[bound]; k++ {
		bound = "hi_" + strconv.Itoa(k)
	}
	taken[bound] = true
	params := func(i int) []*core.Binding {
		ps := []*core.Binding{{Name: array.Name, Mult: array.Mult, Type: array.Type, Span: fd.Span}}
		ps = append(ps, g0.param(param[loops[i].v]), g0.param(bound))
		for _, sym := range n.Params {
			ps = append(ps, g0.param(param[sym]))
		}
		for _, l := range loops[:i] {
			ps = append(ps, g0.param(param[l.v]))
		}
		return ps
	}
	decls := make([]core.Decl, len(loops))
	for i := range loops {
		decls[i] = core.Decl{Kind: "fn", Name: names[i], Modifiers: []string{"total"}, Params: params(i),
			Result: array.Type, Effect: fd.Effect, Span: fd.Span}
	}
	// call is loop i entered at start below hi with the variables in
	// scope.
	call := func(i int, a, start, hi *core.Term) *core.Term {
		d := &decls[i]
		args := []*core.Term{g0.fn(d), a, start, hi}
		for _, p := range d.Params[3:] {
			args = append(args, g0.v(p.Name, p.Type))
		}
		return &core.Term{Kind: core.KApp, Args: args, Type: array.Type, Span: fd.Span}
	}
	for i := len(loops) - 1; i >= 0; i-- {
		l := loops[i]
		d := &decls[i]
		a := g0.v(array.Name, array.Type)
		inner := body
		if i+1 < len(loops) {
			inner = call(i+1, a, loops[i+1].lo, loops[i+1].hi)
		}
		me := g0.v(param[l.v], g0.intType())
		hi := g0.v(bound, g0.intType())
		next := call(i, inner, g0.add(me, g0.lit(l.step)), hi)
		exit := &core.Term{Kind: core.KPrim, Name: "≤", Args: []*core.Term{hi, me}, Type: g0.boolType(), Span: fd.Span}
		d.Body = &core.Term{Kind: core.KIf, Args: []*core.Term{exit, g0.v(array.Name, array.Type), next}, Type: array.Type, Span: fd.Span}
	}
	// The outermost function's own parameters are the symbols.
	bySymbol := make(map[string]*core.Binding, len(c.symbol))
	for _, p := range fd.Params {
		if sym, ok := c.symbol[p.Name]; ok {
			bySymbol[sym] = p
		}
	}
	args := []*core.Term{g0.fn(&decls[0]), g0.v(array.Name, array.Type), entryLo, entryHi}
	for _, sym := range n.Params {
		p := bySymbol[sym]
		args = append(args, g0.v(p.Name, p.Type))
	}
	return decls, &core.Term{Kind: core.KApp, Args: args, Type: array.Type, Span: fd.Span}, nil
}

// binders collects the names a term binds.
func binders(t *core.Term, out map[string]bool) {
	if t == nil {
		return
	}
	for _, b := range t.Binds {
		if b != nil {
			out[b.Name] = true
		}
	}
	for _, a := range t.Args {
		binders(a, out)
	}
}

// substitute copies t with every free variable in m replaced; the copied
// nodes keep their types and spans and drop their node ids.
func substitute(t *core.Term, m map[string]*core.Term) *core.Term {
	if t == nil {
		return nil
	}
	if t.Kind == core.KVar {
		if r, ok := m[t.Name]; ok {
			return core.CloneTerm(r)
		}
	}
	c := *t
	c.ID = 0
	c.Args = make([]*core.Term, len(t.Args))
	inner := m
	if t.Kind == core.KLet {
		for _, b := range t.Binds {
			if b == nil || m[b.Name] == nil {
				continue
			}
			if len(inner) == len(m) {
				inner = maps.Clone(m)
			}
			delete(inner, b.Name)
		}
	}
	for i, a := range t.Args {
		if t.Kind == core.KLet && i > 0 {
			c.Args[i] = substitute(a, inner)
		} else {
			c.Args[i] = substitute(a, m)
		}
	}
	return &c
}

type gen struct{ span ir.Span }

func (g gen) intType() *core.Term  { return &core.Term{Kind: core.KCon, Name: "Int", Span: g.span} }
func (g gen) boolType() *core.Term { return &core.Term{Kind: core.KCon, Name: "Bool", Span: g.span} }

func (g gen) v(name string, t *core.Term) *core.Term {
	return &core.Term{Kind: core.KVar, Name: name, Type: core.CloneTerm(t), Span: g.span}
}

func (g gen) param(name string) *core.Binding {
	return &core.Binding{Name: name, Mult: ir.Unrestricted, Type: g.intType(), Span: g.span}
}

func (g gen) lit(n int64) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(n, 10), Value: uint64(n), Type: g.intType(), Span: g.span}
}

func (g gen) add(a, b *core.Term) *core.Term {
	return &core.Term{Kind: core.KPrim, Name: "+", Args: []*core.Term{a, b}, Type: g.intType(), Span: g.span}
}

// min is `if a ≤ b then a else b` over pure operands.
func (g gen) min(a, b *core.Term) *core.Term {
	le := &core.Term{Kind: core.KPrim, Name: "≤", Args: []*core.Term{a, b}, Type: g.boolType(), Span: g.span}
	return &core.Term{Kind: core.KIf, Args: []*core.Term{le, core.CloneTerm(a), core.CloneTerm(b)}, Type: g.intType(), Span: g.span}
}

// fn is a reference to a function declaration, typed by its signature.
func (g gen) fn(d *core.Decl) *core.Term {
	result := d.Result
	for i := len(d.Params) - 1; i >= 0; i-- {
		result = &core.Term{Kind: core.KPi, Binds: []*core.Binding{d.Params[i]}, Args: []*core.Term{result},
			Effect: d.Effect, Grade: d.Grade, Type: &core.Term{Kind: core.KType}}
	}
	return &core.Term{Kind: core.KVar, Name: d.Name, Type: result, Span: g.span}
}
