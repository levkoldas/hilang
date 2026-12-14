package fusion

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Stream fusion (stream-fuse, vector-fuse): a pipeline of std::list map
// and filter stages ending in a fold, a sum, a length or a list, or of
// std::vector vecMap and vecZip stages ending in a vecFold, a vecSum or an array,
// becomes one generated loop that runs every stage on an element before
// it reads the next (deforestation: Wadler 1990; stream fusion: Coutts,
// Leshchinskiy and Stewart, ICFP 2007). No intermediate list or array is
// built. The intermediate structures are consumed exactly once by
// construction (each is the argument of the next stage), and the loop
// computes what the stages compute because every stage function is
// pure, terminates, and their traps cannot be told apart by the new
// order (purity.reorderable). The vector loop is a counted loop over the
// arrays' indices, the form the backend's loop vectorizer turns into
// SIMD code.

// stageKind is one stage of a pipeline.
type stageKind struct {
	callee string
	// fn: the stage applies a function; producer: the stage reads a
	// second array (vecZip).
	fn, zip bool
	// in and out name the callee's type binders of the element types.
	in, out string
	kind    string // map filter zip
}

// consumerKind ends a pipeline.
type consumerKind struct {
	callee string
	kind   string // foldl foldr sum length vecFold vecSum
	// fn: a combining function and an initial value come first.
	fn            bool
	result        string // the callee's binder of the result type
	resultLiteral string // the result type when it is fixed
}

var (
	listStages = map[string]stageKind{
		"std::list::map":    {callee: "std::list::map", fn: true, in: "a", out: "b", kind: "map"},
		"std::list::filter": {callee: "std::list::filter", fn: true, in: "a", out: "a", kind: "filter"},
	}
	listConsumers = map[string]consumerKind{
		"std::list::foldl":  {callee: "std::list::foldl", kind: "foldl", fn: true, result: "b"},
		"std::list::foldr":  {callee: "std::list::foldr", kind: "foldr", fn: true, result: "b"},
		"std::list::sum":    {callee: "std::list::sum", kind: "sum", resultLiteral: "Int"},
		"std::list::length": {callee: "std::list::length", kind: "length", resultLiteral: "Nat"},
	}
	vectorStages = map[string]stageKind{
		"std::vector::vecMap": {callee: "std::vector::vecMap", fn: true, kind: "map"},
		"std::vector::vecZip": {callee: "std::vector::vecZip", fn: true, zip: true, kind: "zip"},
	}
	vectorConsumers = map[string]consumerKind{
		"std::vector::vecFold": {callee: "std::vector::vecFold", kind: "vecFold", fn: true, resultLiteral: "Int"},
		"std::vector::vecSum":  {callee: "std::vector::vecSum", kind: "vecSum", resultLiteral: "Int"},
	}
)

// stage is one recognised stage application.
type stage struct {
	kind  stageKind
	app   *core.Term
	fn    *core.Term // the stage function
	other *core.Term // vecZip: the second array
	types map[string]*core.Term
	traps trapSet
	// hoist: a vecZip whose bounds check runs before the loop (the stages
	// before it cannot trap, so its trap comes first in either order).
	hoist bool
}

// Pipeline is a fused pipeline.
type Pipeline struct {
	Decl     string
	Span     ir.Span
	Stages   []string // innermost first
	Consumer string   // "" when the pipeline builds a list or an array
	Function string   // the generated loop
	root     *core.Term
	vector   bool
	stages   []stage
	consumer *consumerKind
	combine  *core.Term // the consumer's function and initial value
	init     *core.Term
	source   *core.Term
	types    map[string]*core.Term
}

// typeArgs binds the type binders of an application's callee to its
// erased arguments; rest are the runtime arguments.
func typeArgs(app *core.Term) (map[string]*core.Term, []*core.Term) {
	var binds []*core.Binding
	for ty := app.Args[0].Type; ty != nil && ty.Kind == core.KPi; ty = ty.Args[0] {
		binds = append(binds, ty.Binds...)
		if len(ty.Args) == 0 {
			break
		}
	}
	types := map[string]*core.Term{}
	var rest []*core.Term
	for i, a := range app.Args[1:] {
		if i < len(binds) && binds[i] != nil && binds[i].Mult == ir.Erased {
			types[binds[i].Name] = a
			continue
		}
		rest = append(rest, a)
	}
	return types, rest
}

func calleeName(t *core.Term) string {
	if t != nil && t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
		return t.Args[0].Name
	}
	return ""
}

// recognise reads the maximal pipeline rooted at t, if t is a consumer or
// a stage and the pipeline has at least two stages and consumers.
func (f *fuser) recognise(decl string, t *core.Term) (*Pipeline, bool) {
	name := calleeName(t)
	p := &Pipeline{Decl: decl, Span: t.Span, root: t, types: map[string]*core.Term{}}
	stages, consumers := listStages, listConsumers
	if strings.HasPrefix(name, "std::vector::") {
		stages, consumers, p.vector = vectorStages, vectorConsumers, true
	}
	cur := t
	if c, ok := consumers[name]; ok {
		types, rest := typeArgs(t)
		if c.fn && len(rest) != 3 || !c.fn && len(rest) != 1 {
			return nil, false
		}
		p.consumer = &c
		p.Consumer = c.kind
		if c.result != "" {
			p.types["r"] = types[c.result]
		}
		if c.fn {
			p.combine, p.init = rest[0], rest[1]
		}
		cur = rest[len(rest)-1]
	}
	for {
		k, ok := stages[calleeName(cur)]
		if !ok {
			break
		}
		types, rest := typeArgs(cur)
		want := 2
		if k.zip {
			want = 3
		}
		if len(rest) != want {
			break
		}
		s := stage{kind: k, app: cur, fn: rest[0], types: types}
		if k.zip {
			s.other = rest[1]
		}
		p.stages = append(p.stages, s)
		cur = rest[len(rest)-1]
	}
	p.source = cur
	slices.Reverse(p.stages)
	n := len(p.stages)
	if p.consumer != nil {
		n++
	}
	if n < 2 || len(p.stages) == 0 {
		return nil, false
	}
	for _, s := range p.stages {
		p.Stages = append(p.Stages, s.kind.kind)
	}
	return p, true
}

// legal decides whether the pipeline may be fused: every stage function
// and the consumer's combining function is pure, total and analysable,
// and their traps survive the reordering.
func (f *fuser) legal(p *Pipeline) bool {
	var sets []trapSet
	inner := trapSet{}
	for i := range p.stages {
		st := &p.stages[i]
		s, ok := f.purity.function(st.fn)
		if !ok {
			return false
		}
		st.traps = s
		if st.kind.zip {
			// The unfused zip reads its first array at every index of the
			// second: it traps when the first is shorter.
			st.hoist = inner.none()
			if !st.hoist {
				s = s.union(trapSet{codes: trapBounds})
			}
		}
		inner = inner.union(s)
		sets = append(sets, s)
	}
	if p.consumer != nil {
		switch p.consumer.kind {
		case "foldl", "foldr", "vecFold":
			s, ok := f.purity.function(p.combine)
			if !ok {
				return false
			}
			sets = append(sets, s)
		case "sum", "length":
			sets = append(sets, trapSet{codes: trapOverflow})
		}
	}
	return reorderable(sets...)
}

// param is one parameter of a generated loop, in the order the original
// expression evaluated its argument.
type param struct {
	name, ty string
	arg      *core.Term
}

// source writes the generated loop of a pipeline: its parameters (the
// original arguments in evaluation order) and its body.
func (p *Pipeline) generate(name string) (string, []param) {
	if p.vector {
		return p.generateVector(name)
	}
	// Element type variables: t0 is the source's, each map adds one.
	elem := []string{"t0"}
	maps := 0
	for _, s := range p.stages {
		if s.kind.kind == "map" {
			maps++
			elem = append(elem, fmt.Sprintf("t%d", maps))
		} else {
			elem = append(elem, elem[len(elem)-1])
		}
	}
	last := elem[len(elem)-1]
	var params []param
	result := "List " + last
	if c := p.consumer; c != nil {
		switch c.kind {
		case "foldl":
			params = append(params, param{"k", "r -> " + last + " -> r", p.combine}, param{"z", "r", p.init})
			result = "r"
		case "foldr":
			params = append(params, param{"k", last + " -> r -> r", p.combine}, param{"z", "r", p.init})
			result = "r"
		default:
			result = c.resultLiteral
		}
	}
	for i := len(p.stages) - 1; i >= 0; i-- {
		s := p.stages[i]
		ty := elem[i] + " -> " + elem[i+1]
		if s.kind.kind == "filter" {
			ty = elem[i] + " -> Bool"
		}
		params = append(params, param{fmt.Sprintf("s%d", i+1), ty, s.fn})
	}
	params = append(params, param{"xs", "List t0", p.source})
	call := func(acc string) string {
		args := []string{name}
		for _, q := range params[:len(params)-1] {
			if q.name == "z" && acc != "" {
				args = append(args, acc)
				continue
			}
			args = append(args, q.name)
		}
		return "(" + strings.Join(append(args, "ys"), " ") + ")"
	}
	nilCase, skip := "0", call("")
	switch {
	case p.consumer == nil:
		nilCase = "Nil"
	case p.consumer.fn:
		nilCase = "z"
	}
	end := func(v string) string {
		switch {
		case p.consumer == nil:
			return "Cons " + v + " " + call("")
		case p.consumer.kind == "foldl":
			return call("(k z " + v + ")")
		case p.consumer.kind == "foldr":
			return "k " + v + " " + call("")
		case p.consumer.kind == "sum":
			return v + " + " + call("")
		}
		return "1 + " + call("")
	}
	var body func(i int, v string) string
	body = func(i int, v string) string {
		if i == len(p.stages) {
			return end(v)
		}
		s := fmt.Sprintf("s%d", i+1)
		if p.stages[i].kind.kind == "filter" {
			return fmt.Sprintf("(if %s %s then %s else %s)", s, v, body(i+1, v), skip)
		}
		w := fmt.Sprintf("v%d", i+1)
		return fmt.Sprintf("(let %s = %s %s in %s)", w, s, v, body(i+1, w))
	}
	var b strings.Builder
	b.WriteString("module fusion::generated where\n  @[open] import std::list\n\n  total fn " + name)
	for _, q := range params {
		fmt.Fprintf(&b, " (%s : %s)", q.name, q.ty)
	}
	fmt.Fprintf(&b, " : %s\n    = match xs with\n      | Nil => %s\n      | Cons y ys => %s\n", result, nilCase, body(0, "y"))
	return b.String(), params
}

// typeArg is the type a generated loop's type parameter stands for.
func (p *Pipeline) typeArg(name string) (*core.Term, bool) {
	if t, ok := p.types[name]; ok && t != nil {
		return t, true
	}
	var k int
	if _, err := fmt.Sscanf(name, "t%d", &k); err != nil {
		return nil, false
	}
	// t0 is the first stage's input; tk the output of the k-th map.
	if k == 0 {
		t := p.stages[0].types[p.stages[0].kind.in]
		return t, t != nil
	}
	maps := 0
	for _, s := range p.stages {
		if s.kind.kind == "map" {
			maps++
			if maps == k {
				t := s.types[s.kind.out]
				return t, t != nil
			}
		}
	}
	return nil, false
}

// fuser rewrites the pipelines of a module.
type fuser struct {
	v      *domains.View
	purity *purity
	out    *core.ModuleData
	vector bool // which pipelines: std::vector (vector-fuse) or std::list
	fused  []Pipeline
}

// rewrite replaces the pipelines in t, outermost first.
func (f *fuser) rewrite(decl string, t *core.Term) (*core.Term, error) {
	if t == nil || t.IsType() {
		return t, nil
	}
	if p, ok := f.recognise(decl, t); ok && p.vector == f.vector && f.legal(p) {
		return f.fuse(p)
	}
	c := *t
	changed := false
	if len(t.Args) > 0 {
		c.Args = slices.Clone(t.Args)
		for i, a := range t.Args {
			r, err := f.rewrite(decl, a)
			if err != nil {
				return nil, err
			}
			if r != a {
				c.Args[i], changed = r, true
			}
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = slices.Clone(t.Cases)
		for i, k := range t.Cases {
			r, err := f.rewrite(decl, k.Body)
			if err != nil {
				return nil, err
			}
			if r != k.Body {
				nk := *k
				nk.Body = r
				c.Cases[i], changed = &nk, true
			}
		}
	}
	if !changed {
		return t, nil
	}
	return &c, nil
}

// fuse generates the loop of p and returns its call, with the arguments
// rewritten in turn.
func (f *fuser) fuse(p *Pipeline) (*core.Term, error) {
	base := "fused"
	if p.vector {
		base = "vfused"
	}
	name := freshFamily(f.out, base, "Loop")
	names := []string{name}
	if p.vector {
		names = append(names, name+"Loop")
	}
	src, params := p.generate(name)
	gen, err := domains.Generate(src, p.Span, names...)
	if err != nil {
		return nil, fmt.Errorf("fusion: %s: the fused loop of %s: %w", p.Decl, strings.Join(p.Stages, "∘"), err)
	}
	f.out.Decls = append(f.out.Decls, gen...)
	d := gen[0]
	args := []*core.Term{domains.FnRef(&d, p.Span)}
	next := 0
	for _, b := range d.Params {
		if b.Mult == ir.Erased {
			t, ok := p.typeArg(b.Name)
			if !ok {
				return nil, fmt.Errorf("fusion: %s: no type for the loop's parameter %s", p.Decl, b.Name)
			}
			args = append(args, t)
			continue
		}
		a, err := f.rewrite(p.Decl, params[next].arg)
		if err != nil {
			return nil, err
		}
		args = append(args, a)
		next++
	}
	p.Function = name
	f.fused = append(f.fused, *p)
	return &core.Term{Kind: core.KApp, Args: args, Type: p.root.Type, Effect: p.root.Effect, Span: p.root.Span}, nil
}

// freshFamily is a fresh name base, base2, … such that base followed by
// each suffix is fresh too.
func freshFamily(md *core.ModuleData, base string, suffixes ...string) string {
	for k := 1; ; k++ {
		name := base
		if k > 1 {
			name = fmt.Sprintf("%s%d", base, k)
		}
		free := domains.FreshName(md, name) == name
		for _, s := range suffixes {
			free = free && domains.FreshName(md, name+s) == name+s
		}
		if free {
			return name
		}
	}
}

// Fuse rewrites every fusable std::list pipeline (vector: std::vector
// pipeline) of the module's declarations into a call of its generated
// loop. It returns the rewritten module and the pipelines, none when the
// module has nothing to fuse.
func Fuse(v *domains.View, vector bool) (*core.ModuleData, []Pipeline, error) {
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	f := &fuser{v: v, purity: newPurity(v), out: &out, vector: vector}
	n := len(out.Decls)
	for i := range n {
		d := &out.Decls[i]
		if d.Body == nil || strings.Contains(d.Name, "::") {
			continue
		}
		body, err := f.rewrite(d.Name, d.Body)
		if err != nil {
			return nil, nil, err
		}
		out.Decls[i].Body = body
	}
	return &out, f.fused, nil
}
