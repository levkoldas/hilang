package datalayout

import (
	"regexp"
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// Columns is one structure converted to structure-of-arrays.
type Columns struct {
	Structure string
	Type      string   // the generated column structure
	Fields    []string // one Array per field, in declaration order
	Rewrites  int      // array operations rewritten
	// Unpacked are the functions whose `Array S` parameters became one
	// parameter per column, with the columns each one still takes.
	Unpacked map[string][]string
}

// soaPlan is the conversion of one @[layout(soa)] structure.
type soaPlan struct {
	s       *core.Decl
	ctor    string
	fields  []*core.Binding // the structure's fields
	proj    []string        // their projections S.f
	cols    string          // S.Soa
	colCtor string
}

func (p *soaPlan) colType() *core.Term { return rewrite.Con(p.cols) }

// ToSoA converts arrays of every structure declared `@[layout(soa)]` to
// structure-of-arrays ("aos-to-soa"). An `Array S` holds one pointer per
// element to a boxed record; the conversion replaces the type everywhere
// (parameters, results, binders, fields, terms) with the generated
// structure `S.Soa` of one `Array Tᵢ` column per field, and every array
// operation with column operations:
//
//	array_new n e      → one array_new n e.fᵢ per column
//	array_len a        → array_len of one column
//	(array_get a i).fⱼ → array_get aⱼ i            (one column read)
//	array_get a i      → S.mk (array_get a₁ i) … (array_get aₖ i)
//	array_set a i v    → one array_set aᵢ i v.fᵢ per column
//
// The columns are unpacked once, where an array enters scope: a function
// whose every use is a direct call takes one parameter per column
// instead of the `Array S` (its callers pass the columns), a let-bound
// array binds its columns, and a function used as a value unpacks its
// parameter on entry. A column a function only passes on to itself
// unchanged is dropped from its parameters, so a field scan loops over
// exactly the columns it reads, contiguous in memory, with no record and
// no column structure in the loop. The column structure is built only
// where a whole array leaves a function or is stored.
//
// Each column has the array's length, so every column access traps
// exactly where the element access did (the bounds-check variant is
// kept); an in-place update (the array is uniquely owned) updates each
// column in place. Operands are evaluated once and in order (let-bound).
// Only structures without parameters or dependent fields convert; a use
// of `Array S` the kernel does not re-admit after the rewrite rejects it.
func ToSoA(v *domains.View) (*core.ModuleData, []Columns, error) {
	plans := map[string]*soaPlan{}
	var order []string
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		args, ok := d.Attr("layout")
		if !ok || args[0] != "soa" {
			continue
		}
		p, err := planSoA(v, d)
		if err != nil {
			return nil, nil, err
		}
		plans[d.Name] = p
		order = append(order, d.Name)
	}
	if len(plans) == 0 {
		return nil, nil, nil
	}
	c := &soaConv{plans: plans, env: map[string]*colEnv{}, count: map[string]int{}}
	c.flat = c.unpackable(v.Data)
	out := *v.Data
	out.Decls = make([]core.Decl, 0, len(v.Data.Decls)+len(plans)*4)
	for i := range v.Data.Decls {
		d := c.decl(v.Data.Decls[i])
		if c.err != nil {
			return nil, nil, c.err
		}
		out.Decls = append(out.Decls, d)
		if p := plans[d.Name]; p != nil {
			out.Decls = append(out.Decls, p.decls(&v.Data.Decls[i], v)...)
		}
	}
	c.dropPassedColumns(out.Decls)
	var cols []Columns
	for _, name := range order {
		p := plans[name]
		fs := make([]string, len(p.fields))
		for i, f := range p.fields {
			fs[i] = f.Name
		}
		col := Columns{Structure: name, Type: p.cols, Fields: fs, Rewrites: c.count[name], Unpacked: map[string][]string{}}
		for _, d := range out.Decls {
			if f := c.flat[d.Name]; f != nil && slices.Contains(f.split, p) {
				for _, b := range d.Params {
					if c.columnParams[d.Name][b.Name] {
						col.Unpacked[d.Name] = append(col.Unpacked[d.Name], b.Name)
					}
				}
			}
		}
		cols = append(cols, col)
	}
	return &out, cols, nil
}

func planSoA(v *domains.View, d *core.Decl) (*soaPlan, error) {
	if d.Kind != "data" || !slices.Contains(d.Modifiers, "structure") || len(d.Ctors) != 1 {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[layout(soa)] applies to structures", d.Name)
	}
	if len(d.Params) > 0 {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s: a structure with parameters has no fixed column layout", d.Name)
	}
	p := &soaPlan{s: d, ctor: d.Ctors[0].Name, cols: d.Name + ".Soa"}
	p.colCtor = p.cols + ".mk"
	names := map[string]bool{}
	for t := d.Ctors[0].Type; t != nil && t.Kind == core.KPi && len(t.Binds) > 0 && len(t.Args) > 0; t = t.Args[0] {
		b := t.Binds[0]
		if b.Mult == ir.Erased {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: erased field %s has no column", d.Name, b.Name)
		}
		for n := range names {
			if mentionsVar(b.Type, n) {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: field %s depends on field %s; columns are independent", d.Name, b.Name, n)
			}
		}
		names[b.Name] = true
		p.fields = append(p.fields, b)
		proj := d.Name + "." + b.Name
		if v.Decl(proj) == nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: field %s has no projection", d.Name, b.Name)
		}
		p.proj = append(p.proj, proj)
	}
	if len(p.fields) == 0 {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s: a structure without fields has no columns", d.Name)
	}
	for _, n := range []string{p.cols, p.colCtor} {
		if v.Decl(n) != nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the column structure %s is already declared", d.Name, n)
		}
	}
	return p, nil
}

func mentionsVar(t *core.Term, name string) bool {
	found := false
	rewrite.Walk(t, func(x *core.Term) bool {
		found = found || x.Kind == core.KVar && x.Name == name
		for _, b := range x.Binds {
			found = found || mentionsVar(b.Type, name)
		}
		return !found
	})
	return found
}

// decls generates the column structure, its constructor's type and one
// projection per column, in the form the kernel requires of a structure
// (core/structures.go).
func (p *soaPlan) decls(s *core.Decl, v *domains.View) []core.Decl {
	span := s.Span
	colTy := p.colType()
	ctorTy := colTy
	for i := len(p.fields) - 1; i >= 0; i-- {
		f := p.fields[i]
		ctorTy = &core.Term{Kind: core.KPi, Binds: []*core.Binding{{Name: f.Name, Mult: ir.Linear, Type: core.ArrayOf(f.Type), Span: f.Span}},
			Args: []*core.Term{ctorTy}, Type: &core.Term{Kind: core.KType}, Span: span}
	}
	data := core.Decl{Kind: "data", Name: p.cols, Modifiers: []string{"structure"}, Result: s.Result,
		Ctors: []*core.Ctor{{Name: p.colCtor, Type: ctorTy, Span: span}}, Span: span}
	out := []core.Decl{data}
	for i, f := range p.fields {
		orig := v.Decl(p.proj[i])
		col := core.ArrayOf(f.Type)
		self := &core.Binding{Name: "self", Mult: ir.Unrestricted, Type: colTy, Span: span}
		if len(orig.Params) > 0 && orig.Params[len(orig.Params)-1] != nil {
			self.Name = orig.Params[len(orig.Params)-1].Name
		}
		pat := &core.Pattern{Kind: core.PatCtor, Name: p.colCtor, Span: span}
		for _, g := range p.fields {
			pat.Args = append(pat.Args, &core.Pattern{Kind: core.PatVar, Name: g.Name, Span: span})
		}
		body := &core.Term{Kind: core.KMatch, Args: []*core.Term{rewrite.Var(self.Name, colTy, span)},
			Cases: []*core.Case{{Pattern: pat, Body: rewrite.Var(f.Name, col, span), Span: span}}, Type: col, Span: span}
		out = append(out, core.Decl{Kind: "fn", Name: p.cols + "." + f.Name, Modifiers: slices.Clone(orig.Modifiers),
			Params: []*core.Binding{self}, Result: col, Body: body, Span: span})
	}
	return out
}

// colEnv is an array variable in scope as its columns.
type colEnv struct {
	plan  *soaPlan
	cols  []*core.Term // each field's column: a variable, or a projection of whole
	whole *core.Term   // the column structure while it is still usable; nil: rebuild it from cols
	lin   bool         // the columns are linear (consumed exactly once)
	len   int          // the column array_len reads
}

// unpacked is a function whose `Array S` parameters become columns.
type unpacked struct {
	params []*core.Binding
	split  []*soaPlan // per original parameter: its structure, or nil
}

// soaConv rewrites types and array operations.
type soaConv struct {
	plans        map[string]*soaPlan
	flat         map[string]*unpacked
	env          map[string]*colEnv
	columnParams map[string]map[string]bool // function → its column parameters
	count        map[string]int
	fresh        int
	err          error
}

// planOf returns the plan when t is `Array S` of a converted S.
func (c *soaConv) planOf(t *core.Term) *soaPlan {
	if t == nil {
		return nil
	}
	if t.Kind == core.KComputation && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t.Kind == core.KCon && t.Name == "Array" && len(t.Args) == 1 && t.Args[0].Kind == core.KCon && len(t.Args[0].Args) == 0 {
		return c.plans[t.Args[0].Name]
	}
	return nil
}

func (c *soaConv) name() string {
	c.fresh++
	return "soa$" + strconv.Itoa(c.fresh)
}

func (c *soaConv) fail(span ir.Span, format string, args ...any) {
	if c.err == nil {
		c.err = domains.Diagnostic(DiagCode, span, format, args...)
	}
}

// unpackable selects the functions whose `Array S` parameters become
// column parameters: functions with a body whose every reference is a
// call with all its arguments from a function body or termination
// metric (so every caller can pass columns), that are not exported and
// whose contracts do not name the array.
func (c *soaConv) unpackable(md *core.ModuleData) map[string]*unpacked {
	cands := map[string]*unpacked{}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "fn" || d.Body == nil {
			continue
		}
		// A function an outside caller runs keeps its parameter list.
		if d.Exposed() {
			continue
		}
		u := &unpacked{params: d.Params, split: make([]*soaPlan, len(d.Params))}
		split := false
		for j, b := range d.Params {
			if p := c.planOf(b.Type); p != nil {
				if contractsName(d, b.Name) {
					split = false
					break
				}
				u.split[j], split = p, true
			}
		}
		if split {
			cands[d.Name] = u
		}
	}
	var refs func(t *core.Term, called bool)
	refs = func(t *core.Term, called bool) {
		if t == nil {
			return
		}
		if t.Kind == core.KVar && cands[t.Name] != nil && !called {
			delete(cands, t.Name)
		}
		head := -1
		if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
			if u := cands[t.Args[0].Name]; u != nil && len(t.Args)-1 == len(u.params) {
				head = 0
			}
		}
		for i, a := range t.Args {
			refs(a, i == head)
		}
		for _, k := range t.Cases {
			if k != nil {
				refs(k.Body, false)
			}
		}
		for _, b := range t.Binds {
			if b != nil {
				refs(b.Type, false)
			}
		}
		refs(t.Type, false)
	}
	everywhere := func(d *core.Decl) {
		refs(d.Body, false)
		refs(d.Metric, false)
		refs(d.Result, false)
		for _, b := range d.Params {
			if b != nil {
				refs(b.Type, false)
			}
		}
		for _, k := range d.Contracts {
			if k != nil {
				refs(k.Term, false)
			}
		}
		for _, k := range d.Clauses {
			if k != nil {
				refs(k.Body, false)
			}
		}
	}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "fn" {
			// A theorem or law states facts about the function's
			// original parameters: it keeps them.
			for name := range cands {
				if declMentions(d, name) {
					delete(cands, name)
				}
			}
			continue
		}
		everywhere(d)
	}
	return cands
}

// declMentions reports whether a non-function declaration refers to name
// anywhere, its proof text included.
func declMentions(d *core.Decl, name string) bool {
	word := regexp.MustCompile(`(^|[^\p{L}\p{N}_.'·])` + regexp.QuoteMeta(name) + `($|[^\p{L}\p{N}_'·])`)
	found := false
	visit := func(t *core.Term) {
		found = found || t != nil && mentionsVar(t, name)
	}
	visit(d.Body)
	visit(d.Result)
	visit(d.LawLHS)
	visit(d.LawRHS)
	for _, b := range d.Params {
		if b != nil {
			visit(b.Type)
		}
	}
	for _, k := range d.Contracts {
		if k != nil {
			visit(k.Term)
			found = found || word.MatchString(k.Text)
		}
	}
	for _, k := range d.Clauses {
		if k != nil {
			visit(k.Body)
		}
	}
	var proof func(p *core.Proof)
	proof = func(p *core.Proof) {
		if p == nil || found {
			return
		}
		found = word.MatchString(p.Goal) || word.MatchString(p.Tactic) || word.MatchString(p.Formula)
		for _, a := range p.Args {
			proof(a)
		}
	}
	proof(d.Proof)
	return found
}

// contractsName reports whether a contract of d mentions the parameter
// (the termination metric is converted with the body).
func contractsName(d *core.Decl, param string) bool {
	word := regexp.MustCompile(`(^|[^\p{L}\p{N}_.'·])` + regexp.QuoteMeta(param) + `($|[^\p{L}\p{N}_'·])`)
	for _, k := range d.Contracts {
		if k != nil && k.Kind != "decreases" && (mentionsVar(k.Term, param) || word.MatchString(k.Text)) {
			return true
		}
	}
	return false
}

// decl converts one declaration.
func (c *soaConv) decl(d core.Decl) core.Decl {
	c.env = map[string]*colEnv{}
	if d.Kind != "fn" || d.Body == nil {
		// Types only (a structure field, an operation, a theorem): the
		// array becomes the column structure.
		d.Params = c.binds(d.Params)
		d.Result = c.conv(d.Result)
		for j, ct := range d.Ctors {
			if ct != nil {
				nc := *ct
				nc.Type = c.conv(ct.Type)
				d.Ctors = slices.Clone(d.Ctors)
				d.Ctors[j] = &nc
			}
		}
		if len(d.Ops) > 0 {
			ops := make([]*core.Op, len(d.Ops))
			for j, op := range d.Ops {
				no := *op
				no.Type = c.conv(op.Type)
				ops[j] = &no
			}
			d.Ops = ops
		}
		d.Clauses = c.clauses(d.Clauses)
		d.Body = c.conv(d.Body)
		d.Metric = c.conv(d.Metric)
		return d
	}
	u := c.flat[d.Name]
	var params []*core.Binding
	var entry []func(*core.Term) *core.Term // unpacking of linear parameters, outermost first
	bodyEnv := map[string]*colEnv{}
	for j, b := range d.Params {
		p := c.planOf(b.Type)
		if p == nil {
			nb := *b
			nb.Type = c.conv(b.Type)
			params = append(params, &nb)
			continue
		}
		e := &colEnv{plan: p, lin: b.Mult == ir.Linear, len: lenColumn(d.Body, b.Name, p)}
		switch {
		case u != nil && u.split[j] != nil:
			if c.columnParams == nil {
				c.columnParams = map[string]map[string]bool{}
			}
			if c.columnParams[d.Name] == nil {
				c.columnParams[d.Name] = map[string]bool{}
			}
			for _, f := range p.fields {
				n := b.Name + "$" + f.Name
				params = append(params, &core.Binding{Name: n, Mult: b.Mult, Type: core.ArrayOf(f.Type), Span: b.Span})
				e.cols = append(e.cols, rewrite.Var(n, core.ArrayOf(f.Type), b.Span))
				c.columnParams[d.Name][n] = true
			}
			c.env[b.Name] = e
			bodyEnv[b.Name] = e
		default:
			nb := *b
			nb.Type = p.colType()
			params = append(params, &nb)
			whole := rewrite.Var(b.Name, p.colType(), b.Span)
			// Contracts and the metric read the columns through the
			// projections.
			proj := &colEnv{plan: p, whole: whole, len: e.len}
			for k := range p.fields {
				proj.cols = append(proj.cols, p.column(whole, k, b.Span))
			}
			c.env[b.Name] = proj
			if !e.lin {
				bodyEnv[b.Name] = proj
				continue
			}
			// A linear array is matched once on entry.
			names := make([]string, len(p.fields))
			for k, f := range p.fields {
				names[k] = c.name()
				e.cols = append(e.cols, rewrite.Var(names[k], core.ArrayOf(f.Type), b.Span))
			}
			bodyEnv[b.Name] = e
			entry = append(entry, func(body *core.Term) *core.Term { return p.unpack(whole, names, body) })
		}
	}
	d.Params = params
	d.Result = c.conv(d.Result)
	d.Metric = c.conv(d.Metric)
	if len(d.Contracts) > 0 {
		cs := make([]*core.Contract, len(d.Contracts))
		for j, k := range d.Contracts {
			nk := *k
			nk.Term = c.conv(k.Term)
			cs[j] = &nk
		}
		d.Contracts = cs
	}
	c.env = bodyEnv
	body := c.conv(d.Body)
	for j := len(entry) - 1; j >= 0; j-- {
		body = entry[j](body)
	}
	d.Body = body
	d.Clauses = c.clauses(d.Clauses)
	return d
}

func (c *soaConv) clauses(cs []*core.Clause) []*core.Clause {
	if len(cs) == 0 {
		return cs
	}
	out := make([]*core.Clause, len(cs))
	for i, k := range cs {
		nk := *k
		var names []string
		for _, p := range k.Patterns {
			names = patternNames(p, names)
		}
		restore := c.hide(names)
		nk.Body = c.conv(k.Body)
		restore()
		out[i] = &nk
	}
	return out
}

// lenColumn picks the column array_len reads for array variable a: the
// first column the scope reads, so a scan of one field touches only that
// column. Every column has the array's length.
func lenColumn(body *core.Term, a string, p *soaPlan) int {
	col := -1
	rewrite.Walk(body, func(t *core.Term) bool {
		if col >= 0 {
			return false
		}
		head, args := rewrite.Head(t)
		if j := slices.Index(p.proj, head); j >= 0 && len(args) == 1 {
			if name, gargs, ok := core.ArrayCall(args[0]); ok && isGet(name) && len(gargs) == 2 && gargs[0].Kind == core.KVar && gargs[0].Name == a {
				col = j
			}
		}
		return true
	})
	return max(col, 0)
}

func isGet(name string) bool {
	return name == "array_get" || name == core.ArrayGetUnchecked || name == core.ArrayGetLast || name == core.ArrayGetLastUnchecked
}

func isSet(name string) bool {
	return name == "array_set" || name == core.ArraySetUnchecked || name == core.ArraySetInPlace || name == core.ArraySetInPlaceUnchecked
}

// column projects field i of a column value.
func (p *soaPlan) column(a *core.Term, i int, span ir.Span) *core.Term {
	col := core.ArrayOf(p.fields[i].Type)
	return rewrite.App(rewrite.Var(p.cols+"."+p.fields[i].Name, nil, span), col, span, a)
}

// field projects field i of a record value.
func (p *soaPlan) field(s *core.Term, i int, span ir.Span) *core.Term {
	return rewrite.App(rewrite.Var(p.proj[i], nil, span), p.fields[i].Type, span, s)
}

// build is the column structure of cols.
func (p *soaPlan) build(cols []*core.Term, span ir.Span) *core.Term {
	return rewrite.App(rewrite.Var(p.colCtor, nil, span), p.colType(), span, cols...)
}

// unpack matches the column structure a once, binding its columns to
// names in body.
func (p *soaPlan) unpack(a *core.Term, names []string, body *core.Term) *core.Term {
	span := a.Span
	pat := &core.Pattern{Kind: core.PatCtor, Name: p.colCtor, Span: span}
	for _, n := range names {
		pat.Args = append(pat.Args, &core.Pattern{Kind: core.PatVar, Name: n, Span: span})
	}
	return &core.Term{Kind: core.KMatch, Args: []*core.Term{a}, Cases: []*core.Case{{Pattern: pat, Body: body, Span: span}},
		Type: body.Type, Effect: body.Effect, Span: span}
}

// prelude is the bindings a rewritten operation evaluates first, in
// order.
type prelude struct {
	wraps []func(*core.Term) *core.Term
}

func (pre *prelude) wrap(body *core.Term) *core.Term {
	for i := len(pre.wraps) - 1; i >= 0; i-- {
		body = pre.wraps[i](body)
	}
	return body
}

func atomic(t *core.Term) bool {
	return t.Kind == core.KVar || t.Kind == core.KLit || t.Kind == core.KUnit
}

// bind evaluates t into a fresh variable of multiplicity m, unless it is
// atomic.
func (c *soaConv) bind(pre *prelude, t *core.Term, m ir.Mult) *core.Term {
	if atomic(t) {
		return t
	}
	n := c.name()
	pre.wraps = append(pre.wraps, func(body *core.Term) *core.Term {
		l := rewrite.Let(n, t, body)
		l.Binds[0].Mult = m
		return l
	})
	return rewrite.Var(n, t.Type, t.Span)
}

func linMult(lin bool) ir.Mult {
	if lin {
		return ir.Linear
	}
	return ir.Unrestricted
}

// hide removes names from the column scope while a binder shadows them.
func (c *soaConv) hide(names []string) (restore func()) {
	saved := map[string]*colEnv{}
	for _, n := range names {
		if e, ok := c.env[n]; ok {
			saved[n] = e
			delete(c.env, n)
		}
	}
	return func() {
		for n, e := range saved {
			c.env[n] = e
		}
	}
}

func patternNames(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, a := range p.Args {
		out = patternNames(a, out)
	}
	return out
}

func (c *soaConv) binds(bs []*core.Binding) []*core.Binding {
	if len(bs) == 0 {
		return bs
	}
	out := make([]*core.Binding, len(bs))
	for i, b := range bs {
		if b != nil {
			nb := *b
			nb.Type = c.conv(b.Type)
			out[i] = &nb
		}
	}
	return out
}

// conv rewrites a term in value position.
func (c *soaConv) conv(t *core.Term) *core.Term {
	if t == nil {
		return nil
	}
	if p := c.planOf(t); p != nil && t.Kind == core.KCon {
		ty := p.colType()
		ty.Span = t.Span
		return ty
	}
	switch t.Kind {
	case core.KVar:
		if e := c.env[t.Name]; e != nil {
			return c.whole(e, t.Span)
		}
	case core.KLet:
		if len(t.Binds) == 1 && len(t.Args) == 2 {
			if p := c.planOf(t.Binds[0].Type); p != nil {
				return c.letColumns(t, p)
			}
		}
	case core.KApp:
		if r := c.projectGet(t); r != nil {
			return r
		}
		if name, args, ok := core.ArrayCall(t); ok {
			if r := c.arrayOp(t, name, args); r != nil {
				return r
			}
		}
		if head, args := rewrite.Head(t); c.flat[head] != nil && len(args) == len(c.flat[head].params) {
			return c.call(t, head, args)
		}
	}
	n := *t
	n.Type = c.conv(t.Type)
	n.Binds = c.binds(t.Binds)
	var names []string
	for _, b := range t.Binds {
		if b != nil {
			names = append(names, b.Name)
		}
	}
	if len(t.Args) > 0 {
		n.Args = make([]*core.Term, len(t.Args))
		restore := func() {}
		for i, a := range t.Args {
			// A let's value is outside its binder; every other binder
			// scopes all of the term's arguments.
			if i == 0 && t.Kind == core.KLet {
				n.Args[i] = c.conv(a)
				continue
			}
			if i == 0 || t.Kind == core.KLet && i == 1 {
				restore = c.hide(names)
			}
			n.Args[i] = c.conv(a)
		}
		restore()
	}
	if len(t.Cases) > 0 {
		n.Cases = make([]*core.Case, len(t.Cases))
		for i, k := range t.Cases {
			if k == nil {
				continue
			}
			nk := *k
			restore := c.hide(patternNames(k.Pattern, nil))
			nk.Body = c.conv(k.Body)
			restore()
			n.Cases[i] = &nk
		}
	}
	return &n
}

// whole is an array variable in value position: the column structure.
func (c *soaConv) whole(e *colEnv, span ir.Span) *core.Term {
	if e.whole != nil {
		w := *e.whole
		w.Span = span
		return &w
	}
	return e.plan.build(c.copies(e.cols, span), span)
}

func (c *soaConv) copies(cols []*core.Term, span ir.Span) []*core.Term {
	out := make([]*core.Term, len(cols))
	for i, x := range cols {
		y := *x
		if y.Kind == core.KVar {
			y.Span = span
		}
		out[i] = &y
	}
	return out
}

// columns gives the column expressions of an `Array S` term, evaluated
// in column order after pre, and whether they are linear.
func (c *soaConv) columns(t *core.Term, p *soaPlan, pre *prelude) ([]*core.Term, bool) {
	if t.Kind == core.KVar {
		if e := c.env[t.Name]; e != nil && e.plan == p {
			return c.copies(e.cols, t.Span), e.lin
		}
	}
	span := t.Span
	if name, args, ok := core.ArrayCall(t); ok {
		switch {
		case isSet(name) && len(args) == 3 && c.planOf(args[0].Type) == p:
			c.count[p.s.Name]++
			a, lin := c.columns(args[0], p, pre)
			if args[0].Kind != core.KVar && (!atomic(args[1]) || !simpleRecord(args[2], p)) {
				// The array is evaluated before the index and the value.
				for k := range a {
					a[k] = c.bind(pre, a[k], linMult(lin))
				}
			}
			i := c.bind(pre, c.conv(args[1]), ir.Unrestricted)
			vs := c.fields(args[2], p, pre)
			out := make([]*core.Term, len(p.fields))
			for k, f := range p.fields {
				out[k] = arrayBuiltin(name, core.ArrayOf(f.Type), f.Type, span, a[k], i, vs[k])
			}
			return out, lin
		case name == "array_new" && len(args) == 2 && c.planOf(t.Type) == p:
			c.count[p.s.Name]++
			n := c.bind(pre, c.conv(args[0]), ir.Unrestricted)
			vs := c.fields(args[1], p, pre)
			out := make([]*core.Term, len(p.fields))
			for k, f := range p.fields {
				out[k] = arrayBuiltin("array_new", core.ArrayOf(f.Type), f.Type, span, n, vs[k])
			}
			return out, false
		}
	}
	// Any other array (a call's result, a conditional): matched once.
	v := c.conv(t)
	names := make([]string, len(p.fields))
	out := make([]*core.Term, len(p.fields))
	for k, f := range p.fields {
		names[k] = c.name()
		out[k] = rewrite.Var(names[k], core.ArrayOf(f.Type), span)
	}
	pre.wraps = append(pre.wraps, func(body *core.Term) *core.Term { return p.unpack(v, names, body) })
	return out, false
}

// simpleRecord reports whether a record operand reads no state: an
// atomic value or a constructor of atomic fields.
func simpleRecord(v *core.Term, p *soaPlan) bool {
	if atomic(v) {
		return true
	}
	head, args := rewrite.Head(v)
	return head == p.ctor && v.Kind == core.KApp && !slices.ContainsFunc(args, func(a *core.Term) bool { return !atomic(a) })
}

// fields gives the field values of a record operand: the arguments of a
// constructor application (each evaluated once, in order), else the
// projections of the let-bound record.
func (c *soaConv) fields(v *core.Term, p *soaPlan, pre *prelude) []*core.Term {
	if head, args := rewrite.Head(v); head == p.ctor && v.Kind == core.KApp && len(args) == len(p.fields) {
		vs := make([]*core.Term, len(args))
		for i, a := range args {
			vs[i] = c.bind(pre, c.conv(a), ir.Unrestricted)
		}
		return vs
	}
	r := c.bind(pre, c.conv(v), ir.Unrestricted)
	vs := make([]*core.Term, len(p.fields))
	for i := range p.fields {
		vs[i] = p.field(r, i, v.Span)
	}
	return vs
}

// letColumns binds the columns of a let-bound array instead of the array.
func (c *soaConv) letColumns(t *core.Term, p *soaPlan) *core.Term {
	x := t.Binds[0]
	pre := &prelude{}
	cols, lin := c.columns(t.Args[0], p, pre)
	for k := range cols {
		cols[k] = c.bind(pre, cols[k], linMult(lin))
	}
	restore := c.hide([]string{x.Name})
	c.env[x.Name] = &colEnv{plan: p, cols: cols, lin: lin, len: lenColumn(t.Args[1], x.Name, p)}
	body := c.conv(t.Args[1])
	delete(c.env, x.Name)
	restore()
	return pre.wrap(body)
}

// projectGet rewrites S.fⱼ (array_get a i) to a single column read.
func (c *soaConv) projectGet(t *core.Term) *core.Term {
	head, args := rewrite.Head(t)
	if len(args) != 1 {
		return nil
	}
	for _, p := range c.plans {
		j := slices.Index(p.proj, head)
		if j < 0 {
			continue
		}
		name, gargs, ok := core.ArrayCall(args[0])
		if !ok || !isGet(name) || len(gargs) != 2 || c.planOf(gargs[0].Type) != p {
			return nil
		}
		c.count[p.s.Name]++
		pre := &prelude{}
		a, lin := c.columns(gargs[0], p, pre)
		if !atomic(gargs[1]) && gargs[0].Kind != core.KVar {
			for k := range a {
				a[k] = c.bind(pre, a[k], linMult(lin))
			}
		}
		i := c.bind(pre, c.conv(gargs[1]), ir.Unrestricted)
		if name == core.ArrayGetLast || name == core.ArrayGetLastUnchecked {
			if !lin {
				if name == core.ArrayGetLastUnchecked {
					name = core.ArrayGetUnchecked
				} else {
					name = "array_get" // a shared column is not released
				}
			}
			// The read releases its column; the array's other columns
			// are released here.
			for k := range a {
				if k != j && lin {
					c.drop(pre, a[k])
				}
			}
		}
		return pre.wrap(arrayBuiltin(name, p.fields[j].Type, p.fields[j].Type, t.Span, a[j], i))
	}
	return nil
}

// drop releases a linear column.
func (c *soaConv) drop(pre *prelude, col *core.Term) {
	n := c.name()
	pre.wraps = append(pre.wraps, func(body *core.Term) *core.Term {
		d := &core.Term{Kind: core.KDrop, Args: []*core.Term{col}, Type: rewrite.Con("Unit"), Span: col.Span}
		return rewrite.Let(n, d, body)
	})
}

// arrayOp rewrites an array operation on a converted array in value
// position; nil leaves other arrays alone.
func (c *soaConv) arrayOp(t *core.Term, name string, args []*core.Term) *core.Term {
	span := t.Span
	switch {
	case name == "array_new" || isSet(name):
		p := c.planOf(t.Type)
		if p == nil {
			return nil
		}
		pre := &prelude{}
		cols, _ := c.columns(t, p, pre)
		return pre.wrap(p.build(cols, span))
	case name == "array_len" && len(args) == 1:
		p := c.planOf(args[0].Type)
		if p == nil {
			return nil
		}
		c.count[p.s.Name]++
		col := 0
		if args[0].Kind == core.KVar && c.env[args[0].Name] != nil {
			col = c.env[args[0].Name].len
		}
		pre := &prelude{}
		cols, lin := c.columns(args[0], p, pre)
		if args[0].Kind != core.KVar {
			// The other columns' evaluation stays.
			for k := range cols {
				if k != col {
					cols[k] = c.bind(pre, cols[k], linMult(lin))
				}
			}
		}
		return pre.wrap(arrayBuiltin("array_len", t.Type, p.fields[col].Type, span, cols[col]))
	case isGet(name) && len(args) == 2:
		p := c.planOf(args[0].Type)
		if p == nil {
			return nil
		}
		c.count[p.s.Name]++
		pre := &prelude{}
		a, lin := c.columns(args[0], p, pre)
		if !atomic(args[1]) && args[0].Kind != core.KVar {
			for k := range a {
				a[k] = c.bind(pre, a[k], linMult(lin))
			}
		}
		i := c.bind(pre, c.conv(args[1]), ir.Unrestricted)
		get := name
		if (get == core.ArrayGetLast || get == core.ArrayGetLastUnchecked) && !lin {
			if get == core.ArrayGetLastUnchecked {
				get = core.ArrayGetUnchecked
			} else {
				get = "array_get"
			}
		}
		fs := make([]*core.Term, len(p.fields))
		for k, f := range p.fields {
			fs[k] = arrayBuiltin(get, f.Type, f.Type, span, a[k], i)
		}
		return pre.wrap(rewrite.App(rewrite.Var(p.ctor, nil, span), rewrite.Con(p.s.Name), span, fs...))
	}
	if p := c.planOf(t.Type); p != nil {
		c.fail(span, "%s on Array %s has no column form", name, p.s.Name)
	}
	return nil
}

// call passes the columns of each array argument to an unpacked
// function. Arguments are evaluated in order: when an array argument
// needs bindings, the arguments before it are bound first.
func (c *soaConv) call(t *core.Term, fn string, args []*core.Term) *core.Term {
	u := c.flat[fn]
	pre := &prelude{}
	out := []*core.Term{rewrite.Var(fn, nil, t.Args[0].Span)}
	type arg struct{ at, param int }
	var pending []arg
	for j, a := range args {
		p := u.split[j]
		if p == nil {
			out = append(out, c.conv(a))
			pending = append(pending, arg{len(out) - 1, j})
			continue
		}
		tmp := &prelude{}
		cols, _ := c.columns(a, p, tmp)
		if len(tmp.wraps) > 0 {
			for _, x := range pending {
				out[x.at] = c.bind(pre, out[x.at], u.params[x.param].Mult)
			}
			pending = nil
			pre.wraps = append(pre.wraps, tmp.wraps...)
		}
		out = append(out, cols...)
	}
	return pre.wrap(&core.Term{Kind: core.KApp, Args: out, Type: c.conv(t.Type), Effect: t.Effect, Grade: t.Grade, Span: t.Span})
}

// dropPassedColumns removes the column parameters an unpacked function
// only passes on to itself in the same position, unless the parameter is
// linear (it must be consumed) or a caller passes an expression there
// (its evaluation stays). Repeated until nothing changes, so a column
// that becomes unused once a callee drops it goes too.
func (c *soaConv) dropPassedColumns(decls []core.Decl) {
	byName := map[string]int{}
	for i := range decls {
		byName[decls[i].Name] = i
	}
	for changed := true; changed; {
		changed = false
		for name, set := range c.columnParams {
			i, ok := byName[name]
			if !ok {
				continue
			}
			d := &decls[i]
			for j := 0; j < len(d.Params); j++ {
				b := d.Params[j]
				if !set[b.Name] || b.Mult == ir.Linear || !passedOnly(d, j, b.Name) || !atomicAtCalls(decls, name, j, len(d.Params)) {
					continue
				}
				d.Params = slices.Delete(slices.Clone(d.Params), j, j+1)
				for k := range decls {
					removeArg(&decls[k], name, j, len(d.Params)+1)
				}
				changed = true
				j--
			}
		}
	}
}

// passedOnly reports whether every use of the parameter in d is the
// same argument position j of a call of d itself.
func passedOnly(d *core.Decl, j int, param string) bool {
	ok := true
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil || !ok {
			return
		}
		if t.Kind == core.KVar && t.Name == param {
			ok = false
			return
		}
		args := t.Args
		if t.Kind == core.KApp && len(t.Args) == len(d.Params)+1 && t.Args[0].Kind == core.KVar && t.Args[0].Name == d.Name {
			if a := t.Args[j+1]; a.Kind == core.KVar && a.Name == param {
				args = slices.Delete(slices.Clone(t.Args), j+1, j+2)
			}
		}
		for _, a := range args {
			walk(a)
		}
		for _, k := range t.Cases {
			if k != nil {
				walk(k.Body)
			}
		}
		for _, b := range t.Binds {
			if b != nil {
				walk(b.Type)
			}
		}
	}
	walk(d.Body)
	walk(d.Metric)
	walk(d.Result)
	for _, b := range d.Params {
		walk(b.Type)
	}
	for _, k := range d.Contracts {
		walk(k.Term)
	}
	return ok
}

// atomicAtCalls reports whether every call of fn passes a variable or a
// literal at position j.
func atomicAtCalls(decls []core.Decl, fn string, j, arity int) bool {
	ok := true
	for i := range decls {
		for _, t := range []*core.Term{decls[i].Body, decls[i].Metric} {
			rewrite.Walk(t, func(x *core.Term) bool {
				if x.Kind == core.KApp && len(x.Args) == arity+1 && x.Args[0].Kind == core.KVar && x.Args[0].Name == fn && !atomic(x.Args[j+1]) {
					ok = false
				}
				return ok
			})
		}
	}
	return ok
}

// removeArg deletes argument j of every call of fn (of the old arity) in d.
func removeArg(d *core.Decl, fn string, j, arity int) {
	var f rewrite.Func
	f = func(t *core.Term) (*core.Term, bool) {
		if t.Kind == core.KApp && len(t.Args) == arity+1 && t.Args[0].Kind == core.KVar && t.Args[0].Name == fn {
			n := *t
			n.Args = slices.Delete(slices.Clone(t.Args), j+1, j+2)
			for i := range n.Args {
				n.Args[i] = rewrite.Term(n.Args[i], f)
			}
			return &n, true
		}
		return nil, false
	}
	d.Body = rewrite.Term(d.Body, f)
	d.Metric = rewrite.Term(d.Metric, f)
}

// arrayBuiltin applies an array builtin to its erased element type and
// runtime arguments, as the elaborator writes it.
func arrayBuiltin(name string, ty, elem *core.Term, span ir.Span, args ...*core.Term) *core.Term {
	return rewrite.App(rewrite.Var(name, nil, span), ty, span, append([]*core.Term{elem}, args...)...)
}
