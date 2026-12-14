package sparse

import (
	"maps"
	"slices"
	"strconv"
	"sync"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Lowered is one matrix sparse-lower compiled to compressed rows.
type Lowered struct {
	Decl   string // the function
	Tensor string // the matrix variable, parameter or global
	Calls  int    // spmv and sget calls now running on the compressed rows
	// Hoisted: the compressed rows are a parameter its callers build, so
	// a recursive loop builds them once.
	Hoisted bool
}

const (
	spmvName   = "std::sparse::spmv"
	sgetName   = "std::sparse::sget"
	toCsrName  = "std::sparse::toCsr"
	csrSpmv    = "std::sparse::csrSpmv"
	csrGetName = "std::sparse::csrGet"
	csrType    = "std::sparse::CsrMatrix"
)

// linking is the std::sparse code the lowering calls, elaborated once from
// the library's source: the lowered module links the declarations it
// lacks, which the kernel re-checks with the rest.
const linking = `module std::sparse::lowering where
  @[open] import std::sparse
  total fn link (t : SparseTensor Coord Csr Int) (x : Array Int) (c : Coord) : Int
    = csrGet (toCsr t) t c + array_len (csrSpmv 1 (toCsr t) x)
`

var linked = sync.OnceValues(func() (*core.ModuleData, error) {
	m, err := core.Elaborate([]byte(linking), hash.Bytes([]byte(linking)))
	if err != nil {
		return nil, err
	}
	md, err := core.DecodeData(m.Data)
	return &md, err
})

// Lower compiles the matrix operations on tensors in the Csr format to
// compressed-row loops ("sparse-lower"). The format tag is a layout
// choice: `spmv` and `sget` compute the same values in every format (the
// reference definitions run every element through sget), so on a Csr
// tensor t the pass builds `toCsr t` once where t is bound — after its
// let, on entry for a parameter or a global — and runs
//
//	spmv rows t x  →  csrSpmv rows m x   (one pass over the stored elements)
//	sget c t       →  csrGet m t c       (a scan of one row)
//
// on it. A parameter a recursive function passes unchanged to itself
// becomes a pair of parameters, the tensor and its compressed rows, which
// its other callers build: a loop builds them once, not per iteration.
func Lower(v *domains.View) (*core.ModuleData, []Lowered, error) {
	if v.Decl(spmvName) == nil && v.Decl(sgetName) == nil {
		return nil, nil, nil
	}
	l := &lowering{v: v}
	if !l.uses() {
		return nil, nil, nil
	}
	lib, err := linked()
	if err != nil {
		return nil, nil, domains.Diagnostic(DiagCode, ir.Span{}, "sparse-lower: the compressed-row library does not elaborate: %v", err)
	}
	l.lib = map[string]*core.Decl{}
	for i := range lib.Decls {
		l.lib[lib.Decls[i].Name] = &lib.Decls[i]
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	l.hoistable(&out)
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Kind != "fn" || d.Body == nil || isStd(d.Name) {
			continue
		}
		l.decl(d)
		if l.err != nil {
			return nil, nil, l.err
		}
	}
	if len(l.report) == 0 {
		return nil, nil, nil
	}
	for i := range lib.Decls {
		if isStd(lib.Decls[i].Name) && v.Decl(lib.Decls[i].Name) == nil {
			out.Decls = append(out.Decls, lib.Decls[i])
		}
	}
	return &out, l.report, nil
}

func isStd(name string) bool { return len(name) > 5 && name[:5] == "std::" }

type lowering struct {
	v      *domains.View
	lib    map[string]*core.Decl
	hoist  map[string][]int // function → its Csr parameters that become pairs
	report []Lowered
	err    error
	fresh  int
}

// csrTensor reports whether t has type `SparseTensor Coord Csr Int`.
func csrTensor(t *core.Term) bool {
	f, ok := matrixType(t)
	return ok && f == "csr"
}

// tensorArg returns the tensor argument of a spmv or sget call.
func (l *lowering) call(t *core.Term) (name string, args map[string]*core.Term, ok bool) {
	head, as := rewrite.Head(t)
	if head != spmvName && head != sgetName || t.Kind != core.KApp {
		return "", nil, false
	}
	d := l.v.Decl(head)
	if d == nil || len(as) != len(d.Params) {
		return "", nil, false
	}
	args = map[string]*core.Term{}
	for i, p := range d.Params {
		args[p.Name] = as[i]
	}
	tensor := args["t"]
	if tensor == nil || tensor.Kind != core.KVar || !csrTensor(tensor.Type) {
		return "", nil, false
	}
	return head, args, true
}

// uses reports whether any call runs on a Csr tensor variable.
func (l *lowering) uses() bool {
	found := false
	for i := range l.v.Data.Decls {
		d := &l.v.Data.Decls[i]
		if d.Kind != "fn" || isStd(d.Name) {
			continue
		}
		rewrite.Walk(d.Body, func(t *core.Term) bool {
			if _, _, ok := l.call(t); ok {
				found = true
			}
			return !found
		})
	}
	return found
}

// hoistable selects the Csr parameters to pass with their compressed rows:
// the function calls itself, every reference to it is a full call from a
// function body, each self call passes the parameter unchanged and every
// other call passes a variable or a global.
func (l *lowering) hoistable(md *core.ModuleData) {
	l.hoist = map[string][]int{}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "fn" || d.Body == nil || isStd(d.Name) {
			continue
		}
		var ps []int
		for j, p := range d.Params {
			if p.Mult != ir.Erased && csrTensor(p.Type) && l.reads(d, p.Name) {
				ps = append(ps, j)
			}
		}
		if len(ps) == 0 {
			continue
		}
		self := false
		ok := true
		for k := range md.Decls {
			c := &md.Decls[k]
			for _, root := range []*core.Term{c.Body, c.Metric} {
				var walk func(t *core.Term, head bool)
				walk = func(t *core.Term, head bool) {
					if t == nil || !ok {
						return
					}
					if t.Kind == core.KVar && t.Name == d.Name && !head {
						ok = false
						return
					}
					isCall := t.Kind == core.KApp && len(t.Args) == len(d.Params)+1 && t.Args[0].Kind == core.KVar && t.Args[0].Name == d.Name
					if isCall {
						for _, j := range ps {
							a := t.Args[j+1]
							switch {
							case c.Name == d.Name:
								self = true
								ok = ok && a.Kind == core.KVar && a.Name == d.Params[j].Name
							default:
								ok = ok && a.Kind == core.KVar
							}
						}
					}
					for i, a := range t.Args {
						walk(a, isCall && i == 0)
					}
					for _, cs := range t.Cases {
						if cs != nil {
							walk(cs.Body, false)
						}
					}
				}
				walk(root, false)
			}
			if c.Kind != "fn" && c.Body != nil && mentions(c.Body, d.Name) {
				ok = false
			}
		}
		if ok && self {
			l.hoist[d.Name] = ps
		}
	}
}

// reads reports whether d runs spmv or sget on its parameter.
func (l *lowering) reads(d *core.Decl, param string) bool {
	found := false
	rewrite.Walk(d.Body, func(t *core.Term) bool {
		if _, args, ok := l.call(t); ok && args["t"].Name == param {
			found = true
		}
		return !found
	})
	return found
}

func mentions(t *core.Term, name string) bool {
	found := false
	rewrite.Walk(t, func(x *core.Term) bool {
		found = found || x.Kind == core.KVar && x.Name == name
		return !found
	})
	return found
}

func (l *lowering) name(base string) string {
	l.fresh++
	return base + "$csr" + strconv.Itoa(l.fresh)
}

// libCall applies a library function to its runtime arguments by
// parameter name; erased parameters receive types (the format).
func (l *lowering) libCall(fn string, ty *core.Term, span ir.Span, named map[string]*core.Term, format *core.Term) *core.Term {
	d := l.lib[fn]
	var args []*core.Term
	for _, p := range d.Params {
		if a, ok := named[p.Name]; ok {
			args = append(args, a)
			continue
		}
		args = append(args, format)
	}
	return rewrite.App(rewrite.Var(fn, nil, span), ty, span, args...)
}

func formatOf(t *core.Term) *core.Term { return t.Args[1] }

func csrTy() *core.Term { return rewrite.Con(csrType) }

// toCsr builds the compressed rows of tensor variable t.
func (l *lowering) toCsr(t *core.Term) *core.Term {
	return l.libCall(toCsrName, csrTy(), t.Span, map[string]*core.Term{"t": t}, formatOf(t.Type))
}

// decl lowers one function: its Csr parameters (hoisted or bound on
// entry), Csr lets and the globals its calls name.
func (l *lowering) decl(d *core.Decl) {
	// scope maps a tensor variable to the variable of its compressed rows.
	scope := map[string]string{}
	var entry []func(*core.Term) *core.Term
	hoisted := l.hoist[d.Name]
	params := slices.Clone(d.Params)
	for _, j := range slices.Backward(hoisted) {
		p := d.Params[j]
		m := p.Name + "$csr"
		scope[p.Name] = m
		params = slices.Insert(params, j+1, &core.Binding{Name: m, Mult: ir.Unrestricted, Type: csrTy(), Span: p.Span})
	}
	for _, p := range d.Params {
		if p.Mult == ir.Erased || !csrTensor(p.Type) || scope[p.Name] != "" {
			continue
		}
		m := l.name(p.Name)
		scope[p.Name] = m
		tensor := rewrite.Var(p.Name, p.Type, p.Span)
		entry = append(entry, func(body *core.Term) *core.Term { return rewrite.Let(m, l.toCsr(tensor), body) })
	}
	counts := map[string]int{}
	globals := map[string]string{}
	passed := false // a call now passes compressed rows
	var conv func(t *core.Term) *core.Term
	conv = func(t *core.Term) *core.Term {
		if t == nil {
			return nil
		}
		if name, args, ok := l.call(t); ok {
			tensor := args["t"]
			m, local := scope[tensor.Name]
			if !local {
				if g := l.v.Decl(tensor.Name); g != nil && g.Kind == "fn" && len(g.Params) == 0 {
					if globals[tensor.Name] == "" {
						globals[tensor.Name] = l.name(tensor.Name)
						gt := rewrite.Var(tensor.Name, tensor.Type, d.Span)
						gm := globals[tensor.Name]
						entry = append(entry, func(body *core.Term) *core.Term { return rewrite.Let(gm, l.toCsr(gt), body) })
					}
					m, local = globals[tensor.Name], true
				}
			}
			if local {
				counts[tensor.Name]++
				mv := rewrite.Var(m, csrTy(), tensor.Span)
				if name == spmvName {
					return l.libCall(csrSpmv, t.Type, t.Span, map[string]*core.Term{"rows": conv(args["rows"]), "m": mv, "x": conv(args["x"])}, formatOf(tensor.Type))
				}
				return l.libCall(csrGetName, t.Type, t.Span, map[string]*core.Term{"m": mv, "t": tensor, "c": conv(args["i"])}, formatOf(tensor.Type))
			}
		}
		n := *t
		if head, as := rewrite.Head(t); t.Kind == core.KApp && l.hoist[head] != nil && len(as) == len(l.v.Decl(head).Params) {
			// A call of a function taking compressed rows: pass them.
			callee := l.v.Decl(head)
			out := []*core.Term{t.Args[0]}
			for j, a := range as {
				out = append(out, conv(a))
				if slices.Contains(l.hoist[head], j) {
					if m, ok := scope[a.Name]; ok && head == d.Name {
						out = append(out, rewrite.Var(m, csrTy(), a.Span))
					} else {
						out = append(out, l.toCsr(rewrite.Var(a.Name, callee.Params[j].Type, a.Span)))
					}
				}
			}
			n.Args = out
			n.Args[0] = rewrite.Var(head, nil, t.Args[0].Span)
			passed = true
			return &n
		}
		if t.Kind == core.KLet && len(t.Binds) == 1 && len(t.Args) == 2 && csrTensor(t.Binds[0].Type) {
			x := t.Binds[0]
			m := l.name(x.Name)
			saved, had := scope[x.Name]
			scope[x.Name] = m
			body := conv(t.Args[1])
			if had {
				scope[x.Name] = saved
			} else {
				delete(scope, x.Name)
			}
			if counts[x.Name] == 0 {
				n.Args = []*core.Term{conv(t.Args[0]), body}
				return &n
			}
			n.Args = []*core.Term{conv(t.Args[0]), rewrite.Let(m, l.toCsr(rewrite.Var(x.Name, x.Type, x.Span)), body)}
			return &n
		}
		if len(t.Args) > 0 {
			n.Args = make([]*core.Term, len(t.Args))
			for i, a := range t.Args {
				n.Args[i] = conv(a)
			}
		}
		if len(t.Cases) > 0 {
			n.Cases = make([]*core.Case, len(t.Cases))
			for i, c := range t.Cases {
				if c != nil {
					nc := *c
					nc.Body = conv(c.Body)
					n.Cases[i] = &nc
				}
			}
		}
		return &n
	}
	body := conv(d.Body)
	for i := len(entry) - 1; i >= 0; i-- {
		body = entry[i](body)
	}
	if len(counts) == 0 && len(hoisted) == 0 && !passed {
		return
	}
	original := d.Params
	d.Body = body
	d.Params = params
	for _, name := range slices.Sorted(maps.Keys(counts)) {
		h := false
		for _, j := range hoisted {
			h = h || original[j].Name == name
		}
		l.report = append(l.report, Lowered{Decl: d.Name, Tensor: name, Calls: counts[name], Hoisted: h})
	}
}
