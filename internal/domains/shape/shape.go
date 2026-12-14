// Package shape implements the array and data-placement passes of §19.7:
// shape inference for matrices by unification of symbolic dimensions
// (union–find, Tarjan 1975) over the program's own matrix code,
// specialization of the rank-polymorphic reduction std::shape.reduceAxis
// to the loop nest of a known axis, logical region partitioning with
// disjointness and completeness proofs (Legion-style), and locality
// inference placing each datum on the locale that accesses it most.
//
// Matrix shapes are read from CORE: `matrix_new r c` gives the shape
// (r, c), where a dimension is an Int literal, a closed constant, an Int
// parameter of the function (a symbol) or unknown; matrix_mul, matrix_add,
// matrix_sub, matrix_scale, matrix_transpose, matrix_set and the std::shape
// reductions propagate shapes, and constant indices of matrix_get and
// matrix_set are checked against constant dimensions.
//
// Regions and accesses are the operations of the std::shape effect
// Regions: partition, use and access, with typed Partition, RegionUse and
// Access values.
package shape

import (
	"fmt"
	"slices"
	"sort"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the shape passes.
const DiagCode = "domain-shape"

// The std::shape reductions.
const (
	SumCols    = "std::shape::sumCols"
	SumRows    = "std::shape::sumRows"
	ReduceAxis = "std::shape::reduceAxis"
)

// Piece is a half-open range of a region.
type Piece struct{ Lo, Hi int64 }

// Partition is a region split into pieces.
type Partition struct {
	Name   string
	Size   int64
	Pieces []Piece
	Span   ir.Span
}

// Use is a task's use of one piece of a partition.
type Use struct {
	Task, Space string
	Piece       int64
	Write       bool // read-write or reduce
	Span        ir.Span
}

// Access is a profiled access of a task, on its locale, to a datum.
type Access struct {
	Task, Locale, Datum string
	Count               int64
	Span                ir.Span
}

// Program is one declaration's region and access operations.
type Program struct {
	Decl       string
	Partitions []Partition
	Uses       []Use
	Accesses   []Access
}

// Extract reads the Regions operations of every declaration.
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Traces {
		g := Program{Decl: t.Decl}
		for _, ev := range t.Events {
			if len(ev.Values) != 1 {
				continue
			}
			x := ev.Values[0]
			switch ev.Op {
			case "partition":
				p := Partition{Span: x.Span}
				var err error
				if p.Name, err = r.StrField(x, "name", ev.Span); err != nil {
					return nil, err
				}
				if p.Size, err = r.IntField(x, "size", ev.Span); err != nil {
					return nil, err
				}
				pv, err := r.Field(x, "pieces", ev.Span)
				if err != nil {
					return nil, err
				}
				pieces, err := r.List(pv, ev.Span, "pieces")
				if err != nil {
					return nil, err
				}
				for _, pc := range pieces {
					lo, err := r.IntField(pc, "lo", ev.Span)
					if err != nil {
						return nil, err
					}
					hi, err := r.IntField(pc, "hi", ev.Span)
					if err != nil {
						return nil, err
					}
					p.Pieces = append(p.Pieces, Piece{lo, hi})
				}
				g.Partitions = append(g.Partitions, p)
			case "use":
				u := Use{Span: x.Span}
				var err error
				if u.Task, err = r.StrField(x, "task", ev.Span); err != nil {
					return nil, err
				}
				if u.Space, err = r.StrField(x, "space", ev.Span); err != nil {
					return nil, err
				}
				if u.Piece, err = r.IntField(x, "piece", ev.Span); err != nil {
					return nil, err
				}
				pr, err := r.Field(x, "privilege", ev.Span)
				if err != nil {
					return nil, err
				}
				u.Write = typed.Ctor(pr) != "ReadOnly"
				g.Uses = append(g.Uses, u)
			case "access":
				a := Access{Span: x.Span}
				var err error
				if a.Task, err = r.StrField(x, "task", ev.Span); err != nil {
					return nil, err
				}
				if a.Locale, err = r.StrField(x, "locale", ev.Span); err != nil {
					return nil, err
				}
				if a.Datum, err = r.StrField(x, "datum", ev.Span); err != nil {
					return nil, err
				}
				if a.Count, err = r.IntField(x, "count", ev.Span); err != nil {
					return nil, err
				}
				g.Accesses = append(g.Accesses, a)
			}
		}
		if len(g.Partitions)+len(g.Uses)+len(g.Accesses) > 0 {
			out = append(out, g)
		}
	}
	return out, nil
}

// SplitRegions proves each partition disjoint and complete ("logical-
// region-split") by sorting its pieces and checking they tile [0, size),
// and computes the region task graph: tasks writing different pieces run
// in parallel, two tasks using the same piece with a write serialize.
func (g Program) SplitRegions() (map[string][][2]string, error) {
	byName := map[string]Partition{}
	for _, p := range g.Partitions {
		if _, dup := byName[p.Name]; dup {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: partition %s is declared twice", g.Decl, p.Name)
		}
		byName[p.Name] = p
		s := slices.Clone(p.Pieces)
		sort.Slice(s, func(i, j int) bool { return s[i].Lo < s[j].Lo })
		var at int64
		for _, pc := range s {
			if pc.Lo != at || pc.Hi <= pc.Lo {
				return nil, domains.Diagnostic(DiagCode, p.Span, "%s: partition %s is not a disjoint tiling at %d", g.Decl, p.Name, at)
			}
			at = pc.Hi
		}
		if at != p.Size {
			return nil, domains.Diagnostic(DiagCode, p.Span, "%s: partition %s covers [0,%d) of %d", g.Decl, p.Name, at, p.Size)
		}
	}
	deps := map[string][][2]string{}
	for i, a := range g.Uses {
		p, ok := byName[a.Space]
		if !ok {
			return nil, domains.Diagnostic(DiagCode, a.Span, "%s: task %s uses undeclared partition %s", g.Decl, a.Task, a.Space)
		}
		if a.Piece < 0 || a.Piece >= int64(len(p.Pieces)) {
			return nil, domains.Diagnostic(DiagCode, a.Span, "%s: task %s uses piece %d of %s, which has %d pieces", g.Decl, a.Task, a.Piece, a.Space, len(p.Pieces))
		}
		for _, b := range g.Uses[i+1:] {
			if a.Task != b.Task && a.Space == b.Space && a.Piece == b.Piece && (a.Write || b.Write) {
				deps[a.Space] = append(deps[a.Space], [2]string{a.Task, b.Task})
			}
		}
	}
	return deps, nil
}

// Locality places each datum on the locale with the most accesses
// ("locality-infer"); data placement decisions are independent, so the
// per-datum argmax maximizes total local accesses exactly. The grade is
// local / total accesses in ‰. A task runs on one locale.
func (g Program) Locality() (map[string]string, int64, error) {
	runs := map[string]string{}
	byDatum := map[string]map[string]int64{}
	var total int64
	for _, a := range g.Accesses {
		if loc, ok := runs[a.Task]; ok && loc != a.Locale {
			return nil, 0, domains.Diagnostic(DiagCode, a.Span, "%s: task %s runs on %s but records an access from %s", g.Decl, a.Task, loc, a.Locale)
		}
		runs[a.Task] = a.Locale
		if byDatum[a.Datum] == nil {
			byDatum[a.Datum] = map[string]int64{}
		}
		byDatum[a.Datum][a.Locale] += a.Count
		total += a.Count
	}
	place := map[string]string{}
	var local int64
	for d, m := range byDatum {
		best, bc := "", int64(-1)
		for _, l := range slices.Sorted(mapKeys(m)) {
			if m[l] > bc {
				best, bc = l, m[l]
			}
		}
		place[d] = best
		local += bc
	}
	grade := int64(1000)
	if total > 0 {
		grade = local * 1000 / total
	}
	return place, grade, nil
}

func mapKeys(m map[string]int64) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

// uf is a union–find over dimensions: decimal constants or symbols.
type uf struct{ parent map[string]string }

func (u *uf) find(x string) string {
	if u.parent[x] == "" || u.parent[x] == x {
		u.parent[x] = x
		return x
	}
	r := u.find(u.parent[x])
	u.parent[x] = r
	return r
}

func isConst(x string) bool { _, err := strconv.ParseInt(x, 10, 64); return err == nil }

// union merges two dimensions; two distinct constants cannot be equal.
func (u *uf) union(a, b string) error {
	ra, rb := u.find(a), u.find(b)
	if ra == rb {
		return nil
	}
	if isConst(ra) && isConst(rb) {
		return fmt.Errorf("%s ≠ %s", ra, rb)
	}
	if isConst(ra) {
		u.parent[rb] = ra // constants represent their class
	} else {
		u.parent[ra] = rb
	}
	return nil
}

// Matrix is one matrix-valued binding of a function and its inferred
// shape, each dimension a constant or a symbol (a parameter name or an
// unknown `?k`).
type Matrix struct {
	Name  string
	Shape [2]string
}

// Function is the shape inference result of one function.
type Function struct {
	Decl     string
	Matrices []Matrix
	// Reductions are the calls of reduceAxis with a constant axis: the
	// call and its axis.
	Reductions []Reduction
}

// Reduction is a reduceAxis call whose axis is known.
type Reduction struct {
	Call *core.Term
	Axis int64
}

// Infer infers the shape of every matrix in the module's own functions
// ("size-type-infer"): each operation contributes dimension equations —
// matmul (a×b)·(b'×c) needs b = b'; add and sub unify both shapes;
// transpose swaps; the reductions drop an axis — solved by union–find. A
// contradiction (two different constants) is rejected at the operation; a
// constant index outside a constant dimension is rejected at the access.
func Infer(v *domains.View) ([]Function, error) {
	var out []Function
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || d.Body == nil || typed.Base(d.Name) != d.Name {
			continue
		}
		s := &solver{v: v, u: &uf{parent: map[string]string{}}, decl: d}
		env := map[string]*[2]string{}
		for _, p := range d.Params {
			if p != nil && typed.Head(p.Type) == "Matrix" {
				env[p.Name] = &[2]string{p.Name + ".rows", p.Name + ".cols"}
				s.bound = append(s.bound, Matrix{Name: p.Name, Shape: *env[p.Name]})
			}
		}
		if _, err := s.walk(d.Body, env); err != nil {
			return nil, err
		}
		if !s.used {
			continue
		}
		f := Function{Decl: d.Name, Reductions: s.reductions}
		for _, m := range s.bound {
			f.Matrices = append(f.Matrices, Matrix{Name: m.Name, Shape: [2]string{s.u.find(m.Shape[0]), s.u.find(m.Shape[1])}})
		}
		out = append(out, f)
	}
	return out, nil
}

type solver struct {
	v          *domains.View
	u          *uf
	decl       *core.Decl
	fresh      int
	used       bool // the function builds or combines matrices
	bound      []Matrix
	reductions []Reduction
}

func (s *solver) unknown() string {
	s.fresh++
	return "?" + strconv.Itoa(s.fresh)
}

// dim reads a dimension argument.
func (s *solver) dim(t *core.Term) string {
	if t.Kind == core.KVar && slices.ContainsFunc(s.decl.Params, func(p *core.Binding) bool { return p != nil && p.Name == t.Name }) {
		return t.Name
	}
	if val, ok := s.v.Eval(t); ok && (val.Kind == domains.VInt || val.Kind == domains.VNat) {
		return strconv.FormatInt(val.Int, 10)
	}
	return s.unknown()
}

// index reads a constant index, or reports false.
func (s *solver) index(t *core.Term) (int64, bool) {
	val, ok := s.v.Eval(t)
	if !ok || (val.Kind != domains.VInt && val.Kind != domains.VNat) {
		return 0, false
	}
	return val.Int, true
}

// applied flattens an application to its head and arguments.
func applied(t *core.Term) (string, []*core.Term) {
	var args []*core.Term
	for t.Kind == core.KApp && len(t.Args) > 0 {
		args = append(slices.Clone(t.Args[1:]), args...)
		t = t.Args[0]
	}
	if t.Kind != core.KVar {
		return "", nil
	}
	return t.Name, args
}

func (s *solver) unify(t *core.Term, what string, a, b string) error {
	if err := s.u.union(a, b); err != nil {
		return domains.Diagnostic(DiagCode, t.Span, "%s: %s: dimensions %v", s.decl.Name, what, err)
	}
	return nil
}

// checkIndex rejects a constant index outside a constant dimension.
func (s *solver) checkIndex(t *core.Term, m *[2]string, i, j *core.Term) error {
	for k, ix := range []*core.Term{i, j} {
		n, ok := s.index(ix)
		if !ok {
			continue
		}
		bound := s.u.find(m[k])
		if n < 0 {
			return domains.Diagnostic(DiagCode, ix.Span, "%s: negative index %d", s.decl.Name, n)
		}
		if isConst(bound) {
			if b, _ := strconv.ParseInt(bound, 10, 64); n >= b {
				return domains.Diagnostic(DiagCode, ix.Span, "%s: index %d outside dimension %d of the matrix", s.decl.Name, n, b)
			}
		}
	}
	return nil
}

// walk infers the shape of t (nil when t is not a matrix).
func (s *solver) walk(t *core.Term, env map[string]*[2]string) (*[2]string, error) {
	if t == nil {
		return nil, nil
	}
	switch t.Kind {
	case core.KVar:
		return env[t.Name], nil
	case core.KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 {
			break
		}
		m, err := s.walk(t.Args[0], env)
		if err != nil {
			return nil, err
		}
		inner := env
		if m != nil {
			inner = maps(env)
			inner[t.Binds[0].Name] = m
			s.bound = append(s.bound, Matrix{Name: t.Binds[0].Name, Shape: *m})
		} else if _, shadow := env[t.Binds[0].Name]; shadow {
			inner = maps(env)
			delete(inner, t.Binds[0].Name)
		}
		return s.walk(t.Args[1], inner)
	case core.KIf:
		if len(t.Args) != 3 {
			break
		}
		if _, err := s.walk(t.Args[0], env); err != nil {
			return nil, err
		}
		a, err := s.walk(t.Args[1], env)
		if err != nil {
			return nil, err
		}
		b, err := s.walk(t.Args[2], env)
		if err != nil {
			return nil, err
		}
		if a != nil && b != nil {
			for k := range 2 {
				if err := s.unify(t, "the branches", a[k], b[k]); err != nil {
					return nil, err
				}
			}
		}
		if a == nil {
			return b, nil
		}
		return a, nil
	case core.KMatch:
		if len(t.Args) > 0 {
			if _, err := s.walk(t.Args[0], env); err != nil {
				return nil, err
			}
		}
		var out *[2]string
		for _, c := range t.Cases {
			m, err := s.walk(c.Body, env)
			if err != nil {
				return nil, err
			}
			if m != nil && out != nil {
				for k := range 2 {
					if err := s.unify(t, "the match arms", out[k], m[k]); err != nil {
						return nil, err
					}
				}
			}
			if out == nil {
				out = m
			}
		}
		return out, nil
	case core.KApp:
		return s.app(t, env)
	}
	for _, a := range t.Args {
		if _, err := s.walk(a, env); err != nil {
			return nil, err
		}
	}
	for _, c := range t.Cases {
		if _, err := s.walk(c.Body, env); err != nil {
			return nil, err
		}
	}
	return nil, nil
}

func maps(env map[string]*[2]string) map[string]*[2]string {
	out := make(map[string]*[2]string, len(env)+1)
	for k, v := range env {
		out[k] = v
	}
	return out
}

func (s *solver) app(t *core.Term, env map[string]*[2]string) (*[2]string, error) {
	head, args := applied(t)
	shapes := make([]*[2]string, len(args))
	for i, a := range args {
		m, err := s.walk(a, env)
		if err != nil {
			return nil, err
		}
		shapes[i] = m
	}
	matrix := func(i int) *[2]string {
		if shapes[i] == nil {
			shapes[i] = &[2]string{s.unknown(), s.unknown()}
		}
		return shapes[i]
	}
	switch head {
	case "matrix_new":
		if len(args) != 2 {
			break
		}
		s.used = true
		return &[2]string{s.dim(args[0]), s.dim(args[1])}, nil
	case "matrix_mul":
		if len(args) != 2 {
			break
		}
		s.used = true
		a, b := matrix(0), matrix(1)
		if err := s.unify(t, "matrix_mul inner", a[1], b[0]); err != nil {
			return nil, err
		}
		return &[2]string{a[0], b[1]}, nil
	case "matrix_add", "matrix_sub":
		if len(args) != 2 {
			break
		}
		s.used = true
		a, b := matrix(0), matrix(1)
		for k := range 2 {
			if err := s.unify(t, head, a[k], b[k]); err != nil {
				return nil, err
			}
		}
		return a, nil
	case "matrix_transpose":
		if len(args) != 1 {
			break
		}
		s.used = true
		a := matrix(0)
		return &[2]string{a[1], a[0]}, nil
	case "matrix_scale":
		if len(args) != 2 {
			break
		}
		return matrix(1), nil
	case "matrix_set":
		if len(args) != 4 {
			break
		}
		m := matrix(0)
		return m, s.checkIndex(t, m, args[1], args[2])
	case "matrix_get":
		if len(args) != 3 {
			break
		}
		return nil, s.checkIndex(t, matrix(0), args[1], args[2])
	case SumCols:
		if len(args) != 1 {
			break
		}
		s.used = true
		return &[2]string{"1", matrix(0)[1]}, nil
	case SumRows:
		if len(args) != 1 {
			break
		}
		s.used = true
		return &[2]string{matrix(0)[0], "1"}, nil
	case ReduceAxis:
		if len(args) != 2 {
			break
		}
		s.used = true
		m := matrix(1)
		axis, ok := s.index(args[0])
		if !ok {
			// The axis is decided at run time: the result's rank is
			// fixed, its dimensions are not.
			return &[2]string{s.unknown(), s.unknown()}, nil
		}
		s.reductions = append(s.reductions, Reduction{Call: t, Axis: axis})
		if axis == 0 {
			return &[2]string{"1", m[1]}, nil
		}
		return &[2]string{m[0], "1"}, nil
	}
	if typed.Head(t.Type) == "Matrix" {
		return &[2]string{s.unknown(), s.unknown()}, nil
	}
	return nil, nil
}

// Specialize replaces every reduceAxis call whose axis is a constant by
// the reduction of that axis ("rank-infer"): sumCols for axis 0, sumRows
// for any other, so the loop nest is chosen at compile time. It returns
// the rewritten module and the specialized calls' spans with their axes.
func Specialize(v *domains.View) (core.ModuleData, []Reduction, error) {
	var done []Reduction
	var failed error
	out, _ := typed.Rewrite(v.Data, func(t *core.Term) *core.Term {
		head, args := applied(t)
		if head != ReduceAxis || len(args) != 2 || failed != nil {
			return t
		}
		axis, ok := v.Eval(args[0])
		if !ok || axis.Kind != domains.VInt && axis.Kind != domains.VNat {
			return t
		}
		target := SumRows
		if axis.Int == 0 {
			target = SumCols
		}
		d := v.Decl(target)
		if d == nil {
			failed = domains.Diagnostic(DiagCode, t.Span, "%s is not in the module", target)
			return t
		}
		done = append(done, Reduction{Call: t, Axis: axis.Int})
		return domains.Call(d, t.Span, args[1])
	})
	return out, done, failed
}
