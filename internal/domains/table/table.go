// Package table implements the dataframe passes of §21.5 and the query
// check of §17.9 over the program's std::table tables and queries: refined
// column schemas of constant tables (ranges, uniqueness, declared keys),
// precise output schemas of the query operators with overflow freedom of
// every aggregate (A3: a sum that could leave Int would trap), validation
// of the static schemas against the evaluated queries, and fusion of a
// selection followed by a projection or an aggregation into one loop.
package table

import (
	"fmt"
	"math"
	"math/big"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected table or query.
const DiagCode = "domain-table"

const lib = "std::table::"

// Column is a refined column: an Int field with the range of its values
// and whether no two rows share a value.
type Column struct {
	Name     string
	Min, Max int64
	Unique   bool
	Key      bool // declared @[key(name)] on the row structure
}

// Table is a constant table of the program.
type Table struct {
	Decl   string
	Span   ir.Span
	Row    string // the row structure
	Fields []string
	Rows   [][]int64 // Int fields only, in Fields order
	Spans  []ir.Span
	Keys   []string
}

// Tables returns the program's constant tables whose rows are structures
// of Int fields.
func Tables(v *domains.View) ([]Table, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Table
	for _, g := range typed.Globals(v, lib+"Table") {
		if !g.Constant || typed.Ctor(g.Value) != "Rows" || len(g.Value.Fields) != 1 {
			continue
		}
		rows, err := r.List(g.Value.Fields[0], g.Decl.Span, "a table's rows")
		if err != nil {
			return nil, err
		}
		t := Table{Decl: g.Decl.Name, Span: g.Decl.Span}
		row := rowType(v, g.Decl.Result)
		if row == nil || strings.Contains(row.Name, "::") {
			continue // rows of a library type (a join's): derived, not a schema
		}
		t.Row = row.Name
		t.Fields = fieldNames(row)
		t.Keys = keysOf(row)
		for _, row := range rows {
			span := row.Span
			if span == (ir.Span{}) {
				span = g.Decl.Span
			}
			vals := make([]int64, len(t.Fields))
			for i, f := range t.Fields {
				if vals[i], err = r.IntField(row, f, span); err != nil {
					return nil, err
				}
			}
			t.Rows = append(t.Rows, vals)
			t.Spans = append(t.Spans, span)
		}
		out = append(out, t)
	}
	return out, nil
}

// rowType is the row structure of a table type.
func rowType(v *domains.View, ty *core.Term) *core.Decl {
	if ty == nil || ty.Kind != core.KCon || len(ty.Args) != 1 || ty.Args[0].Kind != core.KCon {
		return nil
	}
	d := v.Decl(ty.Args[0].Name)
	if d == nil || d.Kind != "data" {
		return nil
	}
	return d
}

// fieldNames are a structure's fields: its constructor's runtime binders.
func fieldNames(d *core.Decl) []string {
	var out []string
	if len(d.Ctors) != 1 {
		return nil
	}
	for ty := d.Ctors[0].Type; ty != nil && ty.Kind == core.KPi; {
		for _, b := range ty.Binds {
			if b != nil && b.Mult != ir.Erased {
				out = append(out, b.Name)
			}
		}
		if len(ty.Args) == 0 {
			break
		}
		ty = ty.Args[0]
	}
	return out
}

func keysOf(d *core.Decl) []string {
	var out []string
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == "key" {
			out = append(out, domains.AttributeArgs(a)...)
		}
	}
	return out
}

// Infer infers a table's refined schema ("table-schema-infer") and checks
// its declared keys: a key column with a repeated value is rejected at the
// row repeating it.
func Infer(t Table) ([]Column, error) {
	out := make([]Column, len(t.Fields))
	for j, name := range t.Fields {
		c := Column{Name: name, Unique: true, Min: math.MaxInt64, Max: math.MinInt64}
		for _, k := range t.Keys {
			c.Key = c.Key || k == name
		}
		seen := map[int64]bool{}
		for i, r := range t.Rows {
			c.Min, c.Max = min(c.Min, r[j]), max(c.Max, r[j])
			if seen[r[j]] {
				c.Unique = false
				if c.Key {
					return nil, domains.Diagnostic(DiagCode, t.Spans[i], "%s: key %s repeats the value %d", t.Decl, name, r[j])
				}
			}
			seen[r[j]] = true
		}
		if len(t.Rows) == 0 {
			c.Min, c.Max = 0, 0
		}
		out[j] = c
	}
	for _, k := range t.Keys {
		if !containsCol(out, k) {
			return nil, domains.Diagnostic(DiagCode, t.Span, "%s: the key %s is not an Int field of %s", t.Decl, k, t.Row)
		}
	}
	return out, nil
}

func containsCol(cs []Column, name string) bool {
	for _, c := range cs {
		if c.Name == name {
			return true
		}
	}
	return false
}

// Schema is the static description of a query's result: its columns,
// with a bound on its row count.
type Schema struct {
	Columns []Column
	Rows    int64
}

// Query is a std::table query of the program with its static schema.
type Query struct {
	Decl   string
	Span   ir.Span
	Op     string
	Term   *core.Term
	Schema Schema
	// Sums are an aggregate's group sums' bounds (sumBy, selectSumBy).
	SumMin, SumMax *big.Int
}

// analysis computes schemas of query terms over the constant tables.
type analysis struct {
	v      *domains.View
	tables map[string]Table
	decl   string
}

// Queries types every query of the program ("table-op-typecheck"): the
// output schema of each operator, with selections narrowing the ranges
// their predicates bound, and every aggregate's sums bounded by the row
// count times the summed column's range; a sum that could leave Int is
// rejected, since evaluating it could trap.
func Queries(v *domains.View) ([]Query, error) {
	ts, err := Tables(v)
	if err != nil {
		return nil, err
	}
	a := &analysis{v: v, tables: map[string]Table{}}
	for _, t := range ts {
		if _, err := Infer(t); err != nil {
			return nil, err
		}
		a.tables[t.Decl] = t
	}
	var out []Query
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if strings.Contains(d.Name, "::") || d.Body == nil {
			continue
		}
		a.decl = d.Name
		var failure error
		typed.Walk(d.Body, func(t *core.Term) {
			name, _ := typed.Applied(t)
			op, ok := strings.CutPrefix(name, lib)
			if !ok || failure != nil {
				return
			}
			switch op {
			case "sumBy", "selectSumBy", "select", "project", "selectProject", "joinOn":
			default:
				return
			}
			q, ok, err := a.query(t, op)
			if err != nil {
				failure = err
				return
			}
			if ok {
				out = append(out, q)
			}
		})
		if failure != nil {
			return nil, failure
		}
	}
	return out, nil
}

// query types one operator application whose source is a constant table.
func (a *analysis) query(t *core.Term, op string) (Query, bool, error) {
	args := typed.Call{Term: t}.Args()
	q := Query{Decl: a.decl, Span: t.Span, Op: op, Term: t}
	switch op {
	case "sumBy", "selectSumBy":
		src := args[len(args)-1]
		in, ok, err := a.schema(src)
		if !ok || err != nil {
			return q, false, err
		}
		if op == "selectSumBy" {
			if in, err = a.narrow(in, args[0]); err != nil {
				return q, false, err
			}
			args = args[1:]
		}
		col, ok := a.projection(in, args[1])
		if !ok {
			return q, false, nil
		}
		n := big.NewInt(in.Rows)
		q.SumMin = new(big.Int).Mul(n, big.NewInt(min(col.Min, 0)))
		q.SumMax = new(big.Int).Mul(n, big.NewInt(max(col.Max, 0)))
		if q.SumMin.Cmp(big.NewInt(math.MinInt64)) < 0 || q.SumMax.Cmp(big.NewInt(math.MaxInt64)) > 0 {
			return q, false, domains.Diagnostic(DiagCode, t.Span, "%s: the sums of %s over up to %d rows lie in [%s, %s], beyond Int: the aggregate could trap",
				a.decl, col.Name, in.Rows, q.SumMin, q.SumMax)
		}
		key, _ := a.projection(in, args[0])
		key.Unique = true
		q.Schema = Schema{Columns: []Column{key, {Name: "sum", Min: q.SumMin.Int64(), Max: q.SumMax.Int64()}}, Rows: in.Rows}
	default:
		s, ok, err := a.schema(t)
		if !ok || err != nil {
			return q, false, err
		}
		q.Schema = s
	}
	return q, true, nil
}

// schema is the static schema of a table-valued term.
func (a *analysis) schema(t *core.Term) (Schema, bool, error) {
	if t.Kind == core.KVar {
		tb, ok := a.tables[t.Name]
		if !ok {
			return Schema{}, false, nil
		}
		cols, err := Infer(tb)
		return Schema{Columns: cols, Rows: int64(len(tb.Rows))}, err == nil, err
	}
	name, args := typed.Applied(t)
	switch name {
	case lib + "select":
		in, ok, err := a.schema(args[1])
		if !ok || err != nil {
			return in, ok, err
		}
		out, err := a.narrow(in, args[0])
		return out, err == nil, err
	case lib + "joinOn":
		l, ok1, err := a.schema(args[2])
		if err != nil {
			return Schema{}, false, err
		}
		r, ok2, err := a.schema(args[3])
		if !ok1 || !ok2 || err != nil {
			return Schema{}, false, err
		}
		rk, _ := a.projection(r, args[1])
		lk, _ := a.projection(l, args[0])
		// A row of one side matches at most one row of the other when
		// the other's join column is unique.
		rows := l.Rows * r.Rows
		if rk.Unique {
			rows = l.Rows
		} else if lk.Unique {
			rows = r.Rows
		}
		var cols []Column
		for _, c := range l.Columns {
			c.Unique = c.Unique && rk.Unique
			c.Name = "leftRow." + c.Name
			cols = append(cols, c)
		}
		for _, c := range r.Columns {
			c.Unique = c.Unique && lk.Unique
			c.Name = "rightRow." + c.Name
			cols = append(cols, c)
		}
		return Schema{Columns: cols, Rows: rows}, true, nil
	}
	return Schema{}, false, nil
}

// fn reads a function argument: a λ or a global function, as its
// parameter and body.
func (a *analysis) fn(t *core.Term) (string, *core.Term, bool) {
	if t.Kind == core.KLam && len(t.Binds) == 1 && len(t.Args) == 1 {
		return t.Binds[0].Name, t.Args[0], true
	}
	if t.Kind == core.KVar {
		if d := a.v.Decl(t.Name); d != nil && len(d.Params) == 1 && d.Body != nil {
			return d.Params[0].Name, d.Body, true
		}
	}
	return "", nil, false
}

// projection reads a field projection `fn r => r.f` as its column.
func (a *analysis) projection(s Schema, t *core.Term) (Column, bool) {
	x, body, ok := a.fn(t)
	if !ok {
		return Column{}, false
	}
	return a.field(s, x, body)
}

func (a *analysis) field(s Schema, x string, t *core.Term) (Column, bool) {
	name, args := typed.Applied(t)
	if len(args) != 1 || args[0].Kind != core.KVar || args[0].Name != x {
		return Column{}, false
	}
	f := name[strings.LastIndex(name, ".")+1:]
	for _, c := range s.Columns {
		if c.Name == f || strings.HasSuffix(c.Name, "."+f) {
			return c, true
		}
	}
	return Column{}, false
}

// narrow applies a predicate's bounds to a schema: conjunctions of
// comparisons of a field with a constant narrow the field's range; any
// other predicate keeps the schema.
func (a *analysis) narrow(s Schema, p *core.Term) (Schema, error) {
	x, body, ok := a.fn(p)
	if !ok {
		return s, nil
	}
	out := Schema{Columns: append([]Column(nil), s.Columns...), Rows: s.Rows}
	var visit func(t *core.Term)
	visit = func(t *core.Term) {
		if t.Kind != core.KPrim || len(t.Args) != 2 {
			return
		}
		switch t.Name {
		case "&&", "∧":
			visit(t.Args[0])
			visit(t.Args[1])
			return
		}
		c, ok := a.field(out, x, t.Args[0])
		val, isConst := a.v.Eval(t.Args[1])
		if !ok || !isConst || (val.Kind != domains.VInt && val.Kind != domains.VNat) {
			return
		}
		k := val.Int
		for i := range out.Columns {
			if out.Columns[i].Name != c.Name {
				continue
			}
			col := &out.Columns[i]
			switch t.Name {
			case "<":
				col.Max = min(col.Max, k-1)
			case "≤", "<=":
				col.Max = min(col.Max, k)
			case ">":
				col.Min = max(col.Min, k+1)
			case "≥", ">=":
				col.Min = max(col.Min, k)
			case "=", "==":
				col.Min, col.Max = max(col.Min, k), min(col.Max, k)
			}
		}
	}
	visit(body)
	return out, nil
}

// Validate evaluates every closed query and checks its rows against the
// static schema ("query-typecheck"): each column's values lie in the
// predicted range, a column predicted unique has no repeated value, and
// the row count is within the bound. It returns the rows checked.
func Validate(v *domains.View, qs []Query) (int, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	checked := 0
	for _, q := range qs {
		val, ok := v.Eval(q.Term)
		if !ok {
			continue // a query over run-time data
		}
		var rows []domains.Value
		var err error
		if typed.Ctor(val) == "Rows" {
			rows, err = r.List(val.Fields[0], q.Span, "a query result")
		} else {
			rows, err = r.List(val, q.Span, "a query result")
		}
		if err != nil {
			return checked, err
		}
		if int64(len(rows)) > q.Schema.Rows {
			return checked, domains.Diagnostic(DiagCode, q.Span, "%s: %s returned %d rows, the schema bounds %d", q.Decl, q.Op, len(rows), q.Schema.Rows)
		}
		for ci, c := range q.Schema.Columns {
			seen := map[int64]bool{}
			for _, row := range rows {
				x, err := columnValue(r, row, c.Name, ci, q)
				if err != nil {
					return checked, err
				}
				if x < c.Min || x > c.Max {
					return checked, domains.Diagnostic(DiagCode, q.Span, "%s: %s yields %s = %d outside its schema [%d, %d]", q.Decl, q.Op, c.Name, x, c.Min, c.Max)
				}
				if c.Unique && seen[x] {
					return checked, domains.Diagnostic(DiagCode, q.Span, "%s: %s repeats %s = %d, which its schema makes unique", q.Decl, q.Op, c.Name, x)
				}
				seen[x] = true
				checked++
			}
		}
	}
	return checked, nil
}

// columnValue reads a column of a result row: a field path (leftRow.f), a
// group's key and sum, or a row structure field.
func columnValue(r typed.Reader, row domains.Value, name string, index int, q Query) (int64, error) {
	if q.Op == "sumBy" || q.Op == "selectSumBy" {
		return r.IntField(row, map[int]string{0: "groupKey", 1: "groupSum"}[index], q.Span)
	}
	cur := row
	for _, part := range strings.Split(name, ".") {
		f, err := r.Field(cur, part, q.Span)
		if err != nil {
			return 0, err
		}
		cur = f
	}
	return r.Int(cur, q.Span, name+" integer")
}

// Fuse rewrites σ followed by γ or π into the one-pass loops of std::table
// ("dataframe-fuse"): sumBy k v (select p t) becomes selectSumBy p k v t
// and project f (select p t) becomes selectProject p f t, the equations
// std::table proves (select_sum_by, select_project). It returns the
// rewritten module and the fused pipelines.
func Fuse(v *domains.View) (core.ModuleData, []string, error) {
	var fused []string
	var failure error
	md, _ := typed.Rewrite(v.Data, func(t *core.Term) *core.Term {
		name, args := typed.Applied(t)
		target := map[string]string{lib + "sumBy": lib + "selectSumBy", lib + "project": lib + "selectProject"}[name]
		if target == "" || len(args) == 0 {
			return t
		}
		inner, iargs := typed.Applied(args[len(args)-1])
		if inner != lib+"select" || len(iargs) != 2 {
			return t
		}
		d := typed.Decl(v.Data, target)
		if d == nil {
			failure = fmt.Errorf("table: the module has no %s", target)
			return t
		}
		types := t.Args[1 : len(t.Args)-len(args)]
		out := []*core.Term{domains.FnRef(d, t.Args[0].Span)}
		out = append(out, types...)
		out = append(out, iargs[0])
		out = append(out, args[:len(args)-1]...)
		out = append(out, iargs[1])
		c := *t
		c.Args = out
		fused = append(fused, fmt.Sprintf("%s → %s", strings.TrimPrefix(name, lib), strings.TrimPrefix(target, lib)))
		return &c
	})
	return md, fused, failure
}
