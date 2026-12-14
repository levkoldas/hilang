// Package sparse implements the sparse-tensor passes of §25.5 over
// std::sparse: the constant matrices a module declares (parameterless
// total functions of type `SparseTensor Coord fmt Int`), their format
// invariants, conversions and density, the compressed-row lowering of
// matrix operations (lower.go), and metamorphic testing of collection
// functions, run by the CORE evaluator.
package sparse

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the sparse-tensor passes.
const DiagCode = "domain-sparse"

type Entry struct {
	R, C int
	V    int64
	Span ir.Span
}

// Tensor is a constant matrix: its stored entries in list order, the
// dimensions they span, and its format (coo, csr or csc).
type Tensor struct {
	Name       string
	Rows, Cols int
	Format     string
	Fill       int64
	Entries    []Entry
	Span       ir.Span
}

// CSR is compressed sparse rows (Ptr over rows); CSC uses the same layout
// over columns.
type CSR struct {
	Ptr []int
	Idx []int
	Val []int64
}

// matrixType reports whether t is `SparseTensor Coord fmt Int` and its
// format's name.
func matrixType(t *core.Term) (string, bool) {
	if t == nil || t.Kind != core.KCon || !strings.HasSuffix(t.Name, "SparseTensor") || len(t.Args) != 3 {
		return "", false
	}
	idx, f, el := t.Args[0], t.Args[1], t.Args[2]
	if idx.Kind != core.KCon || !strings.HasSuffix(idx.Name, "Coord") || el.Kind != core.KCon || el.Name != "Int" {
		return "", false
	}
	if f.Kind != core.KCon {
		return "", true // a format variable
	}
	name := f.Name
	if i := strings.LastIndex(name, "::"); i >= 0 {
		name = name[i+2:]
	}
	return strings.ToLower(name), true
}

// list reads a std::list value.
func list(v domains.Value) ([]domains.Value, bool) {
	var out []domains.Value
	for v.Kind == domains.VCtor {
		switch {
		case strings.HasSuffix(v.Name, "Nil") && len(v.Fields) == 0:
			return out, true
		case strings.HasSuffix(v.Name, "Cons") && len(v.Fields) == 2:
			out = append(out, v.Fields[0])
			v = v.Fields[1]
		default:
			return nil, false
		}
	}
	return nil, false
}

func integer(v domains.Value) (int64, bool) {
	return v.Int, v.Kind == domains.VInt || v.Kind == domains.VNat
}

// Tensors reads the module's constant matrices.
func Tensors(v *domains.View) ([]Tensor, error) {
	var out []Tensor
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || len(d.Params) != 0 || d.Body == nil || strings.HasPrefix(d.Name, "std::") {
			continue
		}
		format, ok := matrixType(d.Result)
		if !ok {
			continue
		}
		val, ok := v.Eval(&core.Term{Kind: core.KVar, Name: d.Name, Type: d.Result, Span: d.Span})
		if !ok || val.Kind != domains.VCtor || !strings.HasSuffix(val.Name, "Sparse") || len(val.Fields) != 2 {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the matrix is not a constant the compiler can evaluate", d.Name)
		}
		t := Tensor{Name: d.Name, Format: format, Span: d.Span}
		if t.Fill, ok = integer(val.Fields[0]); !ok {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the fill value is not an integer constant", d.Name)
		}
		es, ok := list(val.Fields[1])
		if !ok {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the entries are not a constant list", d.Name)
		}
		for _, e := range es {
			if len(e.Fields) != 2 || len(e.Fields[0].Fields) != 2 {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: an entry is not a constant MkEntry (Coord.mk r c) v", d.Name)
			}
			r, ok1 := integer(e.Fields[0].Fields[0])
			c, ok2 := integer(e.Fields[0].Fields[1])
			x, ok3 := integer(e.Fields[1])
			if !ok1 || !ok2 || !ok3 {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: an entry is not a constant MkEntry (Coord.mk r c) v", d.Name)
			}
			span := e.Span
			if span == (ir.Span{}) {
				span = d.Span
			}
			t.Entries = append(t.Entries, Entry{int(r), int(c), x, span})
			t.Rows, t.Cols = max(t.Rows, int(r)+1), max(t.Cols, int(c)+1)
		}
		out = append(out, t)
	}
	return out, nil
}

// Compress builds CSR (byRow) or CSC from entries by counting sort,
// O(nnz + dim).
func (t Tensor) Compress(byRow bool) CSR {
	dim := t.Rows
	if !byRow {
		dim = t.Cols
	}
	m := CSR{Ptr: make([]int, dim+1), Idx: make([]int, len(t.Entries)), Val: make([]int64, len(t.Entries))}
	major := func(e Entry) (int, int) {
		if byRow {
			return e.R, e.C
		}
		return e.C, e.R
	}
	es := append([]Entry(nil), t.Entries...)
	sort.SliceStable(es, func(i, j int) bool {
		a1, b1 := major(es[i])
		a2, b2 := major(es[j])
		return a1 < a2 || (a1 == a2 && b1 < b2)
	})
	for _, e := range es {
		a, _ := major(e)
		m.Ptr[a+1]++
	}
	for i := 1; i <= dim; i++ {
		m.Ptr[i] += m.Ptr[i-1]
	}
	for i, e := range es {
		_, b := major(e)
		m.Idx[i], m.Val[i] = b, e.V
	}
	return m
}

// CheckFormat proves the format invariants ("sparse-format-check"): every
// coordinate is ≥ 0 and stored once (a second entry for a coordinate
// could never be read: sget returns the first), and for the compressed
// forms Ptr starts at 0, is nondecreasing, ends at nnz, and minor indices
// strictly increase within each major slice.
func (t Tensor) CheckFormat() error {
	seen := map[[2]int]bool{}
	for _, e := range t.Entries {
		if e.R < 0 || e.C < 0 {
			return domains.Diagnostic(DiagCode, e.Span, "%s: entry (%d, %d) has a negative coordinate", t.Name, e.R, e.C)
		}
		k := [2]int{e.R, e.C}
		if seen[k] {
			return domains.Diagnostic(DiagCode, e.Span, "%s: entry (%d, %d) is stored twice; the second is never read", t.Name, e.R, e.C)
		}
		seen[k] = true
	}
	switch t.Format {
	case "coo", "":
		return nil
	case "csr", "csc":
		m := t.Compress(t.Format == "csr")
		dim, minor := t.Rows, t.Cols
		if t.Format == "csc" {
			dim, minor = t.Cols, t.Rows
		}
		if m.Ptr[0] != 0 || m.Ptr[dim] != len(t.Entries) {
			return domains.Diagnostic(DiagCode, t.Span, "%s: pointer array does not span the entries", t.Name)
		}
		for i := range dim {
			if m.Ptr[i] > m.Ptr[i+1] {
				return domains.Diagnostic(DiagCode, t.Span, "%s: pointer array decreases at %d", t.Name, i)
			}
			for j := m.Ptr[i]; j < m.Ptr[i+1]; j++ {
				if m.Idx[j] < 0 || m.Idx[j] >= minor || (j > m.Ptr[i] && m.Idx[j] <= m.Idx[j-1]) {
					return domains.Diagnostic(DiagCode, t.Span, "%s: minor indices of slice %d are not strictly increasing", t.Name, i)
				}
			}
		}
		return nil
	}
	return domains.Diagnostic(DiagCode, t.Span, "%s: unknown format %q", t.Name, t.Format)
}

// decompress turns a compressed form back into entries.
func decompress(m CSR, byRow bool) []Entry {
	var out []Entry
	for i := 0; i+1 < len(m.Ptr); i++ {
		for p := m.Ptr[i]; p < m.Ptr[i+1]; p++ {
			if byRow {
				out = append(out, Entry{R: i, C: m.Idx[p], V: m.Val[p]})
			} else {
				out = append(out, Entry{R: m.Idx[p], C: i, V: m.Val[p]})
			}
		}
	}
	return out
}

// CheckComposition proves composed layouts preserve index semantics
// ("sparse-composition"): COO → CSR → COO → CSC → COO yields the same
// coordinate map, and CSC of A equals CSR of Aᵀ.
func (t Tensor) CheckComposition() error {
	canon := func(es []Entry) string {
		c := make([][3]int64, len(es))
		for i, e := range es {
			c[i] = [3]int64{int64(e.R), int64(e.C), e.V}
		}
		slices.SortFunc(c, func(a, b [3]int64) int {
			if a[0] != b[0] {
				return int(a[0] - b[0])
			}
			return int(a[1] - b[1])
		})
		return fmt.Sprint(c)
	}
	want := canon(t.Entries)
	viaCSR := decompress(t.Compress(true), true)
	viaCSC := decompress(Tensor{Rows: t.Rows, Cols: t.Cols, Entries: viaCSR}.Compress(false), false)
	if canon(viaCSR) != want || canon(viaCSC) != want {
		return domains.Diagnostic(DiagCode, t.Span, "%s: format conversions change the coordinates", t.Name)
	}
	tr := Tensor{Rows: t.Cols, Cols: t.Rows}
	for _, e := range t.Entries {
		tr.Entries = append(tr.Entries, Entry{R: e.C, C: e.R, V: e.V})
	}
	if fmt.Sprint(t.Compress(false)) != fmt.Sprint(tr.Compress(true)) {
		return domains.Diagnostic(DiagCode, t.Span, "%s: CSC(A) differs from CSR(Aᵀ)", t.Name)
	}
	return nil
}

// Density reports nnz density and compression ratio in ‰ ("density-
// grade"): dense bytes 8·r·c against CSR bytes 4·(r+1) + 12·nnz.
func (t Tensor) Density() map[string]int64 {
	cells := int64(t.Rows * t.Cols)
	nnz := int64(len(t.Entries))
	dense := 8 * cells
	csr := 4*int64(t.Rows+1) + 12*nnz
	return map[string]int64{"nnz": nnz, "density_permille": nnz * 1000 / max(cells, 1), "csr_over_dense_permille": csr * 1000 / max(dense, 1)}
}
