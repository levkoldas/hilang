package poly

import (
	"maps"
	"slices"
	"strconv"
	"strings"
)

// Aff is the affine form Const + Σ Coef[v]·v over named integer variables:
// the nest's symbolic parameters and loop indices.
type Aff struct {
	Coef  map[string]int64
	Const int64
}

func constAff(c int64) Aff { return Aff{Const: c} }

func varAff(v string) Aff { return Aff{Coef: map[string]int64{v: 1}} }

// add returns a + k·b.
func (a Aff) add(b Aff, k int64) Aff {
	out := Aff{Coef: make(map[string]int64, len(a.Coef)+len(b.Coef)), Const: a.Const + k*b.Const}
	for v, c := range a.Coef {
		out.Coef[v] += c
	}
	for v, c := range b.Coef {
		out.Coef[v] += k * c
	}
	for v, c := range out.Coef {
		if c == 0 {
			delete(out.Coef, v)
		}
	}
	return out
}

func (a Aff) scale(k int64) Aff { return Aff{}.add(a, k) }

// constant reports whether a has no variable.
func (a Aff) constant() bool { return len(a.Coef) == 0 }

// uses reports whether a mentions v.
func (a Aff) uses(v string) bool { return a.Coef[v] != 0 }

func (a Aff) eval(env map[string]int64) int64 {
	x := a.Const
	for v, c := range a.Coef {
		x += c * env[v]
	}
	return x
}

// String writes the form in variable order: `2*i + j - 1`.
func (a Aff) String() string {
	var b strings.Builder
	for _, v := range slices.Sorted(maps.Keys(a.Coef)) {
		c := a.Coef[v]
		switch {
		case b.Len() == 0 && c < 0:
			b.WriteByte('-')
			c = -c
		case b.Len() > 0 && c < 0:
			b.WriteString(" - ")
			c = -c
		case b.Len() > 0:
			b.WriteString(" + ")
		}
		if c != 1 {
			b.WriteString(strconv.FormatInt(c, 10))
			b.WriteByte('*')
		}
		b.WriteString(v)
	}
	switch {
	case b.Len() == 0:
		b.WriteString(strconv.FormatInt(a.Const, 10))
	case a.Const > 0:
		b.WriteString(" + ")
		b.WriteString(strconv.FormatInt(a.Const, 10))
	case a.Const < 0:
		b.WriteString(" - ")
		b.WriteString(strconv.FormatInt(-a.Const, 10))
	}
	return b.String()
}
