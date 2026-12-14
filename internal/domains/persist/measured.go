package persist

import (
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/laws"
	"hilang/internal/domains/typed"
)

const lib = "std::persistent::"

// MonoidLaws are the class laws of std::persistent::Measured: combining
// measures is associative and mzero is its unit, so a measure cached at a
// node is the same however the tree is balanced.
var MonoidLaws = []laws.Law{
	{Name: "associativity", Statement: lib + "combineLeft(I,$1,$2,$3) = " + lib + "combineRight(I,$1,$2,$3)"},
	{Name: "unit", Statement: lib + "combineUnit(I,$1) = $1"},
}

// Measures checks the monoid laws of every Measured instance ("measure-
// index-check").
func Measures(v *domains.View) ([]laws.Instance, error) {
	return laws.Check(v, lib+"Measured", MonoidLaws, DiagCode)
}

// RawNodes returns the applications of the Persistent node constructor
// Bin in the program's own declarations: a node built around the smart
// constructor `bin` carries a measure nothing computed from its children
// ("finger-tree-invariant-check" rejects it).
func RawNodes(v *domains.View) []typed.Call {
	return typed.Calls(v, lib+"Bin")
}

// CheckCaches rejects the first node built with a measure of its own.
func CheckCaches(v *domains.View) (int, error) {
	raw := RawNodes(v)
	if len(raw) > 0 {
		return 0, domains.Diagnostic(DiagCode, raw[0].Term.Span,
			"%s: a Persistent node built directly caches a measure nothing computed from its children; build it with std::persistent.bin", raw[0].Decl.Name)
	}
	n := 0
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Body == nil {
			continue
		}
		typed.Walk(d.Body, func(t *core.Term) {
			if name, _ := typed.Applied(t); name == lib+"bin" || name == lib+"pinsert" {
				n++
			}
		})
	}
	return n, nil
}
