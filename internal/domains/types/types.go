// Package types implements the type-level checks of §16.11 on the
// module's own declarations: structural (width and depth) subtyping of
// structures and data types the program declares compatible, lens laws of
// std::lens values, bijectivity of @[reversible] state transformers,
// quotient respect decided by the Omega test, and automatic amortized
// resource analysis of list-recursive functions.
package types

import (
	"fmt"
	"slices"

	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the type-level checks.
const DiagCode = "domain-types"

// attrArg is the single argument of attribute name on d, or "".
func attrArg(d *core.Decl, name string) string {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			if args := domains.AttributeArgs(a); len(args) == 1 {
				return args[0]
			}
		}
	}
	return ""
}

// fields are the runtime binders of a constructor type, in order.
func fields(ty *core.Term) []*core.Binding {
	var out []*core.Binding
	for ty != nil && ty.Kind == core.KPi {
		for _, b := range ty.Binds {
			if b != nil && b.Mult != ir.Erased {
				out = append(out, b)
			}
		}
		if len(ty.Args) == 0 {
			break
		}
		ty = ty.Args[0]
	}
	return out
}

// Subtyping is one checked structural subtyping judgement.
type Subtyping struct {
	Sub, Super string
	Kind       string // record: width and depth subtyping
}

// CheckSubtypes decides every structural subtyping the module declares
// with `@[subtype(T)]` on a structure S (row-subtyping): records are open,
// so S <: T when S has every field of T (width), each at a subtype
// (depth). Field types are compared structurally: equal types, a
// structure that is itself a structural subtype, Nat below Int, or a
// refinement whose predicates include the other's. (Variants are not
// compared: a module declares each constructor name once, so two of its
// data types never share constructors.) A failing judgement is rejected
// at S with the missing or mismatched field.
func CheckSubtypes(v *domains.View) ([]Subtyping, error) {
	var out []Subtyping
	for _, d := range v.Attributed("subtype") {
		super := attrArg(d, "subtype")
		t := v.Decl(super)
		if !isStructure(d) || t == nil || !isStructure(t) {
			return nil, domains.Diagnostic(DiagCode, d.Span, "@[subtype(%s)] relates two structures", super)
		}
		if err := subtype(v, d, t, map[[2]string]bool{}); err != nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s is not a subtype of %s: %v", d.Name, t.Name, err)
		}
		out = append(out, Subtyping{d.Name, t.Name, "record"})
	}
	return out, nil
}

func isStructure(d *core.Decl) bool {
	return d.Kind == "data" && slices.Contains(d.Modifiers, "structure") && len(d.Ctors) == 1
}

func subtype(v *domains.View, s, t *core.Decl, assumed map[[2]string]bool) error {
	key := [2]string{s.Name, t.Name}
	if s.Name == t.Name || assumed[key] {
		return nil
	}
	assumed[key] = true
	have := map[string]*core.Binding{}
	for _, f := range fields(s.Ctors[0].Type) {
		have[f.Name] = f
	}
	for _, f := range fields(t.Ctors[0].Type) {
		g, ok := have[f.Name]
		if !ok {
			return fmt.Errorf("it has no field %s", f.Name)
		}
		if err := fieldSubtype(v, g.Type, f.Type, assumed); err != nil {
			return fmt.Errorf("field %s: %w", f.Name, err)
		}
	}
	return nil
}

func short(n string) string {
	if i := strings.LastIndex(n, "::"); i >= 0 {
		n = n[i+2:]
	}
	if i := strings.LastIndexByte(n, '.'); i >= 0 {
		n = n[i+1:]
	}
	return n
}

func base(t *core.Term) (*core.Term, []string) {
	var preds []string
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		if t.Formula != nil {
			preds = append(preds, t.Formula.String())
		}
		t = t.Args[0]
	}
	return t, preds
}

func fieldSubtype(v *domains.View, a, b *core.Term, assumed map[[2]string]bool) error {
	ab, ap := base(a)
	bb, bp := base(b)
	if ab == nil || bb == nil {
		return fmt.Errorf("a field has no type")
	}
	for _, p := range bp {
		if !slices.Contains(ap, p) {
			return fmt.Errorf("%s does not imply %s", a, p)
		}
	}
	if ab.Kind == core.KCon && bb.Kind == core.KCon {
		if ab.Name == bb.Name || ab.Name == "Nat" && bb.Name == "Int" {
			return nil
		}
		s, t := v.Decl(ab.Name), v.Decl(bb.Name)
		if s != nil && t != nil && isStructure(s) && isStructure(t) {
			return subtype(v, s, t, assumed)
		}
		return fmt.Errorf("%s is not a subtype of %s", ab, bb)
	}
	if ab.String() != bb.String() {
		return fmt.Errorf("%s is not a subtype of %s", a, b)
	}
	return nil
}

// sample enumerates values of a structure whose fields are Int, Nat or
// Bool: every combination of the field values in dom (Nat fields take the
// non-negative ones, Bool fields both).
func sample(v *domains.View, d *core.Decl, dom []int64) ([]domains.Value, error) {
	if !slices.Contains(d.Modifiers, "structure") || len(d.Ctors) != 1 {
		return nil, fmt.Errorf("%s is not a structure", d.Name)
	}
	fs := fields(d.Ctors[0].Type)
	choices := make([][]domains.Value, len(fs))
	for i, f := range fs {
		b, _ := base(f.Type)
		if b == nil || b.Kind != core.KCon {
			return nil, fmt.Errorf("field %s of %s is not Int, Nat or Bool", f.Name, d.Name)
		}
		switch b.Name {
		case "Int", "Nat":
			for _, x := range dom {
				if b.Name == "Nat" && x < 0 {
					continue
				}
				choices[i] = append(choices[i], domains.Value{Kind: domains.VInt, Int: x})
			}
		case "Bool":
			choices[i] = []domains.Value{{Kind: domains.VBool}, {Kind: domains.VBool, Bool: true}}
		default:
			return nil, fmt.Errorf("field %s of %s is not Int, Nat or Bool", f.Name, d.Name)
		}
	}
	var out []domains.Value
	cur := make([]domains.Value, len(fs))
	var rec func(i int)
	rec = func(i int) {
		if i == len(fs) {
			out = append(out, domains.Value{Kind: domains.VCtor, Name: d.Ctors[0].Name, Fields: slices.Clone(cur)})
			return
		}
		for _, c := range choices[i] {
			cur[i] = c
			rec(i + 1)
		}
	}
	rec(0)
	return out, nil
}

// equal compares two constant values structurally.
func equal(a, b domains.Value) bool {
	if a.Kind == domains.VNat {
		a.Kind = domains.VInt
	}
	if b.Kind == domains.VNat {
		b.Kind = domains.VInt
	}
	if a.Kind != b.Kind || a.Int != b.Int || a.Bool != b.Bool || a.Str != b.Str || a.Name != b.Name || len(a.Fields) != len(b.Fields) {
		return false
	}
	for i := range a.Fields {
		if !equal(a.Fields[i], b.Fields[i]) {
			return false
		}
	}
	return true
}

func show(v domains.Value) string {
	switch v.Kind {
	case domains.VInt, domains.VNat:
		return strconv.FormatInt(v.Int, 10)
	case domains.VBool:
		return strconv.FormatBool(v.Bool)
	case domains.VCtor:
		parts := []string{short(v.Name)}
		for _, f := range v.Fields {
			parts = append(parts, show(f))
		}
		return "(" + strings.Join(parts, " ") + ")"
	}
	return v.String()
}
