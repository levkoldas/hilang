package sparse

import (
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
)

// Relation is one metamorphic relation a function declares with
// `@[metamorphic(r, …)]`:
//
//	permute       f (a permutation of xs) = f xs
//	scale         f (map (3 *) xs) = 3 · f xs        (f returns Int)
//	append_zero   f (xs ++ [0]) = f xs
//	involution    f (f xs) = xs                     (f returns List Int)
var relations = []string{"permute", "scale", "append_zero", "involution"}

// Checked is one function's metamorphic test.
type Checked struct {
	Decl      string
	Relations []string
	Cases     int
}

// seeds is the number of generated inputs per relation.
const seeds = 16

// Metamorphic runs every relation a function `List Int → Int` or
// `List Int → List Int` declares on seeded inputs, evaluating the
// function's own CORE ("metamorphic-check"). A relation the function
// violates is an error at its declaration, with the input.
func Metamorphic(v *domains.View) ([]Checked, error) {
	cons, nilName := listCtors(v)
	var out []Checked
	for _, d := range v.Attributed("metamorphic") {
		rels := attrArgs(d, "metamorphic")
		if len(d.Params) != 1 || !isIntList(d.Params[0].Type) {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[metamorphic] applies to a function of one List Int", d.Name)
		}
		listResult := isIntList(d.Result)
		if !listResult && (d.Result == nil || d.Result.Kind != core.KCon || d.Result.Name != "Int") {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[metamorphic] needs a result of type Int or List Int", d.Name)
		}
		if cons == "" {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the module has no std::list constructors", d.Name)
		}
		mk := func(xs []int64) *core.Term {
			t := rewrite.App(rewrite.Var(nilName, nil, d.Span), d.Params[0].Type, d.Span, rewrite.Con("Int"))
			for i := len(xs) - 1; i >= 0; i-- {
				t = rewrite.App(rewrite.Var(cons, nil, d.Span), d.Params[0].Type, d.Span, rewrite.Con("Int"), rewrite.Int(xs[i], d.Span), t)
			}
			return t
		}
		apply := func(arg *core.Term) (domains.Value, bool) {
			return v.Eval(rewrite.App(rewrite.Var(d.Name, nil, d.Span), d.Result, d.Span, arg))
		}
		ints := func(val domains.Value) ([]int64, bool) {
			es, ok := list(val)
			if !ok {
				return nil, false
			}
			out := make([]int64, len(es))
			for i, e := range es {
				if out[i], ok = integer(e); !ok {
					return nil, false
				}
			}
			return out, true
		}
		c := Checked{Decl: d.Name, Relations: rels}
		s := uint64(0xDEADBEEF)
		next := func(n uint64) uint64 {
			s ^= s << 13
			s ^= s >> 7
			s ^= s << 17
			return s % n
		}
		for _, rel := range rels {
			if !slices.Contains(relations, rel) {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: unknown metamorphic relation %q (%s)", d.Name, rel, strings.Join(relations, ", "))
			}
			if rel == "involution" && !listResult || rel == "scale" && listResult {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: relation %s does not apply to its result type", d.Name, rel)
			}
			for range seeds {
				xs := make([]int64, 1+next(12))
				for i := range xs {
					xs[i] = int64(next(200)) - 100
				}
				base, ok := apply(mk(xs))
				if !ok {
					return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the evaluator cannot run it on %v", d.Name, xs)
				}
				var got domains.Value
				want := base.String()
				switch rel {
				case "permute":
					p := slices.Clone(xs)
					for i := len(p) - 1; i > 0; i-- {
						j := int(next(uint64(i + 1)))
						p[i], p[j] = p[j], p[i]
					}
					got, ok = apply(mk(p))
				case "scale":
					sc := make([]int64, len(xs))
					for i, x := range xs {
						sc[i] = 3 * x
					}
					got, ok = apply(mk(sc))
					b, isInt := integer(base)
					ok = ok && isInt
					want = domains.Value{Kind: domains.VInt, Int: 3 * b}.String()
				case "append_zero":
					got, ok = apply(mk(append(slices.Clone(xs), 0)))
				case "involution":
					ys, isList := ints(base)
					if !isList {
						return nil, domains.Diagnostic(DiagCode, d.Span, "%s: its result on %v is not a constant list", d.Name, xs)
					}
					got, ok = apply(mk(ys))
					input, isValue := v.Eval(mk(xs))
					ok = ok && isValue
					want = input.String()
				}
				if !ok {
					return nil, domains.Diagnostic(DiagCode, d.Span, "%s: the evaluator cannot run it under %s on %v", d.Name, rel, xs)
				}
				if got.String() != want {
					return nil, domains.Diagnostic(DiagCode, d.Span, "%s violates %s on %v: %s, want %s", d.Name, rel, xs, got, want)
				}
				c.Cases++
			}
		}
		out = append(out, c)
	}
	return out, nil
}

func attrArgs(d *core.Decl, name string) []string {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return domains.AttributeArgs(a)
		}
	}
	return nil
}

func isIntList(t *core.Term) bool {
	return t != nil && t.Kind == core.KCon && strings.HasSuffix(t.Name, "List") && len(t.Args) == 1 &&
		t.Args[0].Kind == core.KCon && t.Args[0].Name == "Int"
}

// listCtors finds std::list's constructors in the module.
func listCtors(v *domains.View) (cons, nilName string) {
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "data" || !strings.HasSuffix(d.Name, "List") || len(d.Ctors) != 2 {
			continue
		}
		for _, c := range d.Ctors {
			switch {
			case strings.HasSuffix(c.Name, "Cons"):
				cons = c.Name
			case strings.HasSuffix(c.Name, "Nil"):
				nilName = c.Name
			}
		}
		if cons != "" && nilName != "" {
			return cons, nilName
		}
	}
	return "", ""
}
