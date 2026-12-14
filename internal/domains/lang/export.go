package lang

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// Export is one function of the component interface.
type Export struct {
	Name    string
	Params  []WitParam
	Result  string   // WIT result type, "" for none
	Core    []string // the canonical ABI's flattened core parameters
	Results []string // the flattened core results (empty: through memory)
}

// WitParam is one interface parameter.
type WitParam struct{ Name, Type string }

// witTypes maps CORE types to WIT value types.
var witTypes = map[string]string{"Int": "s64", "Nat": "u64", "Bool": "bool", "String": "string", "Float": "f64"}

// flat is the canonical ABI flattening of a WIT type (Component Model
// canonical ABI: a string is a pointer and a length into linear memory).
var flat = map[string][]string{"s64": {"i64"}, "u64": {"i64"}, "bool": {"i32"}, "f64": {"f64"}, "string": {"i32", "i32"}}

// maxFlatResults is the canonical ABI's limit: wider results return
// through a pointer the caller passes.
const maxFlatResults = 1

func witType(t *core.Term) (string, bool) {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t != nil && t.Kind == core.KComputation && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t == nil || t.Kind != core.KCon || len(t.Args) > 0 {
		return "", false
	}
	if t.Name == "Unit" {
		return "", true
	}
	w, ok := witTypes[t.Name]
	return w, ok
}

// witName is the kebab-case WIT identifier of a HILANG name.
func witName(s string) string {
	var b strings.Builder
	for i, r := range s {
		switch {
		case r >= 'A' && r <= 'Z':
			if i > 0 {
				b.WriteByte('-')
			}
			b.WriteRune(r - 'A' + 'a')
		case r == '_':
			b.WriteByte('-')
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

// Exports computes the component interface of the module's `@[export]`
// functions ("component-export"): each parameter and the result must have
// a WIT type (Int s64, Nat u64, Bool bool, Float f64, String string; Unit
// is no result), and each function gets its canonical ABI core signature.
func Exports(v *domains.View) ([]Export, error) {
	var out []Export
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if !hasAttr(d, "export") {
			continue
		}
		if d.Kind != "fn" {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: only functions are exported", d.Name)
		}
		e := Export{Name: witName(d.Name)}
		for _, p := range d.Params {
			if p.Mult == 0 {
				return nil, domains.Diagnostic(DiagCode, p.Span, "%s: exported functions take no type parameters", d.Name)
			}
			w, ok := witType(p.Type)
			if !ok || w == "" {
				return nil, domains.Diagnostic(DiagCode, p.Span, "%s: parameter %s has type %s, which has no WIT type", d.Name, p.Name, p.Type)
			}
			e.Params = append(e.Params, WitParam{witName(p.Name), w})
			e.Core = append(e.Core, flat[w]...)
		}
		w, ok := witType(d.Result)
		if !ok {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: result type %s has no WIT type", d.Name, d.Result)
		}
		e.Result = w
		if r := flat[w]; len(r) > maxFlatResults {
			e.Core = append(e.Core, "i32") // the return area
		} else {
			e.Results = r
		}
		out = append(out, e)
	}
	slices.SortFunc(out, func(a, b Export) int { return strings.Compare(a.Name, b.Name) })
	return out, nil
}

// WIT renders the interface and world of the exports.
func WIT(module string, exports []Export) string {
	pkg := witName(strings.ReplaceAll(module, "::", "-"))
	var b strings.Builder
	fmt.Fprintf(&b, "package hilang:%s;\n\ninterface exports {\n", pkg)
	for _, e := range exports {
		ps := make([]string, len(e.Params))
		for i, p := range e.Params {
			ps[i] = p.Name + ": " + p.Type
		}
		fmt.Fprintf(&b, "  %s: func(%s)", e.Name, strings.Join(ps, ", "))
		if e.Result != "" {
			fmt.Fprintf(&b, " -> %s", e.Result)
		}
		b.WriteString(";\n")
	}
	fmt.Fprintf(&b, "}\n\nworld %s {\n  export exports;\n}\n", pkg)
	return b.String()
}

// ParseWIT reads back the functions of an interface WIT rendered, so an
// emitted interface is validated against the exports it describes.
func ParseWIT(text string) ([]Export, error) {
	_, body, ok := strings.Cut(text, "interface exports {\n")
	if !ok {
		return nil, fmt.Errorf("wit: no exports interface")
	}
	body, _, ok = strings.Cut(body, "\n}")
	if !ok {
		return nil, fmt.Errorf("wit: unterminated interface")
	}
	var out []Export
	for _, line := range strings.Split(body, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		name, rest, ok := strings.Cut(strings.TrimSuffix(line, ";"), ": func(")
		if !ok {
			return nil, fmt.Errorf("wit: bad function %q", line)
		}
		params, result, ok := strings.Cut(rest, ")")
		if !ok {
			return nil, fmt.Errorf("wit: bad function %q", line)
		}
		e := Export{Name: name, Result: strings.TrimPrefix(strings.TrimSpace(result), "-> ")}
		if params != "" {
			for _, p := range strings.Split(params, ", ") {
				n, ty, ok := strings.Cut(p, ": ")
				if !ok {
					return nil, fmt.Errorf("wit: bad parameter %q", p)
				}
				if _, known := flat[ty]; !known {
					return nil, fmt.Errorf("wit: unknown type %q", ty)
				}
				e.Params = append(e.Params, WitParam{n, ty})
			}
		}
		out = append(out, e)
	}
	return out, nil
}

// SameSignatures reports whether two export lists name the same functions
// with the same parameter and result types.
func SameSignatures(a, b []Export) bool {
	return slices.EqualFunc(a, b, func(x, y Export) bool {
		return x.Name == y.Name && x.Result == y.Result && slices.Equal(x.Params, y.Params)
	})
}
