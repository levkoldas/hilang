package attest

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
)

// CryptoFn is an @[crypto] function: its secret parameters and its
// reference specification.
type CryptoFn struct {
	Decl    *core.Decl
	Secrets []string
	Spec    string // the reference function, from @[crypto(spec)]
}

// CryptoFunctions reads the module's @[crypto] functions.
func CryptoFunctions(v *domains.View) ([]CryptoFn, error) {
	var out []CryptoFn
	for _, d := range v.Attributed("crypto") {
		f := CryptoFn{Decl: d}
		for _, a := range d.Attributes {
			switch domains.AttributeName(a) {
			case "crypto":
				if args := domains.AttributeArgs(a); len(args) == 1 {
					f.Spec = args[0]
				} else if len(args) > 1 {
					return nil, domains.Diagnostic(DiagCode, d.Span, "@[crypto(spec)] names one reference function")
				}
			case "secret":
				f.Secrets = append(f.Secrets, domains.AttributeArgs(a)...)
			}
		}
		for _, s := range f.Secrets {
			if !slices.ContainsFunc(d.Params, func(b *core.Binding) bool { return b != nil && b.Name == s }) {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[secret(%s)] names no parameter", d.Name, s)
			}
		}
		out = append(out, f)
	}
	return out, nil
}

// variable-time operations: their latency depends on their operands.
var variableTime = map[string]bool{"/": true, "%": true, core.DivUnchecked: true, core.ModUnchecked: true}

// CheckCrypto enforces the crypto mode on every @[crypto] function
// (crypto-verify). Constant time: a value derived from a secret parameter
// (through lets, operators and calls) may not decide a conditional or a
// match, index an array, be an operand of a variable-time division, or be
// passed to a function that is not itself @[crypto]. Functional
// correctness: with @[crypto(spec)] the module must prove a theorem
// equating the function with its reference implementation spec, which the
// kernel checked. Each violation is rejected where it occurs.
func CheckCrypto(v *domains.View, fns []CryptoFn) (map[string]any, error) {
	crypto := map[string]bool{}
	for _, f := range fns {
		crypto[f.Decl.Name] = true
	}
	out := map[string]any{}
	for _, f := range fns {
		tainted := map[string]bool{}
		for _, s := range f.Secrets {
			tainted[s] = true
		}
		var err error
		var dep func(t *core.Term) bool
		dep = func(t *core.Term) bool {
			if t == nil || err != nil {
				return false
			}
			switch t.Kind {
			case core.KVar:
				return tainted[t.Name]
			case core.KLet:
				if len(t.Args) == 2 && len(t.Binds) > 0 && t.Binds[0] != nil {
					if dep(t.Args[0]) {
						tainted[t.Binds[0].Name] = true
					}
					return dep(t.Args[1])
				}
			case core.KIf, core.KMatch:
				if len(t.Args) > 0 && dep(t.Args[0]) {
					err = domains.Diagnostic(DiagCode, t.Args[0].Span, "%s: control flow depends on a secret", f.Decl.Name)
					return false
				}
				any := false
				for _, a := range t.Args[1:] {
					any = dep(a) || any
				}
				for _, k := range t.Cases {
					any = dep(k.Body) || any
				}
				return any
			case core.KPrim:
				if variableTime[t.Name] {
					for _, a := range t.Args {
						if dep(a) {
							err = domains.Diagnostic(DiagCode, t.Span, "%s: a secret is an operand of the variable-time %s", f.Decl.Name, t.Name)
							return false
						}
					}
				}
			case core.KApp:
				if len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
					head := t.Args[0].Name
					if name, args, ok := core.ArrayCall(t); ok {
						if (name == "array_get" || name == "array_set") && len(args) > 1 && dep(args[1]) {
							err = domains.Diagnostic(DiagCode, t.Span, "%s: a secret indexes an array", f.Decl.Name)
							return false
						}
					}
					any := false
					for _, a := range t.Args[1:] {
						if dep(a) {
							any = true
							if v.Decl(head) != nil && !crypto[head] && v.Decl(head).Kind == "fn" {
								err = domains.Diagnostic(DiagCode, t.Span, "%s: a secret is passed to %s, which is not a @[crypto] function", f.Decl.Name, head)
								return false
							}
						}
					}
					return any
				}
			}
			any := false
			for _, a := range t.Args {
				any = dep(a) || any
			}
			for _, k := range t.Cases {
				any = dep(k.Body) || any
			}
			return any
		}
		dep(f.Decl.Body)
		if err != nil {
			return nil, err
		}
		rec := map[string]any{"secrets": f.Secrets, "constant_time": true}
		if f.Spec != "" {
			thm, err := equivalence(v, f.Decl.Name, f.Spec)
			if err != nil {
				return nil, domains.Diagnostic(DiagCode, f.Decl.Span, "%v", err)
			}
			rec["correctness"] = thm
		}
		out[f.Decl.Name] = rec
	}
	return out, nil
}

// equivalence finds a kernel-checked theorem stating fn(…) = spec(…) (or
// the converse) over the same arguments.
func equivalence(v *domains.View, fn, spec string) (string, error) {
	p := core.NewProver(v.Data)
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "theorem" && d.Kind != "lemma" && d.Kind != "law" || d.Proof == nil {
			continue
		}
		goal, _, ok, err := p.Statement(d.Name)
		if err != nil || !ok {
			continue
		}
		l, r, eq := strings.Cut(goal, " = ")
		if !eq {
			continue
		}
		if applies(l, fn) && applies(r, spec) && args(l) == args(r) || applies(l, spec) && applies(r, fn) && args(l) == args(r) {
			if err := p.Check(d.Name); err != nil {
				return "", err
			}
			return d.Name, nil
		}
	}
	return "", fmt.Errorf("%s has no kernel-proved theorem `%s … = %s …` stating it computes its reference implementation", fn, fn, spec)
}

func applies(s, fn string) bool { return strings.HasPrefix(s, fn+"(") && strings.HasSuffix(s, ")") }

func args(s string) string {
	if i := strings.IndexByte(s, '('); i >= 0 {
		return s[i:]
	}
	return ""
}
