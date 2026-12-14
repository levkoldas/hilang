// Package typed reads the typed operation arguments of the data-type
// domains (§17.9, §21.5, §22.6, §30.4, §33.4, §34.3, §51.2): std data values
// as constructor trees, with an error at the argument's span when a value
// is not the constant the domain needs.
package typed

import (
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Reader decodes values of one view, reporting under a diagnostic code.
type Reader struct {
	V    *domains.View
	Code string
}

// Ctor is the unqualified constructor name of a constructor value, or "".
func Ctor(v domains.Value) string {
	if v.Kind != domains.VCtor {
		return ""
	}
	return Base(v.Name)
}

// Base is a name without its module path.
func Base(name string) string {
	if i := strings.LastIndex(name, "::"); i >= 0 {
		return name[i+2:]
	}
	return name
}

func (r Reader) fail(v domains.Value, at ir.Span, what string) error {
	span := v.Span
	if span == (ir.Span{}) {
		span = at
	}
	return domains.Diagnostic(r.Code, span, "%s must be a constant %s, found %s", what, kindOf(what), v)
}

func kindOf(what string) string {
	if i := strings.LastIndex(what, " "); i >= 0 {
		return what[i+1:]
	}
	return what
}

// Int reads an Int or Nat constant.
func (r Reader) Int(v domains.Value, at ir.Span, what string) (int64, error) {
	if v.Kind != domains.VInt && v.Kind != domains.VNat {
		return 0, r.fail(v, at, what+" integer")
	}
	return v.Int, nil
}

// Str reads a String constant.
func (r Reader) Str(v domains.Value, at ir.Span, what string) (string, error) {
	if v.Kind != domains.VStr {
		return "", r.fail(v, at, what+" string")
	}
	return v.Str, nil
}

// List reads a std::list List value as its elements.
func (r Reader) List(v domains.Value, at ir.Span, what string) ([]domains.Value, error) {
	var out []domains.Value
	for {
		switch Ctor(v) {
		case "Nil":
			return out, nil
		case "Cons":
			if len(v.Fields) != 2 {
				return nil, r.fail(v, at, what+" list")
			}
			out = append(out, v.Fields[0])
			v = v.Fields[1]
		default:
			return nil, r.fail(v, at, what+" list")
		}
	}
}

// Ints reads a list of Int constants.
func (r Reader) Ints(v domains.Value, at ir.Span, what string) ([]int64, error) {
	xs, err := r.List(v, at, what)
	if err != nil {
		return nil, err
	}
	out := make([]int64, len(xs))
	for i, x := range xs {
		if out[i], err = r.Int(x, at, what+" element"); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Strs reads a list of String constants.
func (r Reader) Strs(v domains.Value, at ir.Span, what string) ([]string, error) {
	xs, err := r.List(v, at, what)
	if err != nil {
		return nil, err
	}
	out := make([]string, len(xs))
	for i, x := range xs {
		if out[i], err = r.Str(x, at, what+" element"); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Field reads a structure field.
func (r Reader) Field(v domains.Value, name string, at ir.Span) (domains.Value, error) {
	f, ok := r.V.Field(v, name)
	if !ok {
		return domains.Value{}, r.fail(v, at, "a structure with field "+name)
	}
	return f, nil
}

// IntField reads an integer structure field.
func (r Reader) IntField(v domains.Value, name string, at ir.Span) (int64, error) {
	f, err := r.Field(v, name, at)
	if err != nil {
		return 0, err
	}
	return r.Int(f, at, name+" integer")
}

// StrField reads a String structure field.
func (r Reader) StrField(v domains.Value, name string, at ir.Span) (string, error) {
	f, err := r.Field(v, name, at)
	if err != nil {
		return "", err
	}
	return r.Str(f, at, name+" string")
}

// Globals returns the parameterless total globals whose result type is
// the std type named typ (qualified), with their values.
func Globals(v *domains.View, typ string) []Global {
	var out []Global
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || len(d.Params) != 0 || d.Result == nil || d.Body == nil || strings.Contains(d.Name, "::") {
			continue
		}
		if head(d.Result) != typ {
			continue
		}
		val, ok := v.Eval(&core.Term{Kind: core.KVar, Name: d.Name, Type: d.Result, Span: d.Span})
		out = append(out, Global{Decl: d, Value: val, Constant: ok})
	}
	return out
}

// Global is a parameterless global and its value.
type Global struct {
	Decl     *core.Decl
	Value    domains.Value
	Constant bool // the value is a closed constant
}

// head is the type constructor of a type term.
func head(t *core.Term) string {
	for t != nil && t.Kind == core.KApp && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t == nil || t.Kind != core.KCon {
		return ""
	}
	return t.Name
}

// Head is the type constructor of a type term (qualified).
func Head(t *core.Term) string { return head(t) }

// Calls returns every application of the global function fn (qualified)
// in the bodies of the module's own declarations, with the declaration.
func Calls(v *domains.View, fn string) []Call {
	var out []Call
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if strings.Contains(d.Name, "::") || d.Body == nil {
			continue
		}
		walk(d.Body, func(t *core.Term) {
			if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar && t.Args[0].Name == fn {
				out = append(out, Call{Decl: d, Term: t})
			}
		})
	}
	return out
}

// Call is an application in a declaration.
type Call struct {
	Decl *core.Decl
	Term *core.Term
}

// Args are the call's runtime arguments: the arguments after the erased
// type arguments (KCon) the elaborator inserted for implicit parameters.
func (c Call) Args() []*core.Term {
	args := c.Term.Args[1:]
	for len(args) > 0 && isType(args[0]) {
		args = args[1:]
	}
	return args
}

func isType(t *core.Term) bool {
	switch t.Kind {
	case core.KCon, core.KPi, core.KType:
		return true
	case core.KApp:
		return len(t.Args) > 0 && isType(t.Args[0]) && t.Args[0].Kind == core.KCon
	}
	return false
}

// Walk visits t and its subterms, parents first.
func Walk(t *core.Term, fn func(*core.Term)) { walk(t, fn) }

func walk(t *core.Term, fn func(*core.Term)) {
	if t == nil {
		return
	}
	fn(t)
	for _, a := range t.Args {
		walk(a, fn)
	}
	for _, c := range t.Cases {
		walk(c.Body, fn)
	}
}

// Rewrite returns a copy of md whose own declarations have every subterm
// t replaced by fn(t) when fn returns a different term (subterms first, so
// fn sees rewritten arguments). Changed declarations and paths are copied;
// the rest is shared. It reports the number of replacements.
func Rewrite(md *core.ModuleData, fn func(*core.Term) *core.Term) (core.ModuleData, int) {
	out := *md
	out.Decls = append([]core.Decl(nil), md.Decls...)
	n := 0
	for i := range out.Decls {
		d := &out.Decls[i]
		if strings.Contains(d.Name, "::") || d.Body == nil {
			continue
		}
		d.Body = rewrite(d.Body, fn, &n)
	}
	return out, n
}

func rewrite(t *core.Term, fn func(*core.Term) *core.Term, n *int) *core.Term {
	if t == nil {
		return nil
	}
	c := t
	copied := false
	for i, a := range t.Args {
		if r := rewrite(a, fn, n); r != a {
			if !copied {
				cp := *t
				cp.Args = append([]*core.Term(nil), t.Args...)
				cp.Cases = append([]*core.Case(nil), t.Cases...)
				c, copied = &cp, true
			}
			c.Args[i] = r
		}
	}
	for i, k := range t.Cases {
		if r := rewrite(k.Body, fn, n); r != k.Body {
			if !copied {
				cp := *t
				cp.Args = append([]*core.Term(nil), t.Args...)
				cp.Cases = append([]*core.Case(nil), t.Cases...)
				c, copied = &cp, true
			}
			nk := *k
			nk.Body = r
			c.Cases[i] = &nk
		}
	}
	if r := fn(c); r != c {
		*n++
		return r
	}
	return c
}

// Applied is the global a term applies (its head variable) and its runtime
// arguments, or "".
func Applied(t *core.Term) (string, []*core.Term) {
	if t == nil || t.Kind != core.KApp || len(t.Args) == 0 || t.Args[0].Kind != core.KVar {
		return "", nil
	}
	return t.Args[0].Name, Call{Term: t}.Args()
}

// Decl finds a declaration by name.
func Decl(md *core.ModuleData, name string) *core.Decl {
	for i := range md.Decls {
		if md.Decls[i].Name == name {
			return &md.Decls[i]
		}
	}
	return nil
}

// Apply is the application of the global fn to the runtime arguments args,
// with its erased (type) parameters given Unit: they are not evaluated, so
// any type stands for them when the view evaluates the application.
func Apply(v *domains.View, fn string, span ir.Span, args ...*core.Term) *core.Term {
	out := []*core.Term{{Kind: core.KVar, Name: fn, Span: span}}
	if d := v.Decl(fn); d != nil {
		for _, p := range d.Params {
			if p == nil || p.Mult != ir.Erased {
				break
			}
			out = append(out, &core.Term{Kind: core.KCon, Name: "Unit", Span: span})
		}
	}
	return &core.Term{Kind: core.KApp, Span: span, Args: append(out, args...)}
}
