package core

import (
	"strconv"
	"unicode"

	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Elaboration of the surface forms of specification.md §1 as amended by
// choices.md C3: layout blocks with `let x ← e` and `pure e`, data parameter
// telescopes, and index terms in type arguments (`Vect (n + 1) a`).

// elabBlock elaborates a block as the let chain it abbreviates: a `let` or
// `let ← ` statement binds the statements after it, an expression statement
// is evaluated for its effect, and the last statement is the value.
func (e *elaborator) elabBlock(k *kenv, x *syntax.Expr) (*Term, error) {
	lets, err := blockLets(x)
	if err != nil {
		return nil, err
	}
	return e.inferExpr(k, lets)
}

// elabBlockChecked elaborates a block against an expected type, which its
// last statement is checked against.
func (e *elaborator) elabBlockChecked(k *kenv, x *syntax.Expr, want *Term) (*Term, error) {
	lets, err := blockLets(x)
	if err != nil {
		return nil, err
	}
	return e.checkExpr(k, lets, want)
}

func blockLets(x *syntax.Expr) (*syntax.Expr, error) {
	if len(x.Args) == 0 {
		return nil, typeError(x.Span, "empty block")
	}
	rest := x.Args[len(x.Args)-1]
	for i := len(x.Args) - 2; i >= 0; i-- {
		s := x.Args[i]
		let := &syntax.Expr{Kind: syntax.ExprLet, Name: "_", Mult: ir.Unrestricted, Value: s, Body: rest,
			Span: ir.Span{File: s.Span.File, Lo: s.Span.Lo, Hi: x.Span.Hi}}
		if s.Kind == syntax.ExprBind || s.Kind == syntax.ExprLet && s.Body == nil {
			let.Name, let.Mult, let.Value = s.Name, s.Mult, s.Value
		}
		rest = let
	}
	return rest, nil
}

// registerDataHeads declares the data families of a module by their
// telescopes and universes, so families, effect parameters and every
// later signature may refer to each other's types.
func (e *elaborator) registerDataHeads(decls []*syntax.Decl) error {
	for _, d := range decls {
		k := e.env()
		var tele []*Binding
		for i := range d.Binders {
			b, err := e.elabBinder(&d.Binders[i], k, map[string]bool{})
			if err != nil {
				return err
			}
			if b.Type == nil {
				return typeError(b.Span, "telescope binder %s of %s needs a type", b.Name, d.Name)
			}
			b.Implicit = false
			tele = append(tele, b)
			k = k.bind(b.Name, b.Type, ir.Erased)
		}
		var sort *Term
		if d.Result != nil {
			var err error
			if sort, err = e.elabType(d.Result, k, map[string]bool{}); err != nil {
				return err
			}
			if _, err := sortOfSort(sort); err != nil {
				return typeError(d.Span, "data %s : %s: the type of a data declaration must be a universe", d.Name, sort)
			}
		}
		decl := &Decl{Kind: "data", Name: d.Name, Params: tele, Result: sort, Span: d.Span, Modifiers: append([]string(nil), d.Modifiers...)}
		e.dataDecls[d.Name] = decl
		e.globals[d.Name] = dataTypeOf(&dataInfo{tele: tele, sort: orType(sort)})
	}
	return nil
}

// registerDataCtors elaborates the constructors of the families
// registerDataHeads declared; their CORE types abstract the parameters
// and the index variables they mention (data.go). Field types may name
// any family and any effect of the module.
func (e *elaborator) registerDataCtors(decls []*syntax.Decl) error {
	for _, d := range decls {
		decl := e.dataDecls[d.Name]
		k := e.env()
		for _, b := range decl.Params {
			k = k.bind(b.Name, b.Type, ir.Erased)
		}
		var raws []*Term
		for i := range d.Ctors {
			c := &d.Ctors[i]
			raw, err := e.elabType(c.Type, k, map[string]bool{})
			if err != nil {
				return err
			}
			raws = append(raws, raw)
		}
		results := make([]*Term, len(raws))
		for i, r := range raws {
			results[i] = ctorResult(r)
		}
		params, _ := classifyTelescope(decl.Params, results)
		for i := range d.Ctors {
			decl.Ctors = append(decl.Ctors, &Ctor{Name: d.Ctors[i].Name, Type: abstractCtor(raws[i], decl.Params, params), Span: d.Ctors[i].Span})
		}
		if decl.Result == nil {
			// The least universe that holds every field.
			level := 0
			if info, ctors, err := dataInfoOf(decl); err == nil {
				for _, cn := range info.ctors {
					ci := ctors[cn]
					ck := e.env()
					for _, b := range append(append([]*Binding(nil), ci.params...), ci.locals...) {
						ck = ck.bind(b.Name, b.Type, ir.Erased)
					}
					for _, f := range ci.fields {
						if s, err := inferSort(ck, f.Type); err == nil && !s.prop && !s.sprop {
							level = max(level, s.level)
						}
						ck = ck.bind(f.Name, f.Type, f.Mult)
					}
				}
			}
			decl.Result = &Term{Kind: KType, Universe: uint32(level)}
		}
		if err := e.env().registerData(decl); err != nil {
			return err
		}
	}
	e.env().registerRecursors()
	return nil
}

func orType(t *Term) *Term {
	if t == nil {
		return &Term{Kind: KType}
	}
	return t
}

// autoImplicits finds the names a signature uses without binding them
// (`(xs : Vect n Int)`) and binds them as erased implicit arguments, in
// order of first use. A name in an argument position of a family gets the
// type of that telescope binder; any other gets Type.
func (e *elaborator) autoImplicits(k *kenv, declared []string, types ...*syntax.TypeExpr) []*Binding {
	var out []*Binding
	seen := map[string]bool{}
	for _, n := range declared {
		seen[n] = true
	}
	scope := map[string]int{} // binders of the Π, Σ and ∀ types being walked
	bound := func(name string) bool {
		if seen[name] || scope[name] > 0 {
			return true
		}
		if _, ok := k.lookup(name); ok {
			return true
		}
		c := e.canon(name)
		if isBuiltinTypeName(c) || name == "()" || name == "Type" || name == "Prop" || name == "SProp" {
			return true
		}
		if _, ok := k.globalType(c); ok {
			return true
		}
		return findOperation(e.kernel.effects, name) != nil
	}
	add := func(name string, ty *Term) {
		if name != "" && !bound(name) && name != "" && unicode.IsLower(rune(name[0])) {
			seen[name] = true
			out = append(out, &Binding{Name: name, Mult: ir.Erased, Type: ty, Implicit: true})
		}
	}
	var walk func(t *syntax.TypeExpr, ty *Term)
	walk = func(t *syntax.TypeExpr, ty *Term) {
		if t == nil {
			return
		}
		if t.Kind == syntax.TypeName && len(t.Args) == 0 {
			if ty == nil {
				ty = &Term{Kind: KType}
			}
			add(t.Name, ty)
			return
		}
		if t.Kind == syntax.TypeName {
			var tele []*Binding
			if d := e.dataDecls[e.canon(t.Name)]; d != nil {
				tele = d.Params
			}
			for i := range t.Args {
				var at *Term
				if i < len(tele) {
					at = tele[i].Type
				}
				walk(&t.Args[i], at)
			}
			return
		}
		switch t.Kind {
		case syntax.TypeParen:
			walk(t.Result, ty)
		case syntax.TypeSum, syntax.TypeOp:
			walk(t.Left, ty)
			walk(t.Right, ty)
		case syntax.TypeRefine:
			walk(t.Left, nil)
		default:
			walk(t.Left, nil)
			walk(t.Right, nil)
			for i := range t.Args {
				walk(&t.Args[i], nil)
			}
			// A binder's name scopes over the binders after it and the
			// result.
			for i := range t.Binders {
				walk(t.Binders[i].Type, nil)
				scope[t.Binders[i].Name]++
			}
			walk(t.Result, nil)
			for i := range t.Binders {
				scope[t.Binders[i].Name]--
			}
		}
	}
	for _, t := range types {
		walk(t, nil)
	}
	return out
}

// isIndexTerm reports whether an elaborated type argument is a term (an
// index such as `n` or `n + 1`) rather than a type.
func isIndexTerm(k *kenv, t *Term) bool {
	switch t.Kind {
	case KLit, KPrim:
		return true
	case KVar:
		b, ok := k.lookup(t.Name)
		return ok && b.Type != nil && b.Type.Kind != KType && b.Type.Kind != KProp && b.Type.Kind != KSProp
	}
	return false
}

// elabTypeSum elaborates `l + r` in a type: the sum of two types, or the
// addition of two index terms.
func (e *elaborator) elabTypeSum(t *syntax.TypeExpr, k *kenv, locals map[string]bool) (*Term, error) {
	left, err := e.elabType(t.Left, k, locals)
	if err != nil {
		return nil, err
	}
	right, err := e.elabType(t.Right, k, locals)
	if err != nil {
		return nil, err
	}
	switch l, r := isIndexTerm(k, left), isIndexTerm(k, right); {
	case l && r:
		return e.indexOp(k, "+", left, right, t.Span), nil
	case l || r:
		return nil, typeError(t.Span, "%s + %s adds a term to a type", left, right)
	}
	out := e.node(KSum, t.Span)
	out.Args = []*Term{left, right}
	return out, nil
}

// elabIndexTerm elaborates an integer literal or an arithmetic operation
// in a type argument.
func (e *elaborator) elabIndexTerm(t *syntax.TypeExpr, k *kenv, locals map[string]bool) (*Term, error) {
	if t.Kind == syntax.TypeLit {
		n, err := strconv.ParseUint(t.Name, 0, 64)
		if err != nil {
			return nil, typeError(t.Span, "index literal %s: %v", t.Name, err)
		}
		out := e.node(KLit, t.Span)
		out.Name, out.Text, out.Value = "int", t.Name, n
		out.Type = con("Nat")
		return out, nil
	}
	left, err := e.elabType(t.Left, k, locals)
	if err != nil {
		return nil, err
	}
	right, err := e.elabType(t.Right, k, locals)
	if err != nil {
		return nil, err
	}
	if !isIndexTerm(k, left) || !isIndexTerm(k, right) {
		return nil, typeError(t.Span, "%s %s %s: index arithmetic needs term operands", left, t.Name, right)
	}
	return e.indexOp(k, t.Name, left, right, t.Span), nil
}

// indexOp builds an arithmetic index term. Its type is Nat when both
// operands are Nat and the operation cannot leave ℕ, Int otherwise.
func (e *elaborator) indexOp(k *kenv, op string, left, right *Term, span ir.Span) *Term {
	out := e.node(KPrim, span)
	out.Name = op
	out.Args = []*Term{left, right}
	out.Type = con("Int")
	if op != "-" && isNatIndex(k, left) && isNatIndex(k, right) {
		out.Type = con("Nat")
	}
	return out
}

func isNatIndex(k *kenv, t *Term) bool {
	switch t.Kind {
	case KLit:
		return true
	case KVar:
		b, ok := k.lookup(t.Name)
		return ok && b.Type != nil && b.Type.Kind == KCon && b.Type.Name == "Nat"
	}
	return t.Type != nil && t.Type.Kind == KCon && t.Type.Name == "Nat"
}
