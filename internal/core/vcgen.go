package core

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/ir"
)

// Verification conditions.
//
// The kernel does not trust refinements recorded on terms: Check derives
// every refinement obligation of a declaration from its CORE body here and
// requires a certificate for each, proved under hypotheses this generator
// also derives. The elaborator runs the same generator to produce the
// certificates, so both sides agree on every goal and hypothesis text.
//
// Hypotheses (the logical context) come from parameter refinements and
// `requires`, let definitions, the conditions of enclosing branches (both
// polarities), match patterns (literal cases and the cases they skip,
// constructor equations, field refinements) and the refinements and
// `ensures` of callees' results. Obligations arise wherever a value meets
// a refinement: a declaration's result type and `ensures` (pushed into
// branches), call arguments against the callee's parameter refinements
// and `requires` (arguments substituted for parameters), refined let
// binders, casts, `assume`, and Nat-typed subtractions. Nat is the
// refinement {v : Int | v ≥ 0}.
//
// Values are polynomials over atoms (see logic.go). A call to a
// deterministic function f is the atom f(args); any other opaque value is a
// fresh atom, named uniquely within the declaration. Int atoms may be
// assumed in [−2^63, 2^63) (checked arithmetic returns exact results or
// traps); the wrapping operators are modelled exactly. A Float value is
// its bits and its operations and comparisons those of the logic's Float
// sort (floats.go).

// VC is one verification condition.
type VC struct {
	Kind string
	Decl string
	Goal string
	Hyps []string
	Ints []string // Int atoms whose range facts may be assumed
	Span ir.Span
	Err  error // the obligation cannot be stated
}

// lctx is the logical context at a program point. It is persistent: every
// extension copies what it changes.
type lctx struct {
	hyps  []string
	ints  []string
	names map[string]*LinExpr // program variable → its value
	k     *kenv               // program variable types
}

func (c *lctx) with(fs ...*Formula) *lctx {
	n := *c
	n.hyps = slices.Clip(c.hyps)
	for _, f := range fs {
		if f == nil || f.Kind == FormTrue {
			continue
		}
		if text, err := canonText(f); err == nil {
			n.hyps = append(n.hyps, text)
		}
	}
	return &n
}

func (c *lctx) withInts(names ...string) *lctx {
	if len(names) == 0 {
		return c
	}
	n := *c
	n.ints = append(slices.Clip(c.ints), names...)
	return &n
}

func (c *lctx) bind(name string, val *LinExpr, ty *Term) *lctx {
	n := *c
	n.names = make(map[string]*LinExpr, len(c.names)+1)
	for k, v := range c.names {
		n.names[k] = v
	}
	n.names[name] = val
	if ty == nil {
		ty = unitType()
	}
	n.k = c.k.bind(name, ty, ir.Unrestricted)
	return &n
}

// sym is what the generator knows about a value.
type sym struct {
	lin   *LinExpr
	facts []*Formula
	ints  []string
	cond  *Formula // the proposition a Bool value denotes, when known
	never bool     // evaluation does not return
}

type pred struct {
	v string
	f *Formula
}

// vcgen generates the verification conditions of one module.
type vcgen struct {
	env   *kenv
	decls *track.Table[*Decl]
	decl  string
	out   []VC
	fresh int
	used  map[string]bool
	// natSub, when set, decides the type of a subtraction of Nat
	// operands (the elaborator's typing hook).
	natSub func(ctx *lctx, t *Term, a, b *LinExpr)
}

func newVCGen(env *kenv, decls *track.Table[*Decl]) *vcgen {
	return &vcgen{env: env, decls: decls}
}

func (g *vcgen) freshAtom(base string) string {
	if base == "" || strings.ContainsAny(base, "() *,") {
		base = "t"
	}
	for {
		g.fresh++
		name := base + "$" + strconv.Itoa(g.fresh)
		if !g.used[name] {
			g.used[name] = true
			return name
		}
	}
}

// typeBase strips computation, grade and multiplicity wrappers.
func typeBase(t *Term) *Term {
	for t != nil {
		switch t.Kind {
		case KComputation, KGradeAnn, KMult:
			if len(t.Args) == 0 {
				return t
			}
			t = t.Args[0]
		default:
			return t
		}
	}
	return t
}

// predsOf lists the refinement predicates of a type, outermost first.
func predsOf(t *Term) []pred {
	var out []pred
	for t = typeBase(t); t != nil; t = typeBase(t) {
		switch {
		case t.Kind == KRefine && len(t.Args) > 0 && t.Formula != nil:
			v := t.Name
			if v == "" || v == "_" {
				v = "v"
			}
			out = append(out, pred{v: v, f: t.Formula})
			t = t.Args[0]
			continue
		case t.Kind == KCon && t.Name == "Nat":
			out = append(out, pred{v: "v", f: atomF(linAtom("v"), CompGe, &LinExpr{})})
		}
		return out
	}
	return out
}

// valueBase is the base a value of type t has: refinements erased and Nat
// widened to Int.
func valueBase(t *Term) *Term {
	t = typeBase(t)
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = typeBase(t.Args[0])
	}
	if t != nil && t.Kind == KCon && t.Name == "Nat" {
		return con("Int")
	}
	return t
}

func isIntType(t *Term) bool {
	b := valueBase(t)
	return b != nil && b.Kind == KCon && b.Name == "Int"
}

func isNatType(t *Term) bool {
	t = typeBase(t)
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = typeBase(t.Args[0])
	}
	return t != nil && t.Kind == KCon && t.Name == "Nat"
}

// natOperand reports whether an elaborated operand is a natural number:
// Nat-typed, or a non-negative literal.
func natOperand(t *Term) bool {
	if t.Kind == KLit && (t.Name == "int" || t.Name == "") {
		n, err := parseNum(t.Text)
		return err == nil && n >= 0
	}
	return isNatType(t.Type)
}

func isBoolType(t *Term) bool {
	b := valueBase(t)
	return b != nil && b.Kind == KCon && b.Name == "Bool"
}

// instantiate states each predicate of preds about val, with the given
// parameter substitution.
func instPreds(preds []pred, val *LinExpr, sub map[string]*LinExpr) ([]*Formula, error) {
	out := make([]*Formula, 0, len(preds))
	for _, p := range preds {
		m := make(map[string]*LinExpr, len(sub)+1)
		for k, v := range sub {
			m[k] = v
		}
		m[p.v] = val
		f, err := substFormula(p.f, m)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, nil
}

func (g *vcgen) emit(ctx *lctx, kind string, goal *Formula, span ir.Span, err error) {
	vc := VC{Kind: kind, Decl: g.decl, Span: span, Err: err}
	if err == nil {
		if trivial(goal) {
			return
		}
		vc.Goal, vc.Err = canonText(goal)
	}
	seen := make(map[string]bool, len(ctx.hyps))
	for _, h := range ctx.hyps {
		if !seen[h] {
			seen[h] = true
			vc.Hyps = append(vc.Hyps, h)
		}
	}
	ints := slices.Clone(ctx.ints)
	sort.Strings(ints)
	vc.Ints = slices.Compact(ints)
	g.out = append(g.out, vc)
}

// paramContext is the context at a declaration's entry.
func (g *vcgen) paramContext(d *Decl) *lctx {
	ctx := &lctx{names: map[string]*LinExpr{}, k: g.env}
	g.used = map[string]bool{}
	for _, b := range d.Params {
		g.used[b.Name] = true
	}
	for _, b := range d.Params {
		val := linAtom(b.Name)
		ctx = ctx.bind(b.Name, val, b.Type)
		if fs, err := instPreds(predsOf(b.Type), val, nil); err == nil {
			ctx = ctx.with(fs...)
		}
		if isIntType(b.Type) {
			ctx = ctx.withInts(b.Name)
		}
	}
	for _, c := range d.Contracts {
		if c.Kind == "requires" && c.Formula != nil {
			ctx = ctx.with(c.Formula)
		}
	}
	return ctx
}

// declVCs generates the conditions of one declaration.
func (g *vcgen) declVCs(d *Decl) []VC {
	g.out, g.fresh, g.decl = nil, 0, d.Name
	ctx := g.paramContext(d)
	for _, c := range d.Clauses {
		// A handler clause runs with its operation's arguments and the
		// continuation k; what it calls must still meet its callees'
		// preconditions.
		cctx := ctx.bind("k", linAtom(g.freshAtom("k")), con("Continuation"))
		for _, p := range c.Patterns {
			names := make([]string, 0)
			for n := range patternNames(p) {
				names = append(names, n)
			}
			sort.Strings(names)
			for _, n := range names {
				cctx = cctx.bind(n, linAtom(g.freshAtom(n)), nil)
			}
		}
		g.check(cctx, c.Body, nil, "result", nil)
	}
	if d.Body == nil {
		return g.out
	}
	var ensures []pred
	for _, c := range d.Contracts {
		if c.Kind == "ensures" && c.Formula != nil {
			ensures = append(ensures, pred{v: "result", f: c.Formula})
		}
	}
	g.check(ctx, d.Body, d.Result, "result", ensures)
	return g.out
}

// check walks t, whose value must have type want (its refinements, and
// those of the components of sums, pairs and functions it builds) and
// satisfy the ensures predicates; the expectation is pushed into branches
// as the kernel's bidirectional checker pushes the type.
func (g *vcgen) check(ctx *lctx, t *Term, want *Term, kind string, ensures []pred) {
	if t == nil {
		return
	}
	switch t.Kind {
	case KIf:
		if len(t.Args) == 3 {
			c := g.eval(ctx, t.Args[0])
			if c.never {
				return
			}
			base := ctx.with(c.facts...).withInts(c.ints...)
			cond := c.cond
			if cond == nil && c.lin != nil {
				// A Bool the comparisons do not give (a call, a nested
				// if): the then branch runs where it is true (non-zero).
				cond = atomF(cloneLin(c.lin), CompNe, linConstant(0))
			}
			if cond != nil {
				g.check(base.with(cond), t.Args[1], want, kind, ensures)
				g.check(base.with(negateFormula(cond)), t.Args[2], want, kind, ensures)
			} else {
				g.check(base, t.Args[1], want, kind, ensures)
				g.check(base, t.Args[2], want, kind, ensures)
			}
			return
		}
	case KMatch:
		if len(t.Args) > 0 {
			s := g.eval(ctx, t.Args[0])
			if s.never {
				return
			}
			base := ctx.with(s.facts...).withInts(s.ints...)
			scrutTy := g.typeOf(ctx, t.Args[0])
			var lits []int64
			for _, c := range t.Cases {
				cctx, absurd := g.patternContext(base, s.lin, c.Pattern, scrutTy, lits)
				if !absurd {
					g.check(cctx, c.Body, want, kind, ensures)
				}
				if c.Pattern != nil && c.Pattern.Kind == PatLiteral {
					if n, err := parseNum(c.Pattern.Lit); err == nil {
						lits = append(lits, n)
					}
				}
			}
			return
		}
	case KLet:
		if inner, ok := g.bindLet(ctx, t); ok {
			g.check(inner, t.Args[1], want, kind, ensures)
		}
		return
	}
	if len(ensures) == 0 && g.structural(ctx, t, want, kind) {
		return
	}
	s := g.eval(ctx, t)
	if s.never {
		return
	}
	at := ctx.with(s.facts...).withInts(s.ints...)
	g.establish(at, s.lin, predsOf(want), kind, t.Span)
	g.establish(at, s.lin, ensures, "ensures", t.Span)
}

func (g *vcgen) establish(at *lctx, val *LinExpr, preds []pred, kind string, span ir.Span) {
	for _, p := range preds {
		fs, err := instPreds([]pred{p}, val, nil)
		if err != nil {
			g.emit(at, kind, nil, span, err)
			continue
		}
		g.emit(at, kind, fs[0], span, nil)
	}
}

// structural checks a value built against a structured type component by
// component: an injection against a sum, a pair against a product, a λ
// against a Π (under its domain's refinements). It reports whether t had
// such a shape.
func (g *vcgen) structural(ctx *lctx, t *Term, want *Term, kind string) bool {
	w := whnfType(ctx.k, unwrapComputation(want))
	if w == nil {
		return false
	}
	switch {
	case (t.Kind == KInl || t.Kind == KInr) && w.Kind == KSum && len(w.Args) == 2 && len(t.Args) > 0:
		i := 0
		if t.Kind == KInr {
			i = 1
		}
		g.check(ctx, t.Args[0], w.Args[i], kind, nil)
		return true
	case t.Kind == KProd && w.Kind == KSigma && len(t.Args) == 2:
		first, second, ok := pairTypes(w, t.Args[0])
		if !ok {
			return false
		}
		g.check(ctx, t.Args[0], first, kind, nil)
		g.check(ctx, t.Args[1], second, kind, nil)
		return true
	case t.Kind == KLam && w.Kind == KPi && len(t.Args) > 0:
		inner := ctx
		cur := w
		for _, b := range t.Binds {
			cur = whnfType(inner.k, cur)
			if cur == nil || cur.Kind != KPi || len(cur.Binds) == 0 {
				return false
			}
			pb := cur.Binds[0]
			name := b.Name
			if g.used[name] {
				name = g.freshAtom(b.Name)
			}
			g.used[name] = true
			val := linAtom(name)
			inner = inner.bind(b.Name, val, pb.Type)
			if fs, err := instPreds(predsOf(pb.Type), val, nil); err == nil {
				inner = inner.with(fs...)
			}
			if isIntType(pb.Type) {
				inner = inner.withInts(name)
			}
			next := cur.Args[0]
			if len(cur.Binds) > 1 {
				rest := *cur
				rest.Binds = cur.Binds[1:]
				next = &rest
			}
			if pb.Name != "" && pb.Name != "_" && pb.Name != b.Name {
				next = substTerm(next, pb.Name, &Term{Kind: KVar, Name: b.Name})
			}
			cur = next
		}
		g.check(inner, t.Args[0], cur, kind, nil)
		return true
	}
	return false
}

// bindLet extends ctx with a let's definition; ok is false when the
// bound value never returns.
func (g *vcgen) bindLet(ctx *lctx, t *Term) (*lctx, bool) {
	if len(t.Args) < 2 || len(t.Binds) == 0 {
		return ctx, false
	}
	b := t.Binds[0]
	v := g.eval(ctx, t.Args[0])
	if v.never {
		return ctx, false
	}
	inner := ctx.with(v.facts...).withInts(v.ints...)
	if preds := predsOf(b.Type); len(preds) != 0 {
		fs, err := instPreds(preds, v.lin, nil)
		if err != nil {
			g.emit(inner, "let", nil, t.Span, err)
		} else {
			for _, f := range fs {
				g.emit(inner, "let", f, t.Span, nil)
			}
			inner = inner.with(fs...)
		}
	}
	ty := b.Type
	if ty == nil {
		ty = t.Args[0].Type
	}
	return inner.bind(b.Name, v.lin, ty), true
}

// typeOf is the kernel's type of a term (never the recorded one).
func (g *vcgen) typeOf(ctx *lctx, t *Term) *Term {
	if t.Kind == KVar {
		if b, ok := ctx.k.lookup(t.Name); ok {
			return b.Type
		}
	}
	if ty, err := infer(ctx.k, t); err == nil {
		return ty
	}
	return nil
}

// patternContext is the context inside a match arm.
func (g *vcgen) patternContext(ctx *lctx, scrut *LinExpr, p *Pattern, scrutTy *Term, earlier []int64) (*lctx, bool) {
	if p != nil && p.Kind == PatLiteral {
		// scrut = n implies scrut ≠ m for every earlier literal m ≠ n, so
		// only a repeated literal needs them: its arm is unreachable.
		// Leaving the implied facts out keeps a k-arm literal match
		// linear in k rather than quadratic.
		if n, err := parseNum(p.Lit); err == nil {
			if slices.Contains(earlier, n) {
				return ctx, true
			}
			return ctx.with(atomF(scrut, CompEq, linConstant(n))), false
		}
	}
	if len(earlier) > 0 {
		ne := make([]*Formula, len(earlier))
		for i, n := range earlier {
			ne[i] = atomF(scrut, CompNe, linConstant(n))
		}
		ctx = ctx.with(ne...)
	}
	if p == nil {
		return ctx, false
	}
	absurd := false
	// Only constructor fields have trusted types (the constructor's
	// signature, instantiated by the scrutinee's type); the scrutinee's own
	// facts are already in ctx.
	// sub maps the variables of the enclosing constructor pattern to their
	// values: a field's refinement may mention earlier fields.
	var bindPat func(c *lctx, p *Pattern, val *LinExpr, ty *Term, trusted bool, sub map[string]*LinExpr) *lctx
	bindPat = func(c *lctx, p *Pattern, val *LinExpr, ty *Term, trusted bool, sub map[string]*LinExpr) *lctx {
		switch p.Kind {
		case PatLiteral:
			if n, err := parseNum(p.Lit); err == nil {
				return c.with(atomF(val, CompEq, linConstant(n)))
			}
		case PatVar:
			if trusted {
				if fs, err := instPreds(predsOf(ty), val, sub); err == nil {
					c = c.with(fs...)
				}
			}
			c = c.bind(p.Name, val, ty)
		case PatCtor:
			if len(p.Args) == 0 {
				return c.with(atomF(val, CompEq, linAtom(p.Name)))
			}
			info, err := ctorCase(c.k, ty, p)
			if err != nil {
				return c
			}
			absurd = absurd || info.absurd
			vals := make([]*LinExpr, len(p.Args))
			for i, a := range p.Args {
				base := "f"
				if a.Kind == PatVar {
					base = a.Name
				}
				name := g.freshAtom(base)
				vals[i] = linAtom(name)
				if isIntType(info.binds[i].typ) {
					c = c.withInts(name)
				}
			}
			c = c.with(atomF(val, CompEq, linAtom(appKey(p.Name, vals[p.Implicit:]))))
			fieldSub := map[string]*LinExpr{}
			for i, a := range p.Args {
				if a.Kind == PatVar {
					fieldSub[a.Name] = vals[i]
				}
			}
			for i, a := range p.Args {
				c = bindPat(c, a, vals[i], info.binds[i].typ, true, fieldSub)
			}
			if data := info.ctor.data; data.structure {
				// A structure's projections read its fields (the kernel
				// admits them only in the generated form).
				for i, f := range info.ctor.fields {
					if isIntType(info.binds[p.Implicit+i].typ) {
						proj := linAtom(appKey(data.name+"."+f.Name, []*LinExpr{val}))
						c = c.with(atomF(proj, CompEq, vals[p.Implicit+i]))
					}
				}
			}
			// The index equations of the arm.
			for _, d := range info.defs {
				if !isIntType(d.typ) {
					continue
				}
				lhs := g.eval(c, &Term{Kind: KVar, Name: d.name})
				rhs := g.eval(c, d.value)
				c = c.with(atomF(lhs.lin, CompEq, rhs.lin))
			}
			for _, f := range info.facts {
				sub := map[string]*LinExpr{}
				vars := map[string]bool{}
				formulaVars(f, vars)
				for x := range vars {
					sub[x] = g.eval(c, &Term{Kind: KVar, Name: x}).lin
				}
				if g2, err := substFormula(f, sub); err == nil {
					c = c.with(g2)
				}
			}
			c.k = caseContext(c.k, info)
		case PatTuple, PatInl, PatInr:
			st := whnfType(c.k, ty)
			var comps []*Term
			switch {
			case st != nil && st.Kind == KSum && len(st.Args) == 2 && p.Kind == PatInl:
				comps = st.Args[:1]
			case st != nil && st.Kind == KSum && len(st.Args) == 2 && p.Kind == PatInr:
				comps = st.Args[1:]
			case p.Kind == PatTuple && len(p.Args) == 2:
				var fst *Term
				if a := p.Args[0]; a.Kind == PatVar && a.Name != "" {
					fst = &Term{Kind: KVar, Name: a.Name}
				}
				if first, second, ok := pairTypes(st, fst); ok {
					comps = []*Term{first, second}
				}
			}
			// A dependent component's refinement mentions the earlier
			// components by their pattern variables.
			vals := make([]*LinExpr, len(p.Args))
			fieldSub := map[string]*LinExpr{}
			for i, a := range p.Args {
				base := "f"
				if a.Kind == PatVar {
					base = a.Name
				}
				name := g.freshAtom(base)
				vals[i] = linAtom(name)
				if a.Kind == PatVar && a.Name != "" {
					fieldSub[a.Name] = vals[i]
				}
				if i < len(comps) && isIntType(comps[i]) {
					c = c.withInts(name)
				}
			}
			for i, a := range p.Args {
				var at *Term
				if i < len(comps) {
					at = comps[i]
				}
				c = bindPat(c, a, vals[i], at, true, fieldSub)
			}
		}
		return c
	}
	out := bindPat(ctx, p, scrut, scrutTy, false, nil)
	return out, absurd
}

func (g *vcgen) opaque(t *Term, ty *Term) sym {
	name := g.freshAtom("t")
	s := sym{lin: linAtom(name)}
	if isIntType(ty) {
		s.ints = []string{name}
	}
	if fs, err := instPreds(predsOfFacts(ty), s.lin, nil); err == nil {
		s.facts = fs
	}
	return s
}

// predsOfFacts are the facts every value of type t satisfies without
// trusting a recorded refinement: Nat-ness is structural only for values
// the kernel typed as Nat, so opaque values get none.
func predsOfFacts(*Term) []pred { return nil }

// merge combines the facts of operands into s.
func merge(s sym, parts ...sym) sym {
	for _, p := range parts {
		s.facts = append(s.facts, p.facts...)
		s.ints = append(s.ints, p.ints...)
		s.never = s.never || p.never
	}
	return s
}

// eval walks t, emitting the conditions inside it, and describes its value.
func (g *vcgen) eval(ctx *lctx, t *Term) sym {
	if t == nil {
		return sym{lin: linConstant(0)}
	}
	switch t.Kind {
	case KLit:
		switch t.Name {
		case "bool":
			if t.Text == "true" {
				return sym{lin: linConstant(1), cond: &Formula{Kind: FormTrue}}
			}
			return sym{lin: linConstant(0), cond: &Formula{Kind: FormFalse}}
		case "int", "":
			if n, err := parseNum(t.Text); err == nil {
				return sym{lin: linConstant(n)}
			}
		case "string":
			return sym{lin: linAtom(stringAtom(t.Text))} // theories.go
		case "char":
			return sym{lin: linConstant(int64(t.Value))} // a Char is its code point
		case "float":
			if bits, err := floatLiteral(t.Text); err == nil {
				return sym{lin: linConstant(bits)} // a Float is its bits (floats.go)
			}
		}
		return g.opaque(t, nil)
	case KUnit:
		return sym{lin: linConstant(0)}
	case KVar:
		if v, ok := ctx.names[t.Name]; ok {
			return sym{lin: cloneLin(v)}
		}
		if _, ok := ctx.k.lookup(t.Name); ok {
			return sym{lin: linAtom(t.Name)}
		}
		if g.env.ctors.At(t.Name) != nil {
			return sym{lin: linAtom(t.Name)}
		}
		if ty, ok := g.env.globalType(t.Name); ok && ty != nil && typeBase(ty).Kind != KPi {
			// A parameterless function: a call without arguments.
			return g.callType(ctx, t, t.Name, ty, nil)
		}
		return g.opaque(t, nil)
	case KProj:
		if len(t.Args) == 1 && (t.Value == 1 || t.Value == 2) {
			return g.projection(ctx, t)
		}
	case KPrim:
		return g.prim(ctx, t)
	case KApp:
		return g.app(ctx, t)
	case KLet:
		inner, ok := g.bindLet(ctx, t)
		if !ok {
			return sym{never: true}
		}
		s := g.eval(inner, t.Args[1])
		// The definitions in scope are part of what is known of the value.
		s.facts = append(hypFormulas(inner.hyps[len(ctx.hyps):]), s.facts...)
		s.ints = append(slices.Clone(inner.ints[len(ctx.ints):]), s.ints...)
		return s
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		c := g.eval(ctx, t.Args[0])
		if c.never {
			return sym{never: true}
		}
		base := ctx.with(c.facts...).withInts(c.ints...)
		thenCtx, elseCtx := base.with(c.cond), base
		if c.cond != nil {
			elseCtx = base.with(negateFormula(c.cond))
		}
		a := g.eval(thenCtx, t.Args[1])
		b := g.eval(elseCtx, t.Args[2])
		r := g.opaque(t, t.Type)
		r = merge(r, sym{facts: c.facts, ints: c.ints})
		r.ints = append(r.ints, a.ints...)
		r.ints = append(r.ints, b.ints...)
		arm := func(cond *Formula, s sym) *Formula {
			if s.never {
				return nil
			}
			return conj(append([]*Formula{cond, atomF(r.lin, CompEq, s.lin)}, s.facts...)...)
		}
		var notCond *Formula
		if c.cond != nil {
			notCond = negateFormula(c.cond)
		}
		switch {
		case a.never && b.never:
			return sym{never: true}
		default:
			r.facts = append(r.facts, disj(arm(c.cond, a), arm(notCond, b)))
		}
		return r
	case KMatch:
		if len(t.Args) == 0 {
			break
		}
		s := g.eval(ctx, t.Args[0])
		if s.never {
			return sym{never: true}
		}
		base := ctx.with(s.facts...).withInts(s.ints...)
		r := g.opaque(t, t.Type)
		r = merge(r, sym{facts: s.facts, ints: s.ints})
		scrutTy := g.typeOf(ctx, t.Args[0])
		var lits []int64
		var arms []*Formula
		allNever := true
		for _, c := range t.Cases {
			cctx, absurd := g.patternContext(base, s.lin, c.Pattern, scrutTy, lits)
			if absurd {
				continue
			}
			b := g.eval(cctx, c.Body)
			if c.Pattern != nil && c.Pattern.Kind == PatLiteral {
				if n, err := parseNum(c.Pattern.Lit); err == nil {
					lits = append(lits, n)
				}
			}
			if b.never {
				continue
			}
			allNever = false
			local := hypFormulas(cctx.hyps[len(base.hyps):])
			arms = append(arms, conj(append(append(local, atomF(r.lin, CompEq, b.lin)), b.facts...)...))
			r.ints = append(r.ints, cctx.ints[len(base.ints):]...)
			r.ints = append(r.ints, b.ints...)
		}
		if allNever && len(t.Cases) > 0 {
			return sym{never: true}
		}
		if len(arms) > 0 {
			r.facts = append(r.facts, disj(arms...))
		}
		return r
	case KPerform:
		var parts []sym
		for _, a := range t.Args {
			parts = append(parts, g.eval(ctx, a))
		}
		op := findOperation(g.env.effects, effectLabelName(t.Name))
		if t.Name == "throw" {
			return sym{never: true}
		}
		r := g.opaque(t, t.Type)
		if op != nil && op.Type != nil {
			// The operation's declared result type is its specification,
			// as a function's is; handlers are held to it.
			sub := map[string]*LinExpr{}
			if pi := typeBase(op.Type); pi != nil && pi.Kind == KPi {
				for i, b := range pi.Binds {
					if i < len(parts) && b.Name != "" && b.Name != "_" {
						sub[b.Name] = parts[i].lin
					}
				}
			}
			if fs, err := instPreds(predsOf(resultTypeOf(op.Type)), r.lin, sub); err == nil {
				r.facts = append(r.facts, fs...)
			}
		}
		return merge(r, parts...)
	case KCast:
		if len(t.Args) != 2 {
			break
		}
		s := g.eval(ctx, t.Args[0])
		if s.never {
			return s
		}
		at := ctx.with(s.facts...).withInts(s.ints...)
		fs, err := instPreds(predsOf(t.Args[1]), s.lin, nil)
		if err != nil {
			g.emit(at, "cast", nil, t.Span, err)
			return s
		}
		for _, f := range fs {
			g.emit(at, "cast", f, t.Span, nil)
		}
		s.facts = append(s.facts, fs...)
		return s
	case KAssume:
		if t.Formula == nil {
			g.emit(ctx, "assume", nil, t.Span, fmt.Errorf("assume states no formula"))
			return sym{lin: linConstant(0)}
		}
		g.emit(ctx, "assume", t.Formula, t.Span, nil)
		return sym{lin: linConstant(0)}
	case KLam:
		inner := ctx
		for _, b := range t.Binds {
			name := b.Name
			if g.used[name] {
				name = g.freshAtom(b.Name)
			}
			g.used[name] = true
			val := linAtom(name)
			inner = inner.bind(b.Name, val, b.Type)
			if fs, err := instPreds(predsOf(b.Type), val, nil); err == nil {
				inner = inner.with(fs...)
			}
			if isIntType(b.Type) {
				inner = inner.withInts(name)
			}
		}
		if len(t.Args) > 0 {
			g.check(inner, t.Args[0], nil, "result", nil)
		}
		return g.opaque(t, nil)
	case KNewRegion, KBorrow:
		if len(t.Args) != 1 {
			break
		}
		inner := ctx
		if len(t.Binds) > 0 {
			name := g.freshAtom(t.Binds[0].Name)
			inner = inner.bind(t.Binds[0].Name, linAtom(name), t.Binds[0].Type)
		}
		return g.eval(inner, t.Args[0])
	case KAtomic:
		if len(t.Args) == 1 {
			return g.eval(ctx, t.Args[0])
		}
	case KHandle:
		var parts []sym
		for _, a := range t.Args {
			s := g.eval(ctx, a)
			s.never = false // a handler may catch what its body throws
			parts = append(parts, s)
		}
		r := g.opaque(t, t.Type)
		for _, p := range parts {
			r.ints = append(r.ints, p.ints...)
		}
		return r
	}
	var parts []sym
	for _, a := range t.Args {
		parts = append(parts, g.eval(ctx, a))
	}
	return merge(g.opaque(t, t.Type), parts...)
}

func hypFormulas(texts []string) []*Formula {
	out := make([]*Formula, 0, len(texts))
	for _, h := range texts {
		if f, err := decodeFormula(h); err == nil {
			out = append(out, f)
		}
	}
	return out
}

var compOps = map[string]CompOp{
	"≤": CompLe, "<=": CompLe, "<": CompLt, "=": CompEq, "==": CompEq, "≡": CompEq,
	"≠": CompNe, "!=": CompNe, "≥": CompGe, ">=": CompGe, ">": CompGt,
}

// Names of the CORE arithmetic primitives (choices.md C1).
const (
	PrimAddWrap = "+%"
	PrimSubWrap = "-%"
	PrimMulWrap = "*%"
)

// wrapModulus is the atom $P = 2^63; the wrapping operators subtract or add
// 2·$P = 2^64.
const wrapModulus = "$P"

func wrapModulusFact() *Formula {
	return atomF(&LinExpr{Const: -math.MaxInt64, Coeff: map[string]int64{wrapModulus: 1}}, CompEq, linConstant(1))
}

func (g *vcgen) prim(ctx *lctx, t *Term) sym {
	if head, ok := floatPrimHead[t.Name]; ok && len(t.Args) == floatArity(head) {
		// A Float operation is its application in the logic (floats.go).
		out := sym{}
		args := make([]*LinExpr, len(t.Args))
		for i, a := range t.Args {
			s := g.eval(ctx, a)
			out = merge(out, s)
			args[i] = s.lin
		}
		if !out.never {
			out.lin = floatApp(head, args...)
		}
		return out
	}
	if len(t.Args) != 2 {
		var parts []sym
		for _, a := range t.Args {
			parts = append(parts, g.eval(ctx, a))
		}
		return merge(g.opaque(t, t.Type), parts...)
	}
	a, b := g.eval(ctx, t.Args[0]), g.eval(ctx, t.Args[1])
	out := merge(sym{}, a, b)
	if out.never {
		return out
	}
	if op, ok := floatPrimComp[t.Name]; ok {
		out.cond = floatCompare(a.lin, op, b.lin)
		out.lin = linAtom(g.freshAtom("b"))
		return out
	}
	if op, ok := compOps[t.Name]; ok {
		if op == CompEq && (a.cond != nil || b.cond != nil) {
			// Bool equality: `= false` is negation.
			switch {
			case b.cond != nil && b.cond.Kind == FormFalse && a.cond != nil:
				out.cond = negateFormula(a.cond)
			case b.cond != nil && b.cond.Kind == FormTrue && a.cond != nil:
				out.cond = a.cond
			}
		} else if !isBoolType(t.Args[0].Type) {
			out.cond = atomF(a.lin, op, b.lin)
		}
		out.lin = linAtom(g.freshAtom("b"))
		return out
	}
	switch t.Name {
	case "∧", "&&", "∨", "||":
		if a.cond != nil && b.cond != nil {
			if t.Name == "∧" || t.Name == "&&" {
				out.cond = conj(a.cond, b.cond)
			} else {
				out.cond = disj(a.cond, b.cond)
			}
		}
		out.lin = linAtom(g.freshAtom("b"))
		return out
	case "+", "-":
		sign := int64(1)
		if t.Name == "-" {
			sign = -1
		}
		l := cloneLin(a.lin)
		if err := addLinChecked(l, b.lin, sign); err != nil {
			return merge(g.opaque(t, con("Int")), out)
		}
		out.lin = l
		if t.Name == "-" && isNatType(t.Type) {
			diff := atomF(cloneLin(l), CompGe, &LinExpr{})
			g.emit(ctx.with(out.facts...).withInts(out.ints...), "nat-sub", diff, t.Span, nil)
		} else if t.Name == "-" && g.natSub != nil && natOperand(t.Args[0]) && natOperand(t.Args[1]) {
			g.natSub(ctx.with(out.facts...).withInts(out.ints...), t, a.lin, b.lin)
		}
		return out
	case "*":
		p, err := mulLin(a.lin, b.lin)
		if err != nil {
			return merge(g.opaque(t, con("Int")), out)
		}
		out.lin = p
		return out
	case PrimAddWrap, PrimSubWrap:
		sign := int64(1)
		if t.Name == PrimSubWrap {
			sign = -1
		}
		exact := cloneLin(a.lin)
		if err := addLinChecked(exact, b.lin, sign); err != nil {
			return merge(g.opaque(t, con("Int")), out)
		}
		w := appKey("$wrap"+map[string]string{PrimAddWrap: "add", PrimSubWrap: "sub"}[t.Name], []*LinExpr{a.lin, b.lin})
		out.lin = linAtom(w)
		out.ints = append(out.ints, w)
		cases := make([]*Formula, 0, 3)
		for _, k := range []int64{0, -2, 2} {
			e := cloneLin(exact)
			if k != 0 && addLinChecked(e, linAtom(wrapModulus), k) != nil {
				continue
			}
			cases = append(cases, atomF(linAtom(w), CompEq, e))
		}
		out.facts = append(out.facts, wrapModulusFact(), disj(cases...))
		out.facts = append(out.facts, hypFormulas(rangeFacts([]string{w}))...)
		return out
	case PrimMulWrap:
		w := appKey("$wrapmul", []*LinExpr{a.lin, b.lin})
		out.lin = linAtom(w)
		out.ints = append(out.ints, w)
		if p, err := mulLin(a.lin, b.lin); err == nil {
			// p < −2^63 or p ≥ 2^63 (with $P = 2^63), or w = p.
			lo, hi := cloneLin(p), cloneLin(p)
			if addLinChecked(lo, linAtom(wrapModulus), 1) == nil && addLinChecked(hi, linAtom(wrapModulus), -1) == nil {
				out.facts = append(out.facts, wrapModulusFact(), disj(atomF(lo, CompLt, linConstant(0)),
					atomF(hi, CompGe, linConstant(0)), atomF(linAtom(w), CompEq, cloneLin(p))))
			}
		}
		return out
	case "/", "%", DivUnchecked, ModUnchecked:
		div := t.Name == "/" || t.Name == DivUnchecked
		q := appKey("$div", []*LinExpr{a.lin, b.lin})
		out.ints = append(out.ints, q)
		v, err := divValue(a.lin, b.lin, !div)
		if err != nil {
			return merge(g.opaque(t, t.Type), out)
		}
		out.lin = v
		if fs, err := divFacts(a.lin, b.lin, linAtom(q)); err == nil {
			out.facts = append(out.facts, fs...)
		}
		if r, ok := singleAtom(v); ok && !div && strings.HasPrefix(r, "$mod(") {
			out.ints = append(out.ints, r)
			if fs, err := remFacts(a.lin, b.lin, v); err == nil {
				out.facts = append(out.facts, fs...)
			}
		}
		return out
	}
	r := g.opaque(t, t.Type)
	return merge(r, out)
}

// deterministicRow reports whether a callee with this latent row returns
// the same value for the same arguments.
func deterministicRow(r Row) bool {
	if r.Tail != "" {
		return false
	}
	for _, l := range r.Labels {
		if !strings.HasPrefix(l, "exn") {
			return false
		}
	}
	return true
}

func (g *vcgen) app(ctx *lctx, t *Term) sym {
	if len(t.Args) == 0 {
		return g.opaque(t, nil)
	}
	fn := t.Args[0]
	if fn.Kind == KVar {
		if _, local := ctx.k.lookup(fn.Name); !local {
			if ty, ok := g.env.globalType(fn.Name); ok && ty != nil {
				return g.callType(ctx, t, fn.Name, ty, t.Args[1:])
			}
		} else {
			b, _ := ctx.k.lookup(fn.Name)
			return g.callType(ctx, t, "", b.Type, t.Args[1:])
		}
	}
	f := g.eval(ctx, fn)
	r := g.callType(ctx, t, "", nil, t.Args[1:])
	return merge(r, f)
}

func (g *vcgen) callType(ctx *lctx, t *Term, name string, fnTy *Term, argTerms []*Term) sym {
	args := make([]sym, len(argTerms))
	out := sym{}
	for i, a := range argTerms {
		args[i] = g.eval(ctx, a)
		out = merge(out, args[i])
	}
	if out.never {
		return out
	}
	at := ctx.with(out.facts...).withInts(out.ints...)
	sub := map[string]*LinExpr{}
	termSub := map[string]*Term{}
	typeSub := map[string]*Term{} // the erased (type) arguments
	erased := make([]bool, len(args))
	ty := fnTy
	consumed := 0
	row := Row{}
	if b := typeBase(fnTy); b != nil && b.Kind != KPi {
		row = fnTy.Effect // a parameterless function
	}
	for consumed < len(args) {
		ty = typeBase(ty)
		if ty == nil || ty.Kind != KPi || len(ty.Binds) == 0 || len(ty.Args) == 0 {
			break
		}
		row = rowUnion(row, latentRow(ty))
		for _, b := range ty.Binds {
			if consumed >= len(args) {
				break
			}
			val := args[consumed].lin
			// The parameter's refinements at the callee's earlier
			// arguments, then those of the type arguments its type is
			// instantiated with (Some at {j : Nat | φ} needs φ of its
			// argument), which are the caller's formulas.
			declared := predsOf(b.Type)
			preds := declared
			if len(typeSub) > 0 {
				bt := b.Type
				for from, to := range typeSub {
					bt = substTerm(bt, from, to)
				}
				preds = predsOf(bt)
			}
			for i, p := range preds {
				s := sub
				if i >= len(declared) {
					s = nil
				}
				fs, err := instPreds([]pred{p}, val, s)
				if err != nil {
					g.emit(at, "precondition", nil, argTerms[consumed].Span, err)
					continue
				}
				for _, f := range fs {
					g.emit(at, "precondition", f, argTerms[consumed].Span, nil)
				}
			}
			if a := argTerms[consumed]; a.Kind == KLam || a.Kind == KInl || a.Kind == KInr || a.Kind == KProd {
				bt := b.Type
				for from, to := range termSub {
					bt = substTerm(bt, from, to)
				}
				g.structural(at, a, bt, "precondition")
			}
			erased[consumed] = b.Mult == ir.Erased
			if b.Name != "" && b.Name != "_" {
				sub[b.Name] = val
				termSub[b.Name] = argTerms[consumed]
				if erased[consumed] {
					typeSub[b.Name] = argTerms[consumed]
				}
			}
			consumed++
		}
		ty = ty.Args[0]
	}
	decl := g.decls.At(name)
	full := consumed == len(args) && typeBase(ty) != nil && typeBase(ty).Kind != KPi
	if decl != nil && len(decl.Params) != consumed {
		full = false
	}
	if decl != nil {
		// The callee's preconditions, its arguments for its parameters.
		psub := map[string]*LinExpr{}
		for i, p := range decl.Params {
			if i < len(args) {
				psub[p.Name] = args[i].lin
			}
		}
		for _, c := range decl.Contracts {
			if c.Kind != "requires" || c.Formula == nil {
				continue
			}
			if len(psub) != len(decl.Params) {
				g.emit(at, "requires", nil, t.Span, fmt.Errorf("partial application of %s does not establish its precondition", name))
				continue
			}
			f, err := substFormula(c.Formula, psub)
			g.emit(at, "requires", f, t.Span, err)
		}
	}
	if a, ok := MMIOBuiltin(name); ok && decl == nil && !a.Barrier && len(argTerms) == a.Arity()+1 {
		// The device access lies in its capability's range, aligned.
		g.mmioVCs(at, name, a, argTerms[1], args[2].lin, argTerms[2].Span)
	}
	if !full {
		return merge(g.opaque(t, nil), out)
	}
	runtime := make([]sym, 0, len(args))
	for i, a := range args {
		if !erased[i] {
			runtime = append(runtime, a) // the element type of an array builtin is erased
		}
	}
	if b := g.builtinCall(name, runtime); b != nil {
		return merge(*b, out)
	}
	var res sym
	if name != "" && (decl != nil || g.env.ctors.At(name) != nil) && deterministicRow(row) {
		// Erased arguments cannot change the value; the key omits them.
		var lins []*LinExpr
		for i, a := range args {
			if !erased[i] {
				lins = append(lins, a.lin)
			}
		}
		key := name
		if len(lins) > 0 {
			key = appKey(name, lins)
		}
		res = sym{lin: linAtom(key)}
		if isIntType(ty) {
			res.ints = []string{key}
		}
	} else {
		res = g.opaque(t, ty)
	}
	if fs, err := instPreds(predsOf(ty), res.lin, sub); err == nil {
		res.facts = append(res.facts, fs...)
	}
	if isBoolType(ty) {
		// A Bool is 1 (true) or 0 (false), as resultFacts states it.
		res.facts = append(res.facts, boolRange(res.lin)...)
	}
	if decl != nil {
		psub := map[string]*LinExpr{"result": res.lin}
		for i, p := range decl.Params {
			psub[p.Name] = args[i].lin
		}
		for _, c := range decl.Contracts {
			if c.Kind == "ensures" && c.Formula != nil {
				if f, err := substFormula(c.Formula, psub); err == nil {
					res.facts = append(res.facts, f)
				}
			}
		}
	}
	return merge(res, out)
}

// builtinCall describes the results of the built-in primitives whose
// values the refinement logic knows about.
func (g *vcgen) builtinCall(name string, args []sym) *sym {
	if _, ok := builtinType(name); !ok || g.decls.At(name) != nil {
		return nil
	}
	lins := make([]*LinExpr, len(args))
	for i, a := range args {
		lins[i] = a.lin
	}
	switch name {
	case "array_len", "string_len", "matrix_rows", "matrix_cols":
		head := map[string]string{"array_len": "len", "string_len": "string_len", "matrix_rows": "rows", "matrix_cols": "cols"}[name]
		key := appKey(head, lins)
		return &sym{lin: linAtom(key), ints: []string{key},
			facts: []*Formula{atomF(linAtom(key), CompGe, linConstant(0))}}
	case "array_new":
		r := linAtom(g.freshAtom("a"))
		n := lins[0]
		// array_new traps unless n ≥ 0.
		return &sym{lin: r, facts: []*Formula{atomF(cloneLin(n), CompGe, linConstant(0)),
			atomF(linAtom(appKey("len", []*LinExpr{r})), CompEq, cloneLin(n))}}
	case "array_resize":
		r := linAtom(g.freshAtom("a"))
		s := &sym{lin: r}
		if len(lins) > 1 && lins[1] != nil {
			// array_resize traps unless n ≥ 0; the result has n elements.
			s.facts = []*Formula{atomF(cloneLin(lins[1]), CompGe, linConstant(0)),
				atomF(linAtom(appKey("len", []*LinExpr{r})), CompEq, cloneLin(lins[1]))}
		}
		return s
	case "array_set", ArraySetUnchecked, ArraySetInPlace, ArraySetInPlaceUnchecked:
		r := linAtom(g.freshAtom("a"))
		return &sym{lin: r, facts: []*Formula{atomF(linAtom(appKey("len", []*LinExpr{r})), CompEq, linAtom(appKey("len", lins[:1])))}}
	case "array_get", ArrayGetUnchecked, ArrayGetLast, ArrayGetLastUnchecked, "string_byte", "popcount", "clz", "ctz", "mulhi", "umulhi", "matrix_get", "char_code":
		key := appKey(logicalBuiltin(name), lins)
		s := &sym{lin: linAtom(key), ints: []string{key}}
		switch name {
		case "popcount", "clz", "ctz":
			s.facts = []*Formula{atomF(linAtom(key), CompGe, linConstant(0)), atomF(linAtom(key), CompLe, linConstant(64))}
		case "string_byte":
			s.facts = []*Formula{atomF(linAtom(key), CompGe, linConstant(0)), atomF(linAtom(key), CompLe, linConstant(255))}
		case "char_code":
			s.facts = []*Formula{atomF(linAtom(key), CompGe, linConstant(0)), atomF(linAtom(key), CompLe, linConstant(0x10FFFF))}
		}
		return s
	case "generation_check":
		// The checked value itself: a returning check had equal
		// generations.
		s := args[2]
		if lins[0] != nil && lins[1] != nil {
			s.facts = append(slices.Clone(s.facts), atomF(cloneLin(lins[0]), CompEq, cloneLin(lins[1])))
		}
		return &s
	case "mmio_read8", "mmio_read16", "mmio_read32":
		// A fresh value each read (a device register changes), within
		// the width zero-extended.
		key := g.freshAtom("mmio")
		a, _ := MMIOBuiltin(name)
		return &sym{lin: linAtom(key), ints: []string{key}, facts: []*Formula{atomF(linAtom(key), CompGe, linConstant(0)),
			atomF(linAtom(key), CompLt, linConstant(int64(1)<<(8*a.Width)))}}
	case "mmio_read64":
		key := g.freshAtom("mmio")
		return &sym{lin: linAtom(key), ints: []string{key}}
	}
	return nil
}
