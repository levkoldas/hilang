// Package hrank implements higher-rank elaboration (§18.9 "higher-rank-
// elab") with the complete and easy bidirectional algorithm of Dunfield &
// Krishnaswami (ICFP 2013): ordered algorithmic contexts with existential
// variables, subtyping with instantiation, and checking/synthesis
// judgements. The pass runs it on the module's own polymorphic functions,
// read from CORE: their declared types become System F types (a Π over a
// Type binder is ∀, a Π over a value is →, a type constructor is a base
// type), their bodies λ-terms with the type arguments erased, so the
// algorithm must re-infer every instantiation the elaborator chose. An
// operator or a conditional is a constant of the kernel's types applied to
// its operands; any other subterm outside the λ-calculus (a match, say) is
// a hole of the type the kernel gave it. A body the algorithm does not
// check against its declared type is an elaboration the kernel accepted
// and the algorithm refutes, and is reported.
//
// The surface language writes rank-n types with `∀ a. T` and explicit type
// arguments with `@T` (the core elaborator runs the same ∀I and
// instantiation rules); signature type variables are generalized at rank
// 1. A parameter of a Π-over-Type type is rank 2 in CORE, and the
// algorithm handles any rank.
package hrank

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of higher-rank-elab.
const DiagCode = "domain-hrank"

// Type is a System F type: int literals' Int and other type constructors
// ("con", with arguments), type variables, existentials, ∀ and →.
type Type struct {
	K    string // con var ex forall arrow
	Name string
	A, B *Type
	Args []*Type
}

var intType = &Type{K: "con", Name: "Int"}

func (t *Type) mapArgs(f func(*Type) *Type) *Type {
	out := &Type{K: "con", Name: t.Name, Args: make([]*Type, len(t.Args))}
	for i, x := range t.Args {
		out.Args[i] = f(x)
	}
	return out
}

func (t *Type) String() string {
	switch t.K {
	case "con":
		if len(t.Args) == 0 {
			return t.Name
		}
		parts := []string{t.Name}
		for _, a := range t.Args {
			parts = append(parts, a.String())
		}
		return "(" + strings.Join(parts, " ") + ")"
	case "var":
		return t.Name
	case "ex":
		return "^" + t.Name
	case "forall":
		return "(forall " + t.Name + ". " + t.A.String() + ")"
	}
	return "(" + t.A.String() + " -> " + t.B.String() + ")"
}

// Rank is the rank of a type: 0 for a monotype, ∀ at the top is rank 1,
// and a ∀ to the left of n arrows is rank n + 1.
func Rank(t *Type) int {
	switch t.K {
	case "forall":
		return max(1, Rank(t.A))
	case "arrow":
		if a := Rank(t.A); a > 0 {
			return max(a+1, Rank(t.B))
		}
		return Rank(t.B)
	case "con":
		r := 0
		for _, x := range t.Args {
			r = max(r, Rank(x))
		}
		return r
	}
	return 0
}

// Term is a λ-term: variables, integer literals, λ, application,
// annotation and typed holes.
type Term struct {
	K    string // var lit lam app ann hole
	Name string
	N    int64
	A, B *Term
	Ty   *Type
}

// Context entries.
type entry struct {
	k    string // uvar ex solved marker ann
	name string
	ty   *Type
}

type ctx []entry

type state struct{ fresh int }

func (s *state) ex() string {
	s.fresh++
	return fmt.Sprintf("e%d", s.fresh)
}

func (c ctx) find(k, name string) int {
	for i, e := range c {
		if e.k == k && e.name == name {
			return i
		}
	}
	return -1
}

func (c ctx) solution(a string) *Type {
	if i := c.find("solved", a); i >= 0 {
		return c[i].ty
	}
	return nil
}

// apply substitutes solved existentials (DK's [Γ]A).
func (c ctx) apply(t *Type) *Type {
	switch t.K {
	case "ex":
		if s := c.solution(t.Name); s != nil {
			return c.apply(s)
		}
		return t
	case "forall":
		return &Type{K: "forall", Name: t.Name, A: c.apply(t.A)}
	case "arrow":
		return &Type{K: "arrow", A: c.apply(t.A), B: c.apply(t.B)}
	case "con":
		return t.mapArgs(c.apply)
	}
	return t
}

func (c ctx) dropFrom(i int) ctx { return append(ctx(nil), c[:i]...) }

func occurs(a string, t *Type) bool {
	switch t.K {
	case "ex":
		return t.Name == a
	case "forall":
		return occurs(a, t.A)
	case "arrow":
		return occurs(a, t.A) || occurs(a, t.B)
	case "con":
		for _, x := range t.Args {
			if occurs(a, x) {
				return true
			}
		}
	}
	return false
}

func subst(t *Type, a string, by *Type) *Type {
	switch t.K {
	case "var":
		if t.Name == a {
			return by
		}
		return t
	case "forall":
		if t.Name == a {
			return t
		}
		return &Type{K: "forall", Name: t.Name, A: subst(t.A, a, by)}
	case "arrow":
		return &Type{K: "arrow", A: subst(t.A, a, by), B: subst(t.B, a, by)}
	case "con":
		return t.mapArgs(func(x *Type) *Type { return subst(x, a, by) })
	}
	return t
}

func monotype(t *Type) bool {
	switch t.K {
	case "forall":
		return false
	case "arrow":
		return monotype(t.A) && monotype(t.B)
	case "con":
		for _, x := range t.Args {
			if !monotype(x) {
				return false
			}
		}
	}
	return true
}

// wellFormed checks Γ ⊢ A.
func (c ctx) wellFormed(t *Type) error {
	switch t.K {
	case "var":
		if c.find("uvar", t.Name) < 0 {
			return fmt.Errorf("hrank: type variable %s out of scope", t.Name)
		}
	case "ex":
		if c.find("ex", t.Name) < 0 && c.find("solved", t.Name) < 0 {
			return fmt.Errorf("hrank: existential ^%s out of scope", t.Name)
		}
	case "forall":
		return append(c, entry{k: "uvar", name: t.Name}).wellFormed(t.A)
	case "arrow":
		if err := c.wellFormed(t.A); err != nil {
			return err
		}
		return c.wellFormed(t.B)
	case "con":
		for _, x := range t.Args {
			if err := c.wellFormed(x); err != nil {
				return err
			}
		}
	}
	return nil
}

// replace replaces the unsolved ^a by the given entries.
func (c ctx) replace(a string, with ...entry) ctx {
	i := c.find("ex", a)
	out := append(append(append(ctx(nil), c[:i]...), with...), c[i+1:]...)
	return out
}

func (s *state) subtype(c ctx, a, b *Type) (ctx, error) {
	switch {
	case a.K == "con" && b.K == "con" && a.Name == b.Name && len(a.Args) == len(b.Args):
		// Type constructors are invariant in their arguments.
		th := c
		for i := range a.Args {
			var err error
			if th, err = s.subtype(th, th.apply(a.Args[i]), th.apply(b.Args[i])); err != nil {
				return nil, err
			}
			if th, err = s.subtype(th, th.apply(b.Args[i]), th.apply(a.Args[i])); err != nil {
				return nil, err
			}
		}
		return th, nil
	case a.K == "var" && b.K == "var" && a.Name == b.Name:
		return c, c.wellFormed(a)
	case a.K == "ex" && b.K == "ex" && a.Name == b.Name:
		return c, c.wellFormed(a)
	case a.K == "arrow" && b.K == "arrow":
		th, err := s.subtype(c, b.A, a.A)
		if err != nil {
			return nil, err
		}
		return s.subtype(th, th.apply(a.B), th.apply(b.B))
	case b.K == "forall":
		v := b.Name + "'" + strconv.Itoa(s.fresh)
		s.fresh++
		d, err := s.subtype(append(c, entry{k: "uvar", name: v}), a, subst(b.A, b.Name, &Type{K: "var", Name: v}))
		if err != nil {
			return nil, err
		}
		return d.dropFrom(d.find("uvar", v)), nil
	case a.K == "forall":
		e := s.ex()
		d, err := s.subtype(append(c, entry{k: "marker", name: e}, entry{k: "ex", name: e}), subst(a.A, a.Name, &Type{K: "ex", Name: e}), b)
		if err != nil {
			return nil, err
		}
		return d.dropFrom(d.find("marker", e)), nil
	case a.K == "ex" && !occurs(a.Name, b):
		return s.instL(c, a.Name, b)
	case b.K == "ex" && !occurs(b.Name, a):
		return s.instR(c, a, b.Name)
	}
	return nil, fmt.Errorf("hrank: %s is not a subtype of %s", a, b)
}

func (c ctx) before(a, b string) bool { // ^a declared before ^b
	ia, ib := c.find("ex", a), c.find("ex", b)
	return ia >= 0 && ib >= 0 && ia < ib
}

func (s *state) instL(c ctx, a string, b *Type) (ctx, error) {
	if monotype(b) {
		pre := c.dropFrom(c.find("ex", a))
		if pre.wellFormed(b) == nil {
			return c.replace(a, entry{k: "solved", name: a, ty: b}), nil
		}
	}
	switch b.K {
	case "ex":
		if c.before(a, b.Name) {
			return c.replace(b.Name, entry{k: "solved", name: b.Name, ty: &Type{K: "ex", Name: a}}), nil
		}
	case "arrow":
		a1, a2 := s.ex(), s.ex()
		c2 := c.replace(a, entry{k: "ex", name: a2}, entry{k: "ex", name: a1},
			entry{k: "solved", name: a, ty: &Type{K: "arrow", A: &Type{K: "ex", Name: a1}, B: &Type{K: "ex", Name: a2}}})
		th, err := s.instR(c2, b.A, a1)
		if err != nil {
			return nil, err
		}
		return s.instL(th, a2, th.apply(b.B))
	case "con":
		if len(b.Args) > 0 {
			return s.articulate(c, a, b)
		}
	case "forall":
		v := b.Name + "'" + strconv.Itoa(s.fresh)
		s.fresh++
		d, err := s.instL(append(c, entry{k: "uvar", name: v}), a, subst(b.A, b.Name, &Type{K: "var", Name: v}))
		if err != nil {
			return nil, err
		}
		return d.dropFrom(d.find("uvar", v)), nil
	}
	return nil, fmt.Errorf("hrank: cannot instantiate ^%s to %s", a, b)
}

func (s *state) instR(c ctx, b *Type, a string) (ctx, error) {
	if monotype(b) {
		pre := c.dropFrom(c.find("ex", a))
		if pre.wellFormed(b) == nil {
			return c.replace(a, entry{k: "solved", name: a, ty: b}), nil
		}
	}
	switch b.K {
	case "ex":
		if c.before(a, b.Name) {
			return c.replace(b.Name, entry{k: "solved", name: b.Name, ty: &Type{K: "ex", Name: a}}), nil
		}
	case "arrow":
		a1, a2 := s.ex(), s.ex()
		c2 := c.replace(a, entry{k: "ex", name: a2}, entry{k: "ex", name: a1},
			entry{k: "solved", name: a, ty: &Type{K: "arrow", A: &Type{K: "ex", Name: a1}, B: &Type{K: "ex", Name: a2}}})
		th, err := s.instL(c2, a1, b.A)
		if err != nil {
			return nil, err
		}
		return s.instR(th, th.apply(b.B), a2)
	case "con":
		if len(b.Args) > 0 {
			return s.articulate(c, a, b)
		}
	case "forall":
		e := s.ex()
		d, err := s.instR(append(c, entry{k: "marker", name: e}, entry{k: "ex", name: e}), subst(b.A, b.Name, &Type{K: "ex", Name: e}), a)
		if err != nil {
			return nil, err
		}
		return d.dropFrom(d.find("marker", e)), nil
	}
	return nil, fmt.Errorf("hrank: cannot instantiate ^%s to %s", a, b)
}

// articulate solves ^a to the constructor application b whose arguments
// mention existentials declared after ^a — the constructor analogue of
// DK's InstLArr: ^a becomes C ^a₁ … ^aₙ with fresh existentials declared
// in its place, and each ^aᵢ is equated (constructors are invariant)
// with b's argument.
func (s *state) articulate(c ctx, a string, b *Type) (ctx, error) {
	args := make([]*Type, len(b.Args))
	fresh := make([]entry, len(b.Args))
	for i := range b.Args {
		e := s.ex()
		args[i] = &Type{K: "ex", Name: e}
		fresh[len(b.Args)-1-i] = entry{k: "ex", name: e}
	}
	th := c.replace(a, append(fresh, entry{k: "solved", name: a, ty: &Type{K: "con", Name: b.Name, Args: args}})...)
	for i, arg := range b.Args {
		var err error
		if th, err = s.subtype(th, th.apply(args[i]), th.apply(arg)); err != nil {
			return nil, err
		}
		if th, err = s.subtype(th, th.apply(arg), th.apply(args[i])); err != nil {
			return nil, err
		}
	}
	return th, nil
}

func (s *state) check(c ctx, e *Term, t *Type) (ctx, error) {
	switch {
	case e.K == "lit" && t.K == "con" && t.Name == "Int" && len(t.Args) == 0:
		return c, nil
	case t.K == "forall":
		v := t.Name + "'" + strconv.Itoa(s.fresh)
		s.fresh++
		d, err := s.check(append(c, entry{k: "uvar", name: v}), e, subst(t.A, t.Name, &Type{K: "var", Name: v}))
		if err != nil {
			return nil, err
		}
		return d.dropFrom(d.find("uvar", v)), nil
	case e.K == "lam" && t.K == "arrow":
		x := e.Name + "#" + strconv.Itoa(s.fresh)
		s.fresh++
		d, err := s.check(append(c, entry{k: "ann", name: x, ty: t.A}), rename(e.A, e.Name, x), t.B)
		if err != nil {
			return nil, err
		}
		return d.dropFrom(d.find("ann", x)), nil
	}
	a, th, err := s.synth(c, e)
	if err != nil {
		return nil, err
	}
	return s.subtype(th, th.apply(a), th.apply(t))
}

func rename(e *Term, from, to string) *Term {
	if e == nil {
		return nil
	}
	switch e.K {
	case "var":
		if e.Name == from {
			return &Term{K: "var", Name: to}
		}
		return e
	case "lam":
		if e.Name == from {
			return e
		}
	}
	c := *e
	c.A, c.B = rename(e.A, from, to), rename(e.B, from, to)
	return &c
}

func (s *state) synth(c ctx, e *Term) (*Type, ctx, error) {
	switch e.K {
	case "var":
		for i := len(c) - 1; i >= 0; i-- {
			if c[i].k == "ann" && c[i].name == e.Name {
				return c[i].ty, c, nil
			}
		}
		return nil, nil, fmt.Errorf("hrank: unbound variable %s", e.Name)
	case "lit":
		return intType, c, nil
	case "hole":
		if err := c.wellFormed(e.Ty); err != nil {
			return nil, nil, err
		}
		return e.Ty, c, nil
	case "ann":
		if err := c.wellFormed(e.Ty); err != nil {
			return nil, nil, err
		}
		d, err := s.check(c, e.A, e.Ty)
		return e.Ty, d, err
	case "lam":
		a, b := s.ex(), s.ex()
		x := e.Name + "#" + strconv.Itoa(s.fresh)
		s.fresh++
		d, err := s.check(append(c, entry{k: "ex", name: a}, entry{k: "ex", name: b}, entry{k: "ann", name: x, ty: &Type{K: "ex", Name: a}}),
			rename(e.A, e.Name, x), &Type{K: "ex", Name: b})
		if err != nil {
			return nil, nil, err
		}
		return &Type{K: "arrow", A: &Type{K: "ex", Name: a}, B: &Type{K: "ex", Name: b}}, d.dropFrom(d.find("ann", x)), nil
	case "app":
		a, th, err := s.synth(c, e.A)
		if err != nil {
			return nil, nil, err
		}
		return s.synthApp(th, th.apply(a), e.B)
	}
	return nil, nil, fmt.Errorf("hrank: cannot synthesize %s", e.K)
}

func (s *state) synthApp(c ctx, a *Type, e *Term) (*Type, ctx, error) {
	switch a.K {
	case "forall":
		x := s.ex()
		return s.synthApp(append(c, entry{k: "ex", name: x}), subst(a.A, a.Name, &Type{K: "ex", Name: x}), e)
	case "ex":
		a1, a2 := s.ex(), s.ex()
		c2 := c.replace(a.Name, entry{k: "ex", name: a2}, entry{k: "ex", name: a1},
			entry{k: "solved", name: a.Name, ty: &Type{K: "arrow", A: &Type{K: "ex", Name: a1}, B: &Type{K: "ex", Name: a2}}})
		d, err := s.check(c2, e, &Type{K: "ex", Name: a1})
		return &Type{K: "ex", Name: a2}, d, err
	case "arrow":
		d, err := s.check(c, e, a.A)
		return a.B, d, err
	}
	return nil, nil, fmt.Errorf("hrank: cannot apply a value of type %s", a)
}

// generalize closes over remaining unsolved existentials.
func generalize(t *Type) *Type {
	var exs []string
	seen := map[string]bool{}
	var collect func(t *Type)
	collect = func(t *Type) {
		switch t.K {
		case "ex":
			if !seen[t.Name] {
				seen[t.Name] = true
				exs = append(exs, t.Name)
			}
		case "forall":
			collect(t.A)
		case "arrow":
			collect(t.A)
			collect(t.B)
		case "con":
			for _, x := range t.Args {
				collect(x)
			}
		}
	}
	collect(t)
	var repl func(t *Type) *Type
	names := map[string]string{}
	for i, e := range exs {
		names[e] = string(rune('a' + i%26))
	}
	repl = func(t *Type) *Type {
		switch t.K {
		case "ex":
			return &Type{K: "var", Name: names[t.Name]}
		case "forall":
			return &Type{K: "forall", Name: t.Name, A: repl(t.A)}
		case "arrow":
			return &Type{K: "arrow", A: repl(t.A), B: repl(t.B)}
		case "con":
			return t.mapArgs(repl)
		}
		return t
	}
	out := repl(t)
	for i := len(exs) - 1; i >= 0; i-- {
		out = &Type{K: "forall", Name: names[exs[i]], A: out}
	}
	return out
}

// elaborate checks e against t in the context of the module's globals.
func elaborate(globals ctx, e *Term, t *Type) error {
	s := &state{}
	if err := globals.wellFormed(t); err != nil {
		return err
	}
	_, err := s.check(globals, e, t)
	return err
}

// Function is one polymorphic function of the module as the algorithm
// sees it.
type Function struct {
	Decl *core.Decl
	Type *Type
	Body *Term
}

// Program is the module's functions in System F.
type Program struct {
	Functions []Function
	// Untranslated are the polymorphic functions whose types or bodies
	// leave System F (dependent types, refinements of non-base types).
	Untranslated []string
	globals      ctx
}

// Extract translates the module's functions; ok is false when none of its
// own functions is polymorphic.
func Extract(v *domains.View) (*Program, bool) {
	g := &Program{}
	poly := false
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || d.Body == nil {
			continue
		}
		t, ok := declType(d)
		if !ok {
			if !strings.Contains(d.Name, "::") && isPolymorphic(d) {
				g.Untranslated = append(g.Untranslated, d.Name)
			}
			continue
		}
		g.globals = append(g.globals, entry{k: "ann", name: d.Name, ty: t})
		if strings.Contains(d.Name, "::") || Rank(t) == 0 {
			continue
		}
		poly = true
		g.Functions = append(g.Functions, Function{Decl: d, Type: t})
	}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		for _, c := range d.Ctors {
			if c == nil {
				continue
			}
			if t, ok := toType(c.Type, map[string]bool{}); ok {
				g.globals = append(g.globals, entry{k: "ann", name: c.Name, ty: t})
			}
		}
	}
	known := make(map[string]bool, len(g.globals))
	for _, en := range g.globals {
		known[en.name] = true
	}
	for i := range g.Functions {
		f := &g.Functions[i]
		body, ok := lambdas(f.Decl, known)
		if !ok {
			g.Untranslated = append(g.Untranslated, f.Decl.Name)
			continue
		}
		f.Body = body
	}
	g.Functions = slices.DeleteFunc(g.Functions, func(f Function) bool { return f.Body == nil })
	slices.Sort(g.Untranslated)
	return g, poly || len(g.Untranslated) > 0
}

func isPolymorphic(d *core.Decl) bool {
	for _, p := range d.Params {
		if p != nil && p.Type != nil && p.Type.Kind == core.KType {
			return true
		}
	}
	return false
}

// declType is the System F type of a declaration: its parameters and
// result.
func declType(d *core.Decl) (*Type, bool) {
	tvars := map[string]bool{}
	var foralls []string
	var args []*Type
	for _, p := range d.Params {
		if p == nil {
			return nil, false
		}
		if p.Type != nil && p.Type.Kind == core.KType {
			tvars[p.Name] = true
			foralls = append(foralls, p.Name)
			continue
		}
		if p.Mult == ir.Erased {
			return nil, false
		}
		a, ok := toType(p.Type, tvars)
		if !ok {
			return nil, false
		}
		args = append(args, a)
	}
	out, ok := toType(d.Result, tvars)
	if !ok {
		return nil, false
	}
	for i := len(args) - 1; i >= 0; i-- {
		out = &Type{K: "arrow", A: args[i], B: out}
	}
	for i := len(foralls) - 1; i >= 0; i-- {
		out = &Type{K: "forall", Name: foralls[i], A: out}
	}
	return out, true
}

// toType translates a CORE type.
func toType(t *core.Term, tvars map[string]bool) (*Type, bool) {
	if t == nil {
		return nil, false
	}
	switch t.Kind {
	case core.KVar:
		if tvars[t.Name] {
			return &Type{K: "var", Name: t.Name}, true
		}
		return &Type{K: "con", Name: t.Name}, true
	case core.KCon:
		if len(t.Args) == 0 {
			if t.Name == "Nat" {
				// Nat is the refinement {v : Int | v ≥ 0}: a refinement
				// is its base type to the algorithm, and the kernel
				// proves the predicate.
				return intType, true
			}
			return &Type{K: "con", Name: t.Name}, true
		}
		out := &Type{K: "con", Name: t.Name}
		for _, a := range t.Args {
			x, ok := toType(a, tvars)
			if !ok {
				return nil, false
			}
			out.Args = append(out.Args, x)
		}
		return out, true
	case core.KUnit:
		return &Type{K: "con", Name: "Unit"}, true
	case core.KRefine:
		// A refinement is its base type to the algorithm; the kernel
		// proves the predicate.
		if len(t.Args) > 0 {
			return toType(t.Args[0], tvars)
		}
		if len(t.Binds) == 1 && t.Binds[0] != nil {
			return toType(t.Binds[0].Type, tvars)
		}
	case core.KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != core.KVar && t.Args[0].Kind != core.KCon {
			return nil, false
		}
		out := &Type{K: "con", Name: t.Args[0].Name}
		for _, a := range t.Args[1:] {
			x, ok := toType(a, tvars)
			if !ok {
				return nil, false
			}
			out.Args = append(out.Args, x)
		}
		return out, true
	case core.KPi:
		if len(t.Args) != 1 {
			return nil, false
		}
		inner := tvars
		var steps []*core.Binding
		for _, b := range t.Binds {
			if b == nil {
				return nil, false
			}
			steps = append(steps, b)
			if b.Type != nil && b.Type.Kind == core.KType {
				inner = with(inner, b.Name)
			}
		}
		out, ok := toType(t.Args[0], inner)
		if !ok {
			return nil, false
		}
		for i := len(steps) - 1; i >= 0; i-- {
			b := steps[i]
			if b.Type != nil && b.Type.Kind == core.KType {
				out = &Type{K: "forall", Name: b.Name, A: out}
				continue
			}
			if b.Mult == ir.Erased {
				return nil, false
			}
			a, ok := toType(b.Type, tvars)
			if !ok {
				return nil, false
			}
			out = &Type{K: "arrow", A: a, B: out}
		}
		return out, true
	}
	return nil, false
}

func with(set map[string]bool, name string) map[string]bool {
	out := make(map[string]bool, len(set)+1)
	for k := range set {
		out[k] = true
	}
	out[name] = true
	return out
}

// lambdas is the body of d as a λ-term over its value parameters.
func lambdas(d *core.Decl, globals map[string]bool) (*Term, bool) {
	tvars := map[string]bool{}
	vars := maps.Clone(globals)
	var params []string
	for _, p := range d.Params {
		if p.Type != nil && p.Type.Kind == core.KType {
			tvars[p.Name] = true
			continue
		}
		params = append(params, p.Name)
		vars[p.Name] = true
	}
	body, ok := toTerm(d.Body, tvars, vars)
	if !ok {
		return nil, false
	}
	for i := len(params) - 1; i >= 0; i-- {
		body = &Term{K: "lam", Name: params[i], A: body}
	}
	return body, true
}

// toTerm translates a CORE term: variables, integer literals, λ,
// application (type arguments erased) and let; anything else is a hole of
// the type the kernel recorded for it.
func toTerm(t *core.Term, tvars, vars map[string]bool) (*Term, bool) {
	if t == nil {
		return nil, false
	}
	switch t.Kind {
	case core.KVar:
		if vars[t.Name] {
			return &Term{K: "var", Name: t.Name}, true
		}
		// A name outside System F's context (a builtin, or a global
		// whose type is not a System F type) is a constant of the type
		// the kernel gave it.
		ty, ok := toType(t.Type, tvars)
		if !ok {
			return nil, false
		}
		return &Term{K: "hole", Ty: ty}, true
	case core.KLit:
		if t.Name == "int" {
			n, err := strconv.ParseInt(t.Text, 0, 64)
			if err == nil {
				return &Term{K: "lit", N: n}, true
			}
		}
	case core.KLam:
		if len(t.Args) != 1 {
			return nil, false
		}
		inner := maps.Clone(vars)
		for _, b := range t.Binds {
			if b != nil {
				inner[b.Name] = true
			}
		}
		body, ok := toTerm(t.Args[0], tvars, inner)
		if !ok {
			return nil, false
		}
		for i := len(t.Binds) - 1; i >= 0; i-- {
			b := t.Binds[i]
			if b == nil || b.Type != nil && b.Type.Kind == core.KType {
				return nil, false
			}
			body = &Term{K: "lam", Name: b.Name, A: body}
		}
		return body, true
	case core.KApp:
		if len(t.Args) == 0 {
			return nil, false
		}
		f, ok := toTerm(t.Args[0], tvars, vars)
		if !ok {
			return nil, false
		}
		for _, a := range t.Args[1:] {
			if isTypeArg(a, tvars) {
				continue // an erased type argument: the algorithm re-infers it
			}
			x, ok := toTerm(a, tvars, vars)
			if !ok {
				return nil, false
			}
			f = &Term{K: "app", A: f, B: x}
		}
		return f, true
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) != 1 || t.Binds[0] == nil {
			return nil, false
		}
		v, ok := toTerm(t.Args[0], tvars, vars)
		if !ok {
			return nil, false
		}
		if b := t.Binds[0]; b.Type != nil {
			if ty, ok := toType(b.Type, tvars); ok {
				v = &Term{K: "ann", A: v, Ty: ty}
			}
		}
		inner := maps.Clone(vars)
		inner[t.Binds[0].Name] = true
		body, ok := toTerm(t.Args[1], tvars, inner)
		if !ok {
			return nil, false
		}
		return &Term{K: "app", A: &Term{K: "lam", Name: t.Binds[0].Name, A: body}, B: v}, true
	}
	ty, ok := toType(t.Type, tvars)
	if !ok {
		return nil, false
	}
	var ops []*core.Term
	switch {
	case t.Kind == core.KPrim:
		ops = t.Args
	case t.Kind == core.KIf && len(t.Args) == 3:
		ops = t.Args
	}
	if len(ops) == 0 {
		return &Term{K: "hole", Ty: ty}, true
	}
	// An operator or a conditional is a typed constant applied to its
	// operands, so the algorithm checks each operand (and instantiates
	// the polymorphic functions it applies) against the type the kernel
	// gave the operand.
	f := ty
	var args []*Term
	for i := len(ops) - 1; i >= 0; i-- {
		at, ok := toType(ops[i].Type, tvars)
		if !ok {
			return &Term{K: "hole", Ty: ty}, true
		}
		f = &Type{K: "arrow", A: at, B: f}
	}
	head := &Term{K: "hole", Ty: f}
	for _, o := range ops {
		a, ok := toTerm(o, tvars, vars)
		if !ok {
			return &Term{K: "hole", Ty: ty}, true
		}
		args = append(args, a)
	}
	for _, a := range args {
		head = &Term{K: "app", A: head, B: a}
	}
	return head, true
}

// isTypeArg reports whether an application argument is a type, erased in
// System F: a type former, a type variable in scope, or any term the
// kernel typed at a universe (an applied type constructor `List a`).
func isTypeArg(a *core.Term, tvars map[string]bool) bool {
	return a.IsType() || a.Kind == core.KVar && tvars[a.Name] || a.Type != nil && a.Type.Kind == core.KType
}

// Check elaborates every polymorphic function of the module against its
// declared type ("higher-rank-elab") and returns its rank and type.
func (g *Program) Check() (map[string]any, error) {
	out := map[string]any{}
	for _, f := range g.Functions {
		// The declaration's own type variables scope over its body: the
		// kernel's types of its subterms name them.
		c, t := slices.Clone(g.globals), f.Type
		for t.K == "forall" {
			c, t = append(c, entry{k: "uvar", name: t.Name}), t.A
		}
		if err := elaborate(c, f.Body, t); err != nil {
			return nil, domains.Diagnostic(DiagCode, f.Decl.Span, "%s: the kernel admitted the body at %s, which bidirectional elaboration refutes: %v", f.Decl.Name, f.Type, err)
		}
		out[f.Decl.Name] = map[string]any{"rank": uint64(Rank(f.Type)), "type": f.Type.String()}
	}
	if len(g.Untranslated) > 0 {
		out["not_in_system_f"] = g.Untranslated
	}
	return out, nil
}

// String renders a term for diagnostics.
func (e *Term) String() string {
	switch e.K {
	case "var":
		return e.Name
	case "lit":
		return strconv.FormatInt(e.N, 10)
	case "lam":
		return "(lam " + e.Name + " " + e.A.String() + ")"
	case "app":
		return "(app " + e.A.String() + " " + e.B.String() + ")"
	case "ann":
		return "(ann " + e.A.String() + " [" + e.Ty.String() + "])"
	}
	return fmt.Sprintf("(hole : %s)", e.Ty)
}
