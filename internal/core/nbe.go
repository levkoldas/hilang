package core

import (
	"sort"
	"strconv"
	"strings"

	"hilang/internal/ir"
)

// Definitional equality by normalization by evaluation (Berger &
// Schwichtenberg 1991; Abel, "Normalization by Evaluation", 2013).
//
// Terms evaluate to values in a semantic domain: functions are closures,
// stuck computations are neutral terms (a head variable or opaque global
// with a spine of eliminations). The evaluator performs β (application of
// λ), ζ (let), ι (match on a constructor or literal, if on a boolean,
// projections of pairs, the recursor D.rec on a constructor), δ (a call of
// a total, pure definition, unfolded when its body does not get stuck on
// its arguments: the smart unfolding of Lean 4, which keeps recursive
// definitions folded on neutral arguments) and arithmetic on literals.
// Context variables bound to definitions (the index equations of a
// dependent match) evaluate to their definitions. Values are read back
// (quoted) into a canonical text in which bound variables are de Bruijn
// levels, integer arithmetic is a polynomial normal form, refinement
// predicates are in the prover's normal form, proofs are irrelevant and
// λ is compared up to η. Two terms are definitionally equal when their
// read-backs are equal.

type vkind uint8

const (
	vNeu     vkind = iota // stuck: head with a spine
	vLamV                 // λ
	vPiV                  // Π
	vSigmaV               // Σ
	vSortV                // Type u, Prop, SProp
	vTyConV               // a type constructor applied to arguments
	vCtorV                // a data constructor applied to arguments
	vLitV                 // a literal
	vPairV                // ⟨a, b⟩
	vInlV                 // inl a
	vInrV                 // inr a
	vRefineV              // {v : A | φ}
	vUnitV                // ()
	vProofV               // a proof (all proofs of a proposition are equal)
	vPrimV                // a primitive operation on non-literal operands
	vMiscV                // another type former, compared by its text
)

type value struct {
	kind     vkind
	name     string // head, constructor, literal or sort name
	level    int    // universe level; de Bruijn level of a variable head (-1: global)
	args     []*value
	spine    []elim
	dom      *value
	clo      vclosure
	mult     ir.Mult
	implicit bool
	key      string // row (Π), predicate (refinement), text (misc)
}

type vclosure struct {
	env  *venv
	body *Term
	name string
}

type venv struct {
	name   string
	val    *value
	parent *venv
}

type elimKind uint8

const (
	eApp elimKind = iota
	eProj
	eMatch
	eIf
)

type elim struct {
	kind elimKind
	arg  *value
	idx  uint64
	term *Term // the match or if
	env  *venv
}

// evaluator evaluates terms in a kernel context.
type evaluator struct {
	k         *kenv
	stuck     int             // matches and conditionals stuck on a neutral, so far
	unfolds   int             // δ-unfoldings left (a total program's normal form is finite, this bounds the work)
	exhausted bool            // true if unfolds reached 0 during evaluation
	sprops    map[int]bool    // context bindings that are SProp proofs (spropBinding)
	gsprops   map[string]bool // globals that are SProp proofs (spropGlobal)
}

const maxUnfolds = 1 << 14

func newEvaluator(k *kenv) *evaluator { return &evaluator{k: k, unfolds: maxUnfolds} }

func (e *evaluator) lookup(env *venv, name string) (*value, bool) {
	for b := env; b != nil; b = b.parent {
		if b.name == name {
			return b.val, true
		}
	}
	return nil, false
}

func neutralVar(level int, name string) *value {
	return &value{kind: vNeu, level: level, name: name}
}

func (e *evaluator) eval(t *Term, env *venv) *value {
	if t == nil {
		return &value{kind: vUnitV}
	}
	switch t.Kind {
	case KVar:
		if v, ok := e.lookup(env, t.Name); ok {
			return v
		}
		if e.k != nil {
			for i := len(e.k.bindings) - 1; i >= 0; i-- {
				b := &e.k.bindings[i]
				if b.Name != t.Name {
					continue
				}
				if b.Value != nil {
					return e.eval(b.Value, nil)
				}
				if e.spropBinding(i) {
					return &value{kind: vProofV}
				}
				return neutralVar(i, t.Name)
			}
		}
		return e.global(t.Name)
	case KLit:
		return literalValue(t)
	case KUnit:
		return &value{kind: vUnitV}
	case KLam, KPi, KSigma:
		if len(t.Binds) == 0 || len(t.Args) == 0 {
			return &value{kind: vMiscV, key: t.Kind.String()}
		}
		b := t.Binds[0]
		body := t.Args[0]
		if len(t.Binds) > 1 {
			rest := *t
			rest.Binds = t.Binds[1:]
			body = &rest
		}
		kind := map[TermKind]vkind{KLam: vLamV, KPi: vPiV, KSigma: vSigmaV}[t.Kind]
		v := &value{kind: kind, clo: vclosure{env: env, body: body, name: b.Name}, mult: b.Mult, implicit: b.Implicit}
		if b.Type != nil {
			v.dom = e.eval(b.Type, env)
		}
		if t.Kind == KPi && len(t.Binds) == 1 {
			// Arrows are compared with their rows; grades are bounds the
			// grade constraints check, not part of the type's identity.
			v.key = rowKey(latentRow(t))
		}
		return v
	case KApp:
		if len(t.Args) == 0 {
			return &value{kind: vUnitV}
		}
		f := e.eval(t.Args[0], env)
		for _, a := range t.Args[1:] {
			f = e.apply(f, e.eval(a, env))
		}
		return f
	case KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 {
			break
		}
		v := e.eval(t.Args[0], env)
		return e.eval(t.Args[1], &venv{name: t.Binds[0].Name, val: v, parent: env})
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		c := e.eval(t.Args[0], env)
		if c.kind == vLitV {
			if c.name == "bool:true" {
				return e.eval(t.Args[1], env)
			}
			if c.name == "bool:false" {
				return e.eval(t.Args[2], env)
			}
		}
		e.stuck++
		return withElim(c, elim{kind: eIf, term: t, env: env})
	case KMatch:
		if len(t.Args) == 0 {
			break
		}
		s := e.eval(t.Args[0], env)
		if v, ok := e.iota(t, s, env); ok {
			return v
		}
		e.stuck++
		return withElim(s, elim{kind: eMatch, term: t, env: env})
	case KProd:
		out := &value{kind: vPairV}
		for _, a := range t.Args {
			out.args = append(out.args, e.eval(a, env))
		}
		return out
	case KProj:
		if len(t.Args) == 0 {
			break
		}
		return e.project(e.eval(t.Args[0], env), t.Value)
	case KInl, KInr:
		if len(t.Args) == 0 {
			break
		}
		kind := vInlV
		if t.Kind == KInr {
			kind = vInrV
		}
		return &value{kind: kind, args: []*value{e.eval(t.Args[0], env)}}
	case KCon:
		out := &value{kind: vTyConV, name: t.Name}
		for _, a := range t.Args {
			out.args = append(out.args, e.eval(a, env))
		}
		return out
	case KSum:
		out := &value{kind: vTyConV, name: "+"}
		for _, a := range t.Args {
			out.args = append(out.args, e.eval(a, env))
		}
		return out
	case KType:
		return &value{kind: vSortV, name: "Type", level: int(t.Universe)}
	case KProp, KSProp:
		return &value{kind: vSortV, name: t.Kind.String()}
	case KRefine:
		if len(t.Args) == 0 {
			break
		}
		return &value{kind: vRefineV, args: []*value{e.eval(t.Args[0], env)}, key: e.predKey(t, env)}
	case KComputation:
		// A computation type's row belongs to the arrow it is the codomain
		// of (latentRow): A → B ! ε is the arrow with row ε.
		if len(t.Args) > 0 {
			return e.eval(t.Args[0], env)
		}
	case KGradeAnn, KMult:
		if len(t.Args) == 0 {
			break
		}
		key := t.Kind.String() + rowKey(t.Effect) + gradeKey(t.Grade)
		if t.Kind == KMult {
			key += multString(t.Mult)
		}
		return &value{kind: vMiscV, key: key, args: []*value{e.eval(t.Args[0], env)}}
	case KPrim:
		args := make([]*value, len(t.Args))
		for i, a := range t.Args {
			args[i] = e.eval(a, env)
		}
		return primValue(t.Name, args)
	case KProof, KAssume:
		return &value{kind: vProofV}
	case KCast, KTick:
		if len(t.Args) > 0 {
			return e.eval(t.Args[0], env)
		}
	}
	// Effectful and other forms are opaque: equal only to themselves.
	return &value{kind: vMiscV, key: "opaque:" + t.String()}
}

func withElim(v *value, el elim) *value {
	out := &value{kind: vNeu, name: v.name, level: v.level, args: v.args, key: v.key}
	if v.kind != vNeu {
		// A stuck elimination of a non-neutral (a primitive, say) keeps the
		// value as its head.
		out.args = []*value{v}
		out.name, out.level = "", -2
	}
	out.spine = append(append([]elim(nil), v.spine...), el)
	return out
}

func literalValue(t *Term) *value {
	switch t.Name {
	case "bool":
		return &value{kind: vLitV, name: "bool:" + t.Text}
	case "string":
		return &value{kind: vLitV, name: "string:" + t.Text}
	case "char":
		// A character is its code point (Char has only comparisons).
		return &value{kind: vLitV, name: "int:" + strconv.FormatUint(t.Value, 10)}
	case "float":
		return &value{kind: vLitV, name: "float:" + t.Text}
	}
	if n, err := parseNum(t.Text); err == nil {
		return &value{kind: vLitV, name: "int:" + strconv.FormatInt(n, 10)}
	}
	return &value{kind: vLitV, name: "int:" + strconv.FormatUint(t.Value, 10)}
}

// global is a free name: a data or type constructor, or a definition.
func (e *evaluator) global(name string) *value {
	if e.k != nil {
		if _, ok := e.k.ctors.Get(name); ok {
			if e.spropCtor(name) {
				return &value{kind: vProofV}
			}
			return &value{kind: vCtorV, name: name}
		}
		if e.k.data.At(name) != nil || isBuiltinTypeName(name) {
			return &value{kind: vTyConV, name: name}
		}
		if e.spropGlobal(name) {
			return &value{kind: vProofV}
		}
	}
	v := neutralVar(-1, name)
	if d := e.definition(name); d != nil && len(d.Params) == 0 {
		return e.unfold(v, d)
	}
	return v
}

// definition is the declaration δ may unfold: a total, pure function.
func (e *evaluator) definition(name string) *Decl {
	if e.k == nil || e.k.defs == nil {
		return nil
	}
	d := e.k.defs.At(name)
	if d == nil || d.Body == nil || d.isPartial() || len(d.Effect.Labels) != 0 || d.Effect.Tail != "" {
		return nil
	}
	return d
}

// unfold replaces a saturated call by the definition's body unless the
// body gets stuck on the arguments.
func (e *evaluator) unfold(call *value, d *Decl) *value {
	if e.unfolds <= 0 {
		e.exhausted = true
		return call
	}
	var env *venv
	apps := 0
	for _, el := range call.spine {
		if el.kind != eApp {
			return call
		}
		if apps >= len(d.Params) {
			break
		}
		env = &venv{name: d.Params[apps].Name, val: el.arg, parent: env}
		apps++
	}
	if apps != len(d.Params) {
		return call
	}
	e.unfolds--
	saved := e.stuck
	v := e.eval(d.Body, env)
	if e.stuck != saved {
		e.stuck = saved
		return call
	}
	for _, el := range call.spine[apps:] {
		v = e.applyElim(v, el)
	}
	return v
}

func (e *evaluator) applyElim(v *value, el elim) *value {
	switch el.kind {
	case eApp:
		return e.apply(v, el.arg)
	case eProj:
		return e.project(v, el.idx)
	}
	return withElim(v, el)
}

func (e *evaluator) apply(f, a *value) *value {
	switch f.kind {
	case vLamV:
		return e.eval(f.clo.body, &venv{name: f.clo.name, val: a, parent: f.clo.env})
	case vProofV:
		// A proof of Π x. P x applied is a proof of a proposition.
		return f
	case vCtorV, vTyConV:
		out := *f
		out.args = append(append([]*value(nil), f.args...), a)
		return &out
	case vNeu:
		out := withElim(f, elim{kind: eApp, arg: a})
		if f.level == -1 && f.name != "" {
			if d := e.definition(f.name); d != nil {
				return e.unfold(out, d)
			}
			if _, _, ok := splitRecursor(f.name); ok && a.kind == vCtorV {
				if v, ok := e.recursor(out); ok {
					return v
				}
			}
		}
		return out
	}
	return withElim(f, elim{kind: eApp, arg: a})
}

func (e *evaluator) project(v *value, idx uint64) *value {
	if v.kind == vPairV && idx >= 1 && int(idx) <= len(v.args) {
		return v.args[idx-1]
	}
	return withElim(v, elim{kind: eProj, idx: idx})
}

// iota reduces a match whose scrutinee is a constructor, literal, sum
// injection or pair.
func (e *evaluator) iota(t *Term, s *value, env *venv) (*value, bool) {
	switch s.kind {
	case vCtorV, vLitV, vInlV, vInrV, vPairV, vUnitV:
	default:
		return nil, false
	}
	for _, c := range t.Cases {
		bound, ok, decided := e.matchPattern(c.Pattern, s)
		if !decided {
			return nil, false
		}
		if !ok {
			continue
		}
		inner := env
		for _, b := range bound {
			inner = &venv{name: b.name, val: b.val, parent: inner}
		}
		return e.eval(c.Body, inner), true
	}
	return nil, false
}

type binding struct {
	name string
	val  *value
}

// matchPattern decides a pattern against a value; decided is false when
// the value is not known enough.
func (e *evaluator) matchPattern(p *Pattern, v *value) ([]binding, bool, bool) {
	if p == nil {
		return nil, true, true
	}
	switch p.Kind {
	case PatWildcard:
		return nil, true, true
	case PatVar:
		return []binding{{p.Name, v}}, true, true
	case PatLiteral:
		if v.kind != vLitV {
			return nil, false, false
		}
		lit := literalValue(&Term{Kind: KLit, Name: patternLitKind(p), Text: p.Lit})
		return nil, lit.name == v.name, true
	case PatCtor:
		if v.kind == vUnitV && len(p.Args) == 0 && (p.Name == "()" || p.Name == "Unit") {
			return nil, true, true
		}
		if v.kind != vCtorV {
			return nil, false, v.kind == vLitV || v.kind == vInlV || v.kind == vInrV
		}
		if v.name != p.Name {
			return nil, false, true
		}
		// The constructor's parameters are not bound by the pattern.
		args := v.args
		if n := e.ctorParams(p.Name); n <= len(args) {
			args = args[n:]
		}
		if len(args) != len(p.Args) {
			return nil, false, false
		}
		var out []binding
		for i, a := range p.Args {
			b, ok, decided := e.matchPattern(a, args[i])
			if !decided || !ok {
				return nil, ok, decided
			}
			out = append(out, b...)
		}
		return out, true, true
	case PatInl, PatInr:
		want := vInlV
		if p.Kind == PatInr {
			want = vInrV
		}
		if v.kind != vInlV && v.kind != vInrV {
			return nil, false, false
		}
		if v.kind != want {
			return nil, false, true
		}
		if len(p.Args) == 0 {
			return nil, true, true
		}
		return e.matchPattern(p.Args[0], v.args[0])
	case PatTuple:
		if v.kind != vPairV || len(v.args) != len(p.Args) {
			return nil, false, false
		}
		var out []binding
		for i, a := range p.Args {
			b, ok, decided := e.matchPattern(a, v.args[i])
			if !decided || !ok {
				return nil, ok, decided
			}
			out = append(out, b...)
		}
		return out, true, true
	}
	return nil, false, false
}

func patternLitKind(p *Pattern) string {
	switch {
	case p.Lit == "true" || p.Lit == "false":
		return "bool"
	case len(p.Lit) > 0 && (p.Lit[0] == '-' || p.Lit[0] >= '0' && p.Lit[0] <= '9'):
		return "int"
	}
	return "string"
}

// ctorParams is the number of a constructor's arguments that are its data
// type's parameters (not bound by patterns).
func (e *evaluator) ctorParams(ctor string) int {
	if e.k == nil {
		return 0
	}
	if info := e.k.ctorData(ctor); info != nil {
		return len(info.params)
	}
	return 0
}

// primValue computes a primitive on literal operands.
func primValue(op string, args []*value) *value {
	if len(args) == 2 && args[0].kind == vLitV && args[1].kind == vLitV &&
		strings.HasPrefix(args[0].name, "int:") && strings.HasPrefix(args[1].name, "int:") {
		a, _ := strconv.ParseInt(args[0].name[4:], 10, 64)
		b, _ := strconv.ParseInt(args[1].name[4:], 10, 64)
		lit := func(n int64, ok bool) (*value, bool) {
			if !ok {
				return nil, false
			}
			return &value{kind: vLitV, name: "int:" + strconv.FormatInt(n, 10)}, true
		}
		boolean := func(c bool) *value { return &value{kind: vLitV, name: "bool:" + strconv.FormatBool(c)} }
		switch op {
		case "+":
			if v, ok := lit(addInt(a, b)); ok {
				return v
			}
		case "-":
			if v, ok := lit(addInt(a, -b)); ok && b != -b || b == 0 {
				return v
			}
		case "*":
			if v, ok := lit(mulInt(a, b)); ok {
				return v
			}
		case "=", "==", "≡":
			return boolean(a == b)
		case "≠", "!=":
			return boolean(a != b)
		case "<":
			return boolean(a < b)
		case "≤", "<=":
			return boolean(a <= b)
		case ">":
			return boolean(a > b)
		case "≥", ">=":
			return boolean(a >= b)
		}
	}
	return &value{kind: vPrimV, name: op, args: args}
}

// predKey is the normal form of a refinement's predicate: its variable
// renamed, free variables replaced by the read-back of their values.
func (e *evaluator) predKey(t *Term, env *venv) string {
	if t.Formula == nil {
		return ""
	}
	v := t.Name
	if v == "" || v == "_" {
		v = "v"
	}
	vars := map[string]bool{}
	formulaVars(t.Formula, vars)
	sub := map[string]*LinExpr{v: linAtom("$v")}
	names := make([]string, 0, len(vars))
	for x := range vars {
		names = append(names, x)
	}
	sort.Strings(names)
	for _, x := range names {
		if x == v {
			continue
		}
		val := e.eval(&Term{Kind: KVar, Name: x}, env)
		if val.kind == vLitV && strings.HasPrefix(val.name, "int:") {
			n, _ := strconv.ParseInt(val.name[4:], 10, 64)
			sub[x] = linConstant(n)
			continue
		}
		if p, ok := e.poly(val, 1<<20); ok {
			sub[x] = p
		}
	}
	f, err := substFormula(t.Formula, sub)
	if err != nil {
		return "!" + t.Formula.String()
	}
	return formulaKey(f)
}

// --- Read-back. ---

// quote reads a value back as canonical text; lvl is the first free de
// Bruijn level.
func (e *evaluator) quote(v *value, lvl int) string {
	var b strings.Builder
	e.quoteTo(&b, v, lvl)
	return b.String()
}

func (e *evaluator) quoteTo(b *strings.Builder, v *value, lvl int) {
	switch v.kind {
	case vLamV:
		x := neutralVar(lvl, "")
		b.WriteString("λ.")
		e.quoteTo(b, e.apply(v, x), lvl+1)
	case vPiV, vSigmaV:
		b.WriteString(map[vkind]string{vPiV: "Π", vSigmaV: "Σ"}[v.kind])
		b.WriteString(multString(v.mult))
		if v.implicit {
			b.WriteByte('{')
		}
		b.WriteString(v.key)
		b.WriteByte('(')
		if v.dom != nil {
			e.quoteTo(b, v.dom, lvl)
		}
		b.WriteString(").")
		x := neutralVar(lvl, "")
		e.quoteTo(b, e.eval(v.clo.body, &venv{name: v.clo.name, val: x, parent: v.clo.env}), lvl+1)
	case vSortV:
		b.WriteString(v.name)
		if v.name == "Type" {
			b.WriteString(strconv.Itoa(v.level))
		}
	case vLitV:
		b.WriteString(v.name)
	case vUnitV:
		b.WriteString("()")
	case vProofV:
		b.WriteString("proof")
	case vRefineV:
		b.WriteString("{")
		e.quoteTo(b, v.args[0], lvl)
		b.WriteString("|")
		b.WriteString(v.key)
		b.WriteString("}")
	case vTyConV, vCtorV, vPairV, vInlV, vInrV, vMiscV:
		if v.kind == vCtorV {
			if inner := e.etaContract(v, lvl); inner != nil {
				e.quoteTo(b, inner, lvl)
				return
			}
		}
		b.WriteString(map[vkind]string{vTyConV: "T:", vCtorV: "C:", vPairV: "pair", vInlV: "inl", vInrV: "inr", vMiscV: "M:"}[v.kind])
		b.WriteString(v.name)
		b.WriteString(v.key)
		b.WriteByte('(')
		for i, a := range v.args {
			if i > 0 {
				b.WriteByte(',')
			}
			e.quoteTo(b, a, lvl)
		}
		b.WriteByte(')')
	case vPrimV:
		if p, ok := e.poly(v, lvl); ok {
			b.WriteString("#")
			b.WriteString(p.String())
			return
		}
		b.WriteString("P:" + v.name + "(")
		for i, a := range v.args {
			if i > 0 {
				b.WriteByte(',')
			}
			e.quoteTo(b, a, lvl)
		}
		b.WriteByte(')')
	case vNeu:
		e.quoteNeutral(b, v, lvl)
	}
}

func (e *evaluator) quoteNeutral(b *strings.Builder, v *value, lvl int) {
	switch {
	case v.level >= 0:
		b.WriteString("$" + strconv.Itoa(v.level))
	case v.level == -1:
		b.WriteString("@" + v.name)
	default:
		e.quoteTo(b, v.args[0], lvl)
	}
	for _, el := range v.spine {
		switch el.kind {
		case eApp:
			b.WriteString(" (")
			e.quoteTo(b, el.arg, lvl)
			b.WriteByte(')')
		case eProj:
			b.WriteString(".")
			b.WriteString(strconv.FormatUint(el.idx, 10))
		case eIf:
			b.WriteString(" ?(")
			e.quoteTo(b, e.eval(el.term.Args[1], el.env), lvl)
			b.WriteString(")(")
			e.quoteTo(b, e.eval(el.term.Args[2], el.env), lvl)
			b.WriteByte(')')
		case eMatch:
			b.WriteString(" match{")
			for _, c := range el.term.Cases {
				names := patternOrder(c.Pattern)
				env := el.env
				for i, n := range names {
					env = &venv{name: n, val: neutralVar(lvl+i, ""), parent: env}
				}
				b.WriteString(patternShape(c.Pattern))
				b.WriteString("=>")
				e.quoteTo(b, e.eval(c.Body, env), lvl+len(names))
				b.WriteByte(';')
			}
			b.WriteByte('}')
		}
	}
}

// etaContract reads a structure value S.mk p… (S.f₁ p… x) … (S.fₙ p… x)
// back as x (η for structures): every value of a structure equals the
// constructor applied to its projections, so the contracted form is the
// canonical one. It returns nil when v is not of that form.
func (e *evaluator) etaContract(v *value, lvl int) *value {
	if e.k == nil {
		return nil
	}
	info := e.k.ctorData(v.name)
	if info == nil || !info.structure {
		return nil
	}
	ci := e.k.ctorInfo.At(v.name)
	np := len(ci.params)
	if len(ci.fields) == 0 || len(v.args) != np+len(ci.fields) {
		return nil
	}
	var inner *value
	var key string
	for i, f := range ci.fields {
		fv := v.args[np+i]
		if fv.kind != vNeu || fv.level != -1 || fv.name != info.name+"."+f.Name || len(fv.spine) != np+1 {
			return nil
		}
		for j, el := range fv.spine {
			if el.kind != eApp {
				return nil
			}
			if j < np && e.quote(el.arg, lvl) != e.quote(v.args[j], lvl) {
				return nil
			}
		}
		x := fv.spine[np].arg
		xk := e.quote(x, lvl)
		if inner == nil {
			inner, key = x, xk
		} else if xk != key {
			return nil
		}
	}
	return inner
}

// patternOrder lists a pattern's variables left to right.
func patternOrder(p *Pattern) []string {
	if p == nil {
		return nil
	}
	if p.Kind == PatVar {
		return []string{p.Name}
	}
	var out []string
	for _, a := range p.Args {
		out = append(out, patternOrder(a)...)
	}
	return out
}

// patternShape renders a pattern without its variable names: a variable
// is `x` (it binds the next de Bruijn level), a wildcard `_`.
func patternShape(p *Pattern) string {
	if p == nil {
		return "_"
	}
	switch p.Kind {
	case PatVar:
		return "x"
	case PatWildcard:
		return "_"
	case PatLiteral:
		return p.Lit
	}
	parts := make([]string, len(p.Args))
	for i, a := range p.Args {
		parts[i] = patternShape(a)
	}
	return strconv.Itoa(int(p.Kind)) + p.Name + "(" + strings.Join(parts, ",") + ")"
}

// poly reads an integer value back as a polynomial over atoms (the
// read-backs of its non-arithmetic parts).
func (e *evaluator) poly(v *value, lvl int) (*LinExpr, bool) {
	switch v.kind {
	case vLitV:
		if !strings.HasPrefix(v.name, "int:") {
			return nil, false
		}
		n, err := strconv.ParseInt(v.name[4:], 10, 64)
		return linConstant(n), err == nil
	case vPrimV:
		if len(v.args) != 2 || (v.name != "+" && v.name != "-" && v.name != "*") {
			return nil, false
		}
		a, ok1 := e.poly(v.args[0], lvl)
		c, ok2 := e.poly(v.args[1], lvl)
		if !ok1 || !ok2 {
			return nil, false
		}
		switch v.name {
		case "+":
			return a, addLinChecked(a, c, 1) == nil
		case "-":
			return a, addLinChecked(a, c, -1) == nil
		}
		p, err := mulLin(a, c)
		return p, err == nil
	case vNeu:
		return linAtom("(" + e.quote(v, lvl) + ")"), true
	}
	return nil, false
}

// conv decides definitional equality of two values (η for functions).
func (e *evaluator) conv(a, b *value, lvl int) bool {
	if a.kind == vLamV || b.kind == vLamV {
		if a.kind != vLamV && b.kind != vLamV {
			return false
		}
		x := neutralVar(lvl, "")
		dom := a.dom
		if a.kind != vLamV {
			dom = b.dom
		}
		if e.spropValue(dom) {
			x = &value{kind: vProofV} // all inhabitants of an SProp are one
		}
		return e.conv(e.apply(a, x), e.apply(b, x), lvl+1)
	}
	if a.kind == vProofV || b.kind == vProofV {
		return a.kind == b.kind
	}
	return e.quote(a, lvl) == e.quote(b, lvl)
}

// defEqIn reports whether two terms are definitionally equal in k.
func defEqIn(k *kenv, a, b *Term) bool {
	if eq, known := simpleDefEq(a, b); known {
		return eq
	}
	e := newEvaluator(k)
	lvl := 0
	if k != nil {
		lvl = len(k.bindings)
	}
	return e.conv(e.eval(a, nil), e.eval(b, nil), lvl)
}

// whnfTerm normalizes a type to the head form the checker inspects: a
// reduced application of a type constructor, Π, Σ, sort, refinement or
// sum, read back as a term.
func whnfType(k *kenv, t *Term) *Term {
	t = typeBase(t)
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KVar, KApp:
		e := newEvaluator(k)
		v := e.eval(t, nil)
		if r := e.readType(v); r != nil {
			return r
		}
	}
	return t
}

// readType reads a type value back as a term when its head is a type
// former (arguments are read back as terms too).
func (e *evaluator) readType(v *value) *Term {
	switch v.kind {
	case vTyConV:
		out := &Term{Kind: KCon, Name: v.name}
		if v.name == "+" {
			out = &Term{Kind: KSum}
		}
		for _, a := range v.args {
			r := e.readTerm(a)
			if r == nil {
				return nil
			}
			out.Args = append(out.Args, r)
		}
		return out
	case vSortV:
		switch v.name {
		case "Prop":
			return &Term{Kind: KProp}
		case "SProp":
			return &Term{Kind: KSProp}
		}
		return &Term{Kind: KType, Universe: uint32(v.level)}
	}
	return nil
}

// readTerm reads back a first-order value (constructors, literals,
// context variables, arithmetic) as a term.
func (e *evaluator) readTerm(v *value) *Term {
	switch v.kind {
	case vTyConV, vSortV:
		return e.readType(v)
	case vLitV:
		i := strings.IndexByte(v.name, ':')
		out := &Term{Kind: KLit, Name: v.name[:i], Text: v.name[i+1:]}
		if out.Name == "int" {
			n, _ := strconv.ParseInt(out.Text, 10, 64)
			out.Value = uint64(n)
		}
		return out
	case vCtorV:
		out := &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: v.name}}}
		for _, a := range v.args {
			r := e.readTerm(a)
			if r == nil {
				return nil
			}
			out.Args = append(out.Args, r)
		}
		if len(v.args) == 0 {
			return out.Args[0]
		}
		return out
	case vPrimV:
		out := &Term{Kind: KPrim, Name: v.name}
		for _, a := range v.args {
			r := e.readTerm(a)
			if r == nil {
				return nil
			}
			out.Args = append(out.Args, r)
		}
		return out
	case vUnitV:
		return &Term{Kind: KUnit}
	case vNeu:
		if len(v.spine) == 0 {
			if v.level >= 0 && e.k != nil && v.level < len(e.k.bindings) {
				return &Term{Kind: KVar, Name: e.k.bindings[v.level].Name}
			}
			if v.level == -1 {
				return &Term{Kind: KVar, Name: v.name}
			}
		}
	}
	return nil
}

func rowKey(r Row) string {
	if len(r.Labels) == 0 && r.Tail == "" {
		return ""
	}
	return r.Normalize().String()
}

func gradeKey(g Grade) string {
	if g.Op == 0 && g.Value == 0 && g.Name == "" && len(g.Args) == 0 && g.Text == "" {
		return ""
	}
	return "[" + g.String() + "]"
}
