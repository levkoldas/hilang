package core

import (
	"errors"
	"fmt"
	"hilang/internal/core/track"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"strconv"
	"strings"
)

// kBinding is a kernel context entry. A binding with a Value is a
// definition (a let, or an index equation of a dependent match): the
// normalizer unfolds it.
type kBinding struct {
	Name  string
	Type  *Term
	Mult  ir.Mult
	Value *Term
}

// kenv is a kernel context. Its global tables are track tables: in an
// admission check every read of them is recorded (declmemo.go).
type kenv struct {
	bindings  []kBinding
	globals   *track.Table[*Term]
	effects   *track.Table[[]*Op]
	ctors     *track.Table[*Term]
	protocols *track.Table[[]*protocolRole] // protocol roles by role name
	file      hash.Hash
	defs      *track.Table[*Decl]     // definitions δ may unfold
	data      *track.Table[*dataInfo] // inductive families
	ctorInfo  *track.Table[*ctorInfo] // their constructors
	// native are the effects declared @[native], whose operations the
	// target performs when no handler does (std::io's Io).
	native *track.Table[bool]
	// oracle settles the arithmetic questions checking asks.
	oracle *oracle
}

// define binds name to a value of type typ.
func (k *kenv) define(name string, typ, val *Term) *kenv {
	n := k.bind(name, typ, ir.Unrestricted)
	n.bindings[len(n.bindings)-1].Value = val
	return n
}

// withMult sets the multiplicity of the innermost binding.
func (k *kenv) withMult(m ir.Mult) *kenv {
	k.bindings[len(k.bindings)-1].Mult = m
	return k
}

// ctorData is the family a constructor builds.
func (k *kenv) ctorData(name string) *dataInfo {
	if k == nil {
		return nil
	}
	if ci := k.ctorInfo.At(name); ci != nil {
		return ci.data
	}
	return nil
}

// registerData records a data declaration's family structure and the
// types of its type constructor, constructors and eliminator.
func (k *kenv) registerData(d *Decl) error {
	info, ctors, err := dataInfoOf(d)
	if err != nil {
		return typeError(d.Span, "%v", err)
	}
	if old := k.data.At(d.Name); old != nil {
		info.order = old.order
	} else {
		info.order = k.data.Len()
	}
	k.data.Set(d.Name, info)
	k.globals.Set(d.Name, dataTypeOf(info))
	for _, c := range d.Ctors {
		k.ctors.Set(c.Name, c.Type)
		k.globals.Set(c.Name, c.Type)
		k.ctorInfo.Set(c.Name, ctors[c.Name])
	}
	return nil
}

// registerRecursors gives every registered family its (joint) recursor,
// once the families of the module are all registered: a recursor's type
// depends on the family's whole mutually inductive block. The block's
// first family also names the recursors of the block's auxiliary members
// (nested.go).
func (k *kenv) registerRecursors() {
	for name, info := range k.data.All() {
		block := dataBlock(k, name)
		for _, m := range block {
			if err := sameParameters(info, m); err != nil {
				block = []*dataInfo{info} // checkData reports the mismatch
				break
			}
		}
		L := recLayoutOf(k, info, block)
		k.globals.Set(name+".rec", L.recursorType(L.member(info)))
		if L.member(info) == 0 {
			for j := L.block; j < len(L.members); j++ {
				k.globals.Set(L.members[j].rec, L.recursorType(j))
			}
		}
	}
}

// findOperation finds an operation by label (`E.op`, `E<T>.op`), or by
// bare name when exactly one effect declares it.
func findOperation(effects *track.Table[[]*Op], name string) *Op {
	if eff, op := splitLabel(name); eff != "" {
		for _, o := range effects.At(effectBase(eff)) {
			if o.Name == op {
				return o
			}
		}
		return nil
	}
	if ops := effects.At(name); len(ops) != 0 {
		return ops[0]
	}
	var found *Op
	for _, ops := range effects.All() {
		for _, op := range ops {
			if op.Name == name {
				if found != nil {
					return nil
				}
				found = op
			}
		}
	}
	return found
}

func (k *kenv) bind(name string, typ *Term, mult ir.Mult) *kenv {
	if k == nil {
		k = &kenv{globals: track.Wrap[*Term](nil), effects: track.Wrap[[]*Op](nil), ctors: track.Wrap[*Term](nil),
			protocols: track.Wrap[[]*protocolRole](nil), defs: track.Wrap[*Decl](nil),
			data: track.Wrap[*dataInfo](nil), ctorInfo: track.Wrap[*ctorInfo](nil), native: track.Wrap[bool](nil)}
	}
	n := *k
	n.bindings = append(append([]kBinding(nil), k.bindings...), kBinding{Name: name, Type: typ, Mult: mult})
	return &n
}

func (k *kenv) lookup(name string) (*kBinding, bool) {
	if k == nil {
		return nil, false
	}
	for i := len(k.bindings) - 1; i >= 0; i-- {
		if k.bindings[i].Name == name {
			return &k.bindings[i], true
		}
	}
	return nil, false
}

func (k *kenv) globalType(name string) (*Term, bool) {
	if k == nil {
		return nil, false
	}
	if t, ok := k.globals.Get(name); ok {
		return t, true
	}
	return builtinType(name)
}

func typeError(span ir.Span, format string, args ...any) error {
	return Diagnostic{Code: "core-type", Span: span, Message: fmt.Sprintf(format, args...)}
}

func con(name string) *Term {
	return &Term{Kind: KCon, Name: name}
}

func unitType() *Term { return con("Unit") }
func boolType() *Term { return con("Bool") }
func propType() *Term { return &Term{Kind: KProp} }

func unwrapComputation(t *Term) *Term {
	if t != nil && t.Kind == KComputation && len(t.Args) > 0 {
		return t.Args[0]
	}
	return t
}

// exnLabel is the effect label of throwing a value of type payload.
func exnLabel(payload *Term) string {
	t := typeBase(payload)
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = typeBase(t.Args[0])
	}
	if t == nil {
		return "exn<E>"
	}
	if t.Kind == KCon && len(t.Args) == 0 {
		return "exn<" + t.Name + ">"
	}
	return "exn<" + t.String() + ">"
}

// primResultType is the type of an integer or boolean primitive (C1):
// comparisons and connectives are Bool; + and * of Nat operands are Nat;
// a subtraction is Nat only as claimed (a verification condition proves
// the claim); everything else is Int.
func primResultType(name string, a, b, claimed *Term) *Term {
	switch name {
	case "=", "≡", "≠", "≤", "≥", "<", ">", "∈", "∉", "==", "!=", "<=", ">=", "&&", "||", "∧", "∨":
		return boolType()
	case "+", "*":
		if isNatType(a) && isNatType(b) {
			return con("Nat")
		}
	case "-":
		if claimed != nil && isNatType(claimed) {
			return con("Nat")
		}
	}
	return con("Int")
}

// inferPrim types the integer, boolean and float primitives from their
// operands; ok is false for other primitives.
func inferPrim(k *kenv, t *Term) (*Term, bool, error) {
	if len(t.Args) != 2 {
		return nil, false, nil
	}
	switch t.Name {
	case "+", "-", "*", "/", "%", "=", "≡", "≠", "≤", "≥", "<", ">", "==", "!=", "<=", ">=", "&&", "||", "∧", "∨",
		PrimAddWrap, PrimSubWrap, PrimMulWrap, DivUnchecked, ModUnchecked, "&", "|", "^", "<<", ">>", "pow":
	default:
		if isFloatPrim(t.Name) {
			for _, a := range t.Args {
				if _, err := infer(k, a); err != nil {
					return nil, true, err
				}
			}
			switch t.Name {
			case "fadd", "fsub", "fmul", "fdiv":
				return con("Float"), true, nil
			}
			return boolType(), true, nil
		}
		return nil, false, nil
	}
	a, err := infer(k, t.Args[0])
	if err != nil {
		return nil, true, err
	}
	b, err := infer(k, t.Args[1])
	if err != nil {
		return nil, true, err
	}
	if a == nil || b == nil {
		return nil, true, typeError(t.Span, "operand of %s has no type", t.Name)
	}
	out := primResultType(t.Name, a, b, t.Type)
	out.Effect = rowUnion(unwrapComputation(a).Effect, unwrapComputation(b).Effect)
	return out, true, nil
}

func isFloatPrim(name string) bool {
	for _, v := range FloatPrim {
		if v == name {
			return true
		}
	}
	return false
}

func checkFormula(k *kenv, f *Formula) error {
	if f == nil {
		return errors.New("core: nil formula")
	}
	switch f.Kind {
	case FormTrue, FormFalse:
		return nil
	case FormAnd, FormOr:
		if len(f.Args) == 0 {
			return errors.New("core: empty connective")
		}
		for _, a := range f.Args {
			if err := checkFormula(k, a); err != nil {
				return err
			}
		}
		return nil
	case FormNot:
		if len(f.Args) != 1 {
			return errors.New("core: malformed negation")
		}
		return checkFormula(k, f.Args[0])
	case FormForall, FormExists:
		if len(f.Args) != 1 || !isBoundName(f.Var) {
			return errors.New("core: malformed quantifier")
		}
		for _, l := range []*LinExpr{f.Left, f.Right} {
			if l != nil {
				if err := checkFormulaVars(k, &Formula{Kind: FormAtom, Left: l, Right: &LinExpr{}}); err != nil {
					return err
				}
			}
		}
		return checkFormula(k, f.Args[0])
	default:
		if f.Left == nil || f.Right == nil {
			return errors.New("core: malformed atom")
		}
		return checkFormulaVars(k, f)
	}
}

// checkFormulaVars checks that the free variables of an atom are bound
// (quantified variables are bound by their quantifier).
func checkFormulaVars(k *kenv, f *Formula) error {
	vars := map[string]bool{}
	formulaVars(f, vars)
	for name := range vars {
		if _, ok := k.lookup(name); !ok {
			if g, ok2 := k.globalType(name); !ok2 || g == nil {
				if _, ctor := k.ctors.Get(name); !ctor {
					return fmt.Errorf("core: unbound refinement variable %s", name)
				}
			}
		}
	}
	return nil
}

func effectLabelName(name string) string {
	if i := strings.Index(name, "("); i >= 0 {
		return name[:i]
	}
	return name
}

// resultTypeOf is an operation's result type: the codomain of its Π
// (after its implicit type parameters), or the type itself for an
// operation without parameters (`get : Nat`).
func resultTypeOf(t *Term) *Term {
	if t == nil {
		return unitType()
	}
	for t.Kind == KPi && len(t.Args) > 0 {
		if len(t.Binds) > 0 && !t.Binds[0].Implicit {
			return t.Args[0]
		}
		t = t.Args[0]
	}
	return t
}

// ctorSignature splits a constructor type into its field types and result
// (the erased parameter and index binders are not fields).
func ctorSignature(ty *Term) ([]*Term, *Term) {
	var fields []*Term
	for ty != nil && ty.Kind == KPi && len(ty.Binds) > 0 && len(ty.Args) > 0 {
		for _, b := range ty.Binds {
			if !b.Implicit {
				fields = append(fields, b.Type)
			}
		}
		ty = ty.Args[0]
	}
	return fields, ty
}

// simpleDefEq compares terms that are already in the first-order
// fragment. Other shapes (including proofs) still normalize fully.
func simpleDefEq(a, b *Term) (equal, known bool) {
	if a == nil || b == nil || a.Kind != b.Kind {
		return false, false
	}
	switch a.Kind {
	case KVar:
		if a.Name == b.Name {
			return true, true
		}
	case KLit:
		return a.Text == b.Text, true
	case KType:
		return a.Universe == b.Universe, true
	case KProp, KSProp:
		return true, true
	case KCon, KProd:
		if len(a.Args) != len(b.Args) {
			return false, false
		}
		eq := a.Kind == KProd || a.Name == b.Name
		for i, arg := range a.Args {
			same, ok := simpleDefEq(arg, b.Args[i])
			if !ok {
				return false, false
			}
			eq = eq && same
		}
		return eq, true
	}
	return false, false
}

// alphaEqual reports whether two terms are the same term up to the names
// of their bound variables (α-equivalence): λ, Π and Σ telescopes, let,
// match-arm pattern variables and a refinement's variable bind; every
// other name (globals, constructors, operations, free variables) must be
// the same. Effect rows, grades, multiplicities and refinement
// predicates are part of a term's identity; proofs are compared by the
// proposition they prove. It is the syntactic equality of the kernel;
// definitional equality (defEqIn) is decided by NbE.
func alphaEqual(a, b *Term) bool { return alphaEq(a, b, nil) }

// alphaScope pairs the variables two terms bind at the same position,
// innermost first; level is the position's de Bruijn level.
type alphaScope struct {
	a, b   string
	level  int
	parent *alphaScope
}

func (s *alphaScope) bind(a, b string) *alphaScope {
	level := 0
	if s != nil {
		level = s.level + 1
	}
	return &alphaScope{a: a, b: b, level: level, parent: s}
}

// sameVar decides two variable occurrences: bound at the same binder, or
// both free with the same name.
func (s *alphaScope) sameVar(a, b string) bool {
	for p := s; p != nil; p = p.parent {
		if p.a == a || p.b == b {
			return p.a == a && p.b == b
		}
	}
	return a == b
}

// renamings maps each side's bound variables to their levels, for the
// formulas of refinements (whose atoms name variables by text).
func (s *alphaScope) renamings() (ra, rb map[string]string) {
	ra, rb = map[string]string{}, map[string]string{}
	for p := s; p != nil; p = p.parent {
		lvl := "$" + strconv.Itoa(p.level)
		if _, shadowed := ra[p.a]; !shadowed {
			ra[p.a] = lvl
		}
		if _, shadowed := rb[p.b]; !shadowed {
			rb[p.b] = lvl
		}
	}
	return ra, rb
}

func alphaEq(a, b *Term, s *alphaScope) bool {
	if a == nil || b == nil {
		return a == b
	}
	if a.Kind == KProof || b.Kind == KProof {
		return proofGoal(a) == proofGoal(b)
	}
	if a.Kind != b.Kind || a.Text != b.Text || a.Value != b.Value || a.Universe != b.Universe || a.Mult != b.Mult ||
		len(a.Args) != len(b.Args) || len(a.Binds) != len(b.Binds) || len(a.Cases) != len(b.Cases) ||
		rowKey(a.Effect) != rowKey(b.Effect) || gradeKey(a.Grade) != gradeKey(b.Grade) ||
		!samePattern(a.Pattern, b.Pattern) {
		return false
	}
	switch a.Kind {
	case KVar:
		return s.sameVar(a.Name, b.Name)
	case KRefine:
		inner := s.bind(a.Name, b.Name)
		if !alphaFormula(a.Formula, b.Formula, inner) {
			return false
		}
		return alphaArgs(a.Args, b.Args, s)
	case KLet:
		if len(a.Binds) == 0 || len(a.Args) == 0 {
			break
		}
		if !alphaBinding(a.Binds[0], b.Binds[0], s) || !alphaEq(a.Args[0], b.Args[0], s) {
			return false
		}
		return alphaArgs(a.Args[1:], b.Args[1:], s.bind(a.Binds[0].Name, b.Binds[0].Name))
	case KMatch:
		if !alphaArgs(a.Args, b.Args, s) {
			return false
		}
		for i, ca := range a.Cases {
			cb := b.Cases[i]
			if !samePattern(ca.Pattern, cb.Pattern) {
				return false
			}
			inner := s
			va, vb := patternOrder(ca.Pattern), patternOrder(cb.Pattern)
			for j := range va {
				inner = inner.bind(va[j], vb[j])
			}
			if !alphaEq(ca.Body, cb.Body, inner) {
				return false
			}
		}
		return true
	}
	if a.Name != b.Name || !alphaFormula(a.Formula, b.Formula, s) {
		return false
	}
	// Any other binders (λ, Π, Σ telescopes, borrow, a perform's instance)
	// scope over the rest of the telescope and the node's arguments.
	inner := s
	for i, ba := range a.Binds {
		if !alphaBinding(ba, b.Binds[i], inner) {
			return false
		}
		inner = inner.bind(ba.Name, b.Binds[i].Name)
	}
	return alphaArgs(a.Args, b.Args, inner)
}

func alphaArgs(as, bs []*Term, s *alphaScope) bool {
	for i := range as {
		if !alphaEq(as[i], bs[i], s) {
			return false
		}
	}
	return true
}

func alphaBinding(a, b *Binding, s *alphaScope) bool {
	return a.Mult == b.Mult && a.Implicit == b.Implicit && a.Instance == b.Instance && alphaEq(a.Type, b.Type, s)
}

func alphaFormula(a, b *Formula, s *alphaScope) bool {
	if a == nil || b == nil {
		return a == b
	}
	ra, rb := s.renamings()
	return formulaKey(renameFormula(a, ra, nil)) == formulaKey(renameFormula(b, rb, nil))
}

// samePattern compares two patterns up to the names of their variables
// (constructor names and literals must agree).
func samePattern(a, b *Pattern) bool {
	if a == nil || b == nil {
		return a == b
	}
	return patternShape(a) == patternShape(b)
}

func proofGoal(t *Term) string {
	if t.Proof != nil {
		return t.Proof.Goal
	}
	return t.Text
}

// eraseRefinements strips refinements down to the base type.
func eraseRefinements(t *Term) *Term {
	t = unwrapComputation(t)
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t
}

// branchJoin is the type of a conditional whose branches have types a and
// b: their common type, or their common base when they differ only in
// refinements (a refinement type is a subtype of its base).
func branchJoin(k *kenv, a, b *Term) (*Term, error) {
	if a == nil || b == nil {
		return nil, fmt.Errorf("a branch has no type")
	}
	never := func(t *Term) bool {
		t = unwrapComputation(t)
		return t != nil && t.Kind == KCon && t.Name == "Never"
	}
	switch {
	case never(a):
		return b, nil
	case never(b):
		return a, nil
	}
	if defEqIn(k, unwrapComputation(a), unwrapComputation(b)) {
		return a, nil
	}
	if ea, eb := eraseRefinements(a), eraseRefinements(b); defEqIn(k, ea, eb) {
		return ea, nil
	}
	if va, vb := valueBase(a), valueBase(b); defEqIn(k, va, vb) {
		return va, nil // Nat and Int join at Int
	}
	return nil, fmt.Errorf("branches have different types: %s and %s", a, b)
}
