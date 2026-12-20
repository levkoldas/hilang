package core

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// Resource contracts (specification §2.6, implementation §3.4 and §3.8).
//
//   - `allocation ≤ g` bounds the bytes of arena memory one call
//     allocates, its callees' included (the Alloc grade). Memory is only
//     ever released, so the bound also covers the peak. `no_alloc` is
//     `allocation ≤ 0` plus a row without an alloc effect.
//   - `stack ≤ g` bounds the activation frames of HILANG functions one
//     call occupies at its deepest, its own included (the Stack grade,
//     counted in frames); builtins run inline and take none.
//
// g is a grade expression over the function's Int and Nat parameters.
// The amount is measured from the elaborated body: an allocation costs
// the bytes of what it builds (arrays a length word and a word per
// element, boxed constructors a word per field plus a tag word when the
// type has several constructors), a call costs the callee's declared
// bound at its arguments or, without one, the callee's own measured
// amount; sequencing adds allocations and takes the deeper of two stacks,
// a branch costs its dearer side under its condition. The amount is a set
// of paths, each an affine expression in the parameters with the branch
// conditions leading to it; the kernel's arithmetic prover must prove
// every path's amount within the bound under the parameters' refinements
// and the requires clauses, and its certificate is replayed.
//
// A call of a member of the function's own recursion group costs the
// member's declared bound at the call's arguments: the induction
// hypothesis, sound by well-founded induction on the group's termination
// measure (termination.go proves it). A recursive callee without a
// declared bound has no stack bound, and an allocation bound only when no
// activation on the cycle allocates. Closures, calls of function values,
// operations run by handlers not known here, lengths that are not
// affine in the parameters and copies of shared arrays make the amount
// unknown, and the contract is rejected where that happens.

type resource uint8

const (
	resAlloc resource = iota
	resStack
)

func (r resource) String() string {
	if r == resAlloc {
		return "allocation"
	}
	return "stack"
}

func (r resource) unit() string {
	if r == resAlloc {
		return "bytes"
	}
	return "frames"
}

// arenaWord is the size of an arena word.
const arenaWord = 8

// maxUsePaths bounds the paths an amount is tracked along; beyond it the
// paths lose their conditions.
const maxUsePaths = 64

// usePath is one way the amount comes about: the amount when the
// conditions hold, and where its first non-zero part arises.
type usePath struct {
	amount *LinExpr
	conds  []string
	site   ir.Span
}

// resUse is a measured amount: the largest amount of a path whose
// conditions hold, or no static bound (why, at).
type resUse struct {
	paths []usePath
	why   string
	at    ir.Span
}

func zeroUse() resUse { return resUse{paths: []usePath{{amount: &LinExpr{}}}} }

func amountUse(l *LinExpr, at ir.Span) resUse {
	return resUse{paths: []usePath{{amount: l, site: at}}}
}

func unboundedUse(at ir.Span, format string, args ...any) resUse {
	return resUse{why: fmt.Sprintf(format, args...), at: at}
}

func (u resUse) bounded() bool { return u.why == "" }

func isZeroLin(l *LinExpr) bool { return l == nil || isConstLin(l) && l.Const == 0 }

func (u resUse) isZero() bool {
	if !u.bounded() {
		return false
	}
	for _, p := range u.paths {
		if !isZeroLin(p.amount) {
			return false
		}
	}
	return true
}

// join is the amount of either: the paths of both.
func join(a, b resUse) resUse {
	switch {
	case !a.bounded():
		return a
	case !b.bounded():
		return b
	case a.isZero():
		return b
	case b.isZero():
		return a
	}
	return compactUse(append(slices.Clip(a.paths), b.paths...))
}

// under adds a condition to every path.
func under(u resUse, cond string) resUse {
	if !u.bounded() || cond == "" {
		return u
	}
	out := make([]usePath, len(u.paths))
	for i, p := range u.paths {
		p.conds = append(slices.Clip(p.conds), cond)
		out[i] = p
	}
	return resUse{paths: out}
}

// compactUse removes duplicate paths; past maxUsePaths the conditions
// are dropped (a weaker hypothesis is sound) and the constant amounts
// merged into their maximum.
func compactUse(paths []usePath) resUse {
	seen := map[string]bool{}
	out := paths[:0:0]
	for _, p := range paths {
		key := p.amount.String() + "|" + strings.Join(p.conds, "∧")
		if !seen[key] {
			seen[key] = true
			out = append(out, p)
		}
	}
	if len(out) <= maxUsePaths {
		return resUse{paths: out}
	}
	var merged []usePath
	byAmount := map[string]bool{}
	var top *usePath
	for _, p := range out {
		if isConstLin(p.amount) {
			if top == nil || p.amount.Const > top.amount.Const {
				q := usePath{amount: p.amount, site: p.site}
				top = &q
			}
			continue
		}
		if key := p.amount.String(); !byAmount[key] {
			byAmount[key] = true
			merged = append(merged, usePath{amount: p.amount, site: p.site})
		}
	}
	if top != nil {
		merged = append(merged, *top)
	}
	if len(merged) > maxUsePaths {
		return unboundedUse(merged[0].site, "the amount differs along more than %d paths", maxUsePaths)
	}
	return resUse{paths: merged}
}

// resourceCheck measures one resource over a module's functions.
type resourceCheck struct {
	k         *kenv
	res       resource
	model     *byteModel
	functions *track.Table[*Decl]
	consts    *track.Table[*LinExpr]  // parameterless functions with a constant value
	unique    *track.Table[*uniqueFn] // the module's uniqueness facts (uniqueness.go)
	group     map[string]bool         // the checked function's recursion group
	memo      map[string]resUse       // measured amounts of callees without a bound, in their parameters
	active    map[string]bool         // functions being measured
	hit       map[string]bool         // active functions a recursive call reached
	fresh     int
}

// byteModel is the arena cost of the values a module builds.
type byteModel struct {
	boxed *track.Table[int64] // constructor → arena bytes of one value
	flags *track.Table[bool]  // "userIo": a user effect named Io shadows std::io's native one
}

// newByteModel computes the arena bytes of one value of each
// constructor: a word per runtime field, plus a tag word when the type
// has several constructors; enums, single-field, sentinel and packed
// types are unboxed.
func newByteModel(decls []Decl, sp *track.Space, o *oracle) (*byteModel, error) {
	boxed, userIo, err := constructorBytes(decls, o)
	if err != nil {
		return nil, err
	}
	m := &byteModel{boxed: newTable(sp, tableBoxed, int64Print), flags: newTable(sp, tableModelFlags, boolPrint)}
	for c, n := range boxed {
		m.boxed.Set(c, n)
	}
	m.flags.Set("userIo", userIo)
	return m, nil
}

// userIo reports whether a user effect named Io shadows std::io's native one.
func (m *byteModel) userIo() bool { return m.flags.At("userIo") }

// constructorBytes is the byte model of decls: the arena bytes of each
// constructor, and whether a user effect named Io is declared.
func constructorBytes(decls []Decl, o *oracle) (boxed map[string]int64, userIo bool, err error) {
	boxed = map[string]int64{}
	for i := range decls {
		d := &decls[i]
		if d.Kind == "effect" && d.Name == "Io" && !d.HasAttr("native") {
			userIo = true
		}
		if d.Kind != "data" || len(d.Ctors) == 0 {
			continue
		}
		hint, err := reprOf(d, o)
		if err != nil {
			return nil, false, typeError(d.Span, "%s: %v", d.Name, err)
		}
		nullary := true
		arity := make(map[string]int, len(d.Ctors))
		for _, c := range d.Ctors {
			arity[c.Name] = runtimeFields(c.Type)
			nullary = nullary && arity[c.Name] == 0
		}
		for _, c := range d.Ctors {
			n := int64(arity[c.Name])
			switch {
			case hint != nil, nullary, len(d.Ctors) == 1 && n == 1:
				n = 0
			case len(d.Ctors) > 1:
				n++
			}
			boxed[c.Name] = n * arenaWord
		}
	}
	return boxed, userIo, nil
}

// ConstructorBytes is the arena bytes of one value of each constructor
// of a module's data types (the byte model of the allocation bound,
// shared with footprint-grade).
func ConstructorBytes(decls []Decl) (map[string]int64, error) {
	boxed, _, err := constructorBytes(decls, searchingOracle())
	return boxed, err
}

// BuiltinAllocates reports whether a builtin may allocate.
func BuiltinAllocates(name string) bool { return !slices.Contains(nonAllocatingBuiltins, name) }

// OperationAllocates reports whether an operation of std::io's native
// handler may allocate.
func OperationAllocates(op string) bool { return !nonAllocatingOps[op] }

// BuiltBytes is the arena bytes of the block a pair (its components) or
// an injection (its tag and payload) builds; ok is false for other terms.
func BuiltBytes(t *Term) (bytes int64, ok bool) {
	switch t.Kind {
	case KProd:
		return int64(len(t.Args)) * arenaWord, true
	case KInl, KInr:
		return 2 * arenaWord, true
	}
	return 0, false
}

// runtimeFields counts a constructor's fields that are not erased.
func runtimeFields(t *Term) int {
	n := 0
	for t != nil && t.Kind == KPi && len(t.Binds) > 0 && len(t.Args) > 0 {
		for _, b := range t.Binds {
			if b.Mult != ir.Erased {
				n++
			}
		}
		t = t.Args[0]
	}
	return n
}

// nonAllocatingBuiltins never allocate.
var nonAllocatingBuiltins = []string{"array_len", "array_get", ArrayGetUnchecked, ArrayGetLast, ArrayGetLastUnchecked,
	ArraySetInPlace, ArraySetInPlaceUnchecked, "matrix_rows", "matrix_cols", "matrix_get",
	"string_len", "string_byte", "string_eq", "print_int", "print_string",
	"atomic_get", "atomic_set", "atomic_add", "atomic_cas", "join", "channel_peer",
	"float_of_int", "int_of_float", "float_sqrt", "float_bits", "float_from_bits",
	"popcount", "clz", "ctz", "mulhi", "umulhi", "sbi_call", "sbi_value", "char_code", "char_of_code",
	// The prefetch hint and the generation check allocate nothing;
	// numa_bind releases its scratch word at once.
	"array_prefetch", "generation_check", "numa_bind",
	// Device accesses (mmio.go).
	"mmio_read8", "mmio_read16", "mmio_read32", "mmio_read64",
	"mmio_write8", "mmio_write16", "mmio_write32", "mmio_write64", "mmio_barrier"}

// nonAllocatingOps are the operations of std::io's native handler that
// write through the static output buffer without allocating.
var nonAllocatingOps = map[string]bool{"Io.write": true, "Io.writeInt": true, "Io.poll": true}

// checkContracts checks a declaration's effect exclusions and resource
// bounds.
func checkContracts(k *kenv, d *Decl, functions *track.Table[*Decl], model *byteModel, consts *track.Table[*LinExpr], unique *track.Table[*uniqueFn], source hash.Hash) error {
	for _, c := range d.Contracts {
		var bases []string
		switch c.Kind {
		case "no_alloc":
			bases = []string{"alloc"}
		case "no_syscall":
			bases = []string{"io", "net", "sbi"}
		case "no_race":
			bases = []string{"shared", "atom"}
		default:
			continue
		}
		if l, ok := rowMentions(d.Effect, bases...); ok {
			return typeError(c.Span, "%s: %s performs %s", c.Kind, d.Name, l)
		}
	}
	for _, c := range d.Contracts {
		res, grade := resAlloc, c.Grade
		switch c.Kind {
		case "allocation":
		case "stack":
			res = resStack
		case "no_alloc":
			grade = &Grade{Op: ir.GZero}
		default:
			continue
		}
		if grade == nil {
			return typeError(c.Span, "%s has no bound", c.Kind)
		}
		if d.Body == nil {
			return typeError(c.Span, "%s needs a body to measure", c.Kind)
		}
		bound, err := contractBound(d, *grade)
		if err != nil {
			return typeError(c.Span, "%s bound of %s: %v", c.Kind, d.Name, err)
		}
		if bound.op == ir.GInf {
			continue
		}
		rc := &resourceCheck{k: k, res: res, model: model, functions: functions, consts: consts, unique: unique,
			memo: map[string]resUse{}, active: map[string]bool{}, hit: map[string]bool{}}
		if err := rc.prove(d, c, *grade, bound, source); err != nil {
			return err
		}
	}
	return nil
}

// contractBound resolves a bound's grade variables to d's Int and Nat
// parameters.
func contractBound(d *Decl, g Grade) (*gradeBound, error) {
	params := map[string]bool{}
	for _, b := range d.Params {
		if isIntType(b.Type) || isNatType(b.Type) {
			params[b.Name] = true
		}
	}
	return toBound(g, func(g Grade) (*LinExpr, error) {
		var l *LinExpr
		if g.Op == ir.GVar {
			l = linAtom(gradeVarName(g))
		} else {
			var err error
			if l, err = ceilLin(g.Text); err != nil {
				return nil, err
			}
		}
		vars := map[string]bool{}
		for atom := range l.Coeff {
			atomVars(atom, vars)
		}
		for x := range vars {
			if !params[x] {
				return nil, fmt.Errorf("grade variable %s is not an Int or Nat parameter of %s", x, d.Name)
			}
		}
		return l, nil
	})
}

// AllocationBound is the arena bytes one call of d allocates at most when
// d declares a constant bound: `allocation ≤ g` with g independent of
// its parameters, or `no_alloc` (0). checkContracts proved it when the
// module was checked.
func AllocationBound(d *Decl) (uint64, bool) {
	for _, c := range d.Contracts {
		switch {
		case c == nil:
		case c.Kind == "no_alloc":
			return 0, true
		case c.Kind == "allocation" && c.Grade != nil:
			b, err := contractBound(d, *c.Grade)
			if err == nil && b.op == ir.GVar && isConstLin(b.lin) {
				return uint64(max(b.lin.Const, 0)), true
			}
		}
	}
	return 0, false
}

// declaredBound is d's own bound on the resource, if it declares one.
func (c *resourceCheck) declaredBound(d *Decl) (*gradeBound, bool, error) {
	for _, ct := range d.Contracts {
		switch {
		case ct.Kind == c.res.String() && ct.Grade != nil:
			b, err := contractBound(d, *ct.Grade)
			return b, true, err
		case ct.Kind == "no_alloc" && c.res == resAlloc:
			return linBound(&LinExpr{}), true, nil
		}
	}
	return nil, false, nil
}

// prove measures d's body and proves every path within the bound.
func (c *resourceCheck) prove(d *Decl, ct *Contract, grade Grade, bound *gradeBound, source hash.Hash) error {
	c.group = map[string]bool{}
	if !exemptFromTermination(d) {
		for _, g := range recursionGroup(c.k, d, c.functions) {
			c.group[g.Name] = true
		}
	}
	u := c.function(d)
	if !u.bounded() {
		at := u.at
		if at == (ir.Span{}) {
			at = ct.Span
		}
		return typeError(at, "%s ≤ %s of %s not proved: %s", ct.Kind, grade, d.Name, u.why)
	}
	ctx := declContext(d)
	// A grade is a natural number: a bound written with subtraction must
	// be non-negative wherever the function may be called.
	for _, bp := range bound.paths() {
		if !mayBeNegative(bp.amount) {
			continue
		}
		goal := "0 ≤ " + bp.amount.String()
		f, err := decodeFormula(goal)
		if err == nil {
			goal, err = canonText(f)
		}
		if err != nil {
			return typeError(ct.Span, "%s ≤ %s of %s cannot be stated: %v", ct.Kind, grade, d.Name, err)
		}
		hyps := append(slices.Clip(ctx.hyps), bp.conds...)
		atoms := map[string]bool{}
		for _, text := range append([]string{goal}, hyps...) {
			if f, err := decodeFormula(text); err == nil {
				formulaAtoms(f, atoms)
			}
		}
		hyps = append(hyps, log2Facts(atoms)...)
		if err := c.k.oracle.certified(goal, hyps, ctx.ints); err != nil {
			return typeError(ct.Span, "%s ≤ %s of %s: the bound %s may be negative: %v", ct.Kind, grade, d.Name, bp.amount, err)
		}
	}
	for _, p := range u.paths {
		goal, trivial := bound.goal(p.amount)
		if trivial {
			continue
		}
		f, err := decodeFormula(goal)
		if err == nil {
			goal, err = canonText(f)
		}
		if err != nil {
			return typeError(ct.Span, "%s ≤ %s of %s cannot be stated: %v", ct.Kind, grade, d.Name, err)
		}
		hyps := append(slices.Clip(ctx.hyps), p.conds...)
		atoms := map[string]bool{}
		for _, text := range append([]string{goal}, hyps...) {
			if f, err := decodeFormula(text); err == nil {
				formulaAtoms(f, atoms)
			}
		}
		hyps = append(hyps, log2Facts(atoms)...)
		if err := c.k.oracle.certified(goal, hyps, ctx.ints); err != nil {
			at := p.site
			if at == (ir.Span{}) {
				at = ct.Span
			}
			where := ""
			if len(p.conds) > 0 {
				where = " when " + strings.Join(p.conds, " ∧ ")
			}
			verb := "allocate"
			if c.res == resStack {
				verb = "occupy"
			}
			return typeError(at, "%s ≤ %s of %s not proved: it may %s %s %s%s", ct.Kind, grade, d.Name, verb, p.amount, c.res.unit(), where)
		}
	}
	return nil
}

// mayBeNegative reports whether a linear bound has a negative constant or
// coefficient, so that its non-negativity needs a proof.
func mayBeNegative(l *LinExpr) bool {
	if l == nil {
		return false
	}
	if l.Const < 0 {
		return true
	}
	for _, c := range l.Coeff {
		if c < 0 {
			return true
		}
	}
	return false
}

// function measures one call of d, in d's parameters: its body and, for
// the stack, its own frame. A recursive call that reaches d while it is
// measured outside its group's induction counts nothing; d then
// allocates nothing only if no path allocates.
func (c *resourceCheck) function(d *Decl) resUse {
	c.active[d.Name] = true
	env := maps.Collect(c.consts.All())
	unique := map[string]bool{}
	var facts []bool
	if f := c.unique.At(d.Name); f != nil {
		facts = f.params
	}
	for i, p := range d.Params {
		env[p.Name] = linAtom(p.Name)
		if p.Mult == ir.Linear && i < len(facts) && facts[i] {
			unique[p.Name] = true
		}
	}
	u := c.measure(d.Body, env, unique)
	delete(c.active, d.Name)
	if c.hit[d.Name] {
		delete(c.hit, d.Name)
		if !u.isZero() && u.bounded() {
			u = unboundedUse(d.Span, "%s is recursive and allocates on each call; declare its allocation bound", d.Name)
		}
	}
	if c.res == resStack && u.bounded() {
		u = c.seqAdd(u, amountUse(linConstant(1), ir.Span{}))
	}
	return u
}

// seq is the amount of a then b: allocations add up; a stack is as deep
// as the deeper of the two.
func (c *resourceCheck) seq(a, b resUse) resUse {
	if c.res == resStack {
		return join(a, b)
	}
	return c.seqAdd(a, b)
}

func (c *resourceCheck) seqAdd(a, b resUse) resUse {
	switch {
	case !a.bounded():
		return a
	case !b.bounded():
		return b
	case a.isZero():
		return b
	case b.isZero():
		return a
	}
	out := make([]usePath, 0, len(a.paths)*len(b.paths))
	for _, p := range a.paths {
		for _, q := range b.paths {
			amount := cloneLin(p.amount)
			if addLinChecked(amount, q.amount, 1) != nil {
				return unboundedUse(q.site, "the amount overflows")
			}
			site := p.site
			if isZeroLin(p.amount) {
				site = q.site
			}
			out = append(out, usePath{amount: amount, conds: append(slices.Clip(p.conds), q.conds...), site: site})
		}
	}
	return compactUse(out)
}

func (c *resourceCheck) freshAtom() *LinExpr {
	c.fresh++
	return linAtom("r$" + strconv.Itoa(c.fresh))
}

// lin is a term's value as an affine expression in the measured
// function's atoms; nil when it is not linear arithmetic.
func (c *resourceCheck) lin(t *Term, env map[string]*LinExpr) *LinExpr {
	l := midLin(t)
	if l == nil {
		return nil
	}
	out, err := substLin(l, env)
	if err != nil {
		return nil
	}
	return out
}

// linFacts is lin extended with division: see quotientLin.
func (c *resourceCheck) linFacts(t *Term, env map[string]*LinExpr) (*LinExpr, []string) {
	return quotientLin(t, func(x *Term) *LinExpr { return c.lin(x, env) }, c.freshAtom)
}

// quotientLin reads t as affine arithmetic (lin reads the operands), with
// each truncating division by a positive constant, and each right shift
// by a constant (a floor division by a power of two), an unknown
// quotient q made by fresh and bounded by the facts returned: for a ≥ 0,
// k·q ≤ a ≤ k·q + k − 1; for a < 0, the truncating quotient is bounded
// from the other side. A wrapping sum or difference (+% -%) is likewise
// an unknown, related to the exact one by the facts.
func quotientLin(t *Term, lin func(*Term) *LinExpr, fresh func() *LinExpr) (*LinExpr, []string) {
	if l := lin(t); l != nil {
		return l, nil
	}
	if t == nil || t.Kind != KPrim || len(t.Args) != 2 {
		return nil, nil
	}
	a, fa := quotientLin(t.Args[0], lin, fresh)
	if a == nil {
		return nil, nil
	}
	switch t.Name {
	case "+", "-":
		b, fb := quotientLin(t.Args[1], lin, fresh)
		if b == nil {
			return nil, nil
		}
		sign := int64(1)
		if t.Name == "-" {
			sign = -1
		}
		out := cloneLin(a)
		if addLinChecked(out, b, sign) != nil {
			return nil, nil
		}
		return out, append(fa, fb...)
	case "/", DivUnchecked, ">>":
		k := termToLin(t.Args[1])
		if k == nil || !isConstLin(k) || k.Const <= 0 {
			return nil, nil
		}
		floor := t.Name == ">>"
		if floor {
			if k.Const > 62 {
				return nil, nil
			}
			k = linConstant(1 << k.Const)
		}
		q := fresh()
		if !floor {
			fs, err := divFacts(a, k, q)
			if err != nil {
				return nil, nil
			}
			for _, f := range fs {
				text, err := canonText(f)
				if err != nil {
					return nil, nil
				}
				fa = append(fa, text)
			}
			return q, fa
		}
		// A right shift is a floor division: k·q ≤ a ≤ k·q + k − 1.
		kq, err := mulLin(q, k)
		if err != nil {
			return nil, nil
		}
		as, ks, slack := a.String(), kq.String(), formatInt(k.Const-1)
		return q, append(fa, "("+ks+" ≤ "+as+" ∧ "+as+" ≤ "+ks+" + "+slack+")")
	case PrimAddWrap, PrimSubWrap:
		// A wrapping sum is an unknown w in [−2^63, 2^63) that differs
		// from the exact sum e by a multiple of 2^64: w = e, e − 2^64 or
		// e + 2^64 ($P = 2^63), as in the verification conditions.
		b, fb := quotientLin(t.Args[1], lin, fresh)
		if b == nil {
			return nil, nil
		}
		sign := int64(1)
		if t.Name == PrimSubWrap {
			sign = -1
		}
		exact := cloneLin(a)
		if addLinChecked(exact, b, sign) != nil {
			return nil, nil
		}
		w := fresh()
		cases := make([]*Formula, 0, 3)
		for _, k := range []int64{0, -2, 2} {
			e := cloneLin(exact)
			if k != 0 && addLinChecked(e, linAtom(wrapModulus), k) != nil {
				return nil, nil
			}
			cases = append(cases, atomF(cloneLin(w), CompEq, e))
		}
		fa = append(fa, fb...)
		for _, f := range []*Formula{wrapModulusFact(), disj(cases...)} {
			text, err := canonText(f)
			if err != nil {
				return nil, nil
			}
			fa = append(fa, text)
		}
		for name := range w.Coeff {
			fa = append(fa, rangeFacts([]string{name})...)
		}
		return w, fa
	}
	return nil, nil
}

// cond is a branch condition as a formula in the measured function's
// atoms.
func (c *resourceCheck) cond(t *Term, env map[string]*LinExpr) (string, bool) {
	text, ok := midCond(t)
	if !ok {
		return "", false
	}
	f, err := decodeFormula(text)
	if err != nil {
		return "", false
	}
	if f, err = substFormula(f, env); err != nil {
		return "", false
	}
	text, err = canonText(f)
	return text, err == nil
}

// bind binds the names of a binder to unknown values.
func (c *resourceCheck) bind(env map[string]*LinExpr, names ...string) map[string]*LinExpr {
	if len(names) == 0 {
		return env
	}
	out := maps.Clone(env)
	for _, n := range names {
		out[n] = c.freshAtom()
	}
	return out
}

func (c *resourceCheck) measure(t *Term, env map[string]*LinExpr, unique map[string]bool) resUse {
	if t == nil {
		return zeroUse()
	}
	switch t.Kind {
	case KProd, KInl, KInr:
		// Boxed: a pair is a block of its components, an injection a
		// block of its tag and its payload (backend data.go).
		u := c.args(t.Args, env, unique)
		if c.res == resStack {
			return u
		}
		bytes, _ := BuiltBytes(t)
		return c.seq(u, amountUse(linConstant(bytes), t.Span))
	case KLam:
		if c.res == resAlloc {
			return unboundedUse(t.Span, "a closure is allocated")
		}
		return zeroUse()
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) != 1 {
			break
		}
		rhs := c.measure(t.Args[0], env, unique)
		name := t.Binds[0].Name
		inner := maps.Clone(env)
		l, facts := c.linFacts(t.Args[0], env)
		if l == nil {
			l = c.freshAtom()
		}
		inner[name] = l
		// A let is a unique binding when it is linear and its value is
		// unique (uniqueness.go): an update of it is in place.
		innerUnique := unique
		if isUnique := t.Binds[0].Mult == ir.Linear && c.uniqueValue(t.Args[0], env, unique); isUnique != unique[name] {
			innerUnique = maps.Clone(unique)
			innerUnique[name] = isUnique
		}
		body := c.measure(t.Args[1], inner, innerUnique)
		for _, f := range facts {
			body = under(body, f)
		}
		return c.seq(rhs, body)
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		test := c.measure(t.Args[0], env, unique)
		then, els := c.measure(t.Args[1], env, unique), c.measure(t.Args[2], env, unique)
		if f, ok := c.cond(t.Args[0], env); ok {
			then, els = under(then, f), under(els, "¬("+f+")")
		}
		return c.seq(test, join(then, els))
	case KMatch:
		u := zeroUse()
		for _, a := range t.Args {
			u = c.seq(u, c.measure(a, env, unique))
		}
		var scrut *LinExpr
		if len(t.Args) > 0 {
			scrut = c.lin(t.Args[0], env)
		}
		var arms resUse
		for i, cs := range t.Cases {
			arm, cond := c.arm(cs, scrut, env, unique)
			arm = under(arm, cond)
			if i == 0 {
				arms = arm
			} else {
				arms = join(arms, arm)
			}
		}
		if len(t.Cases) == 0 {
			return u
		}
		return c.seq(u, arms)
	case KPerform:
		u := c.args(t.Args, env, unique)
		if c.model.userIo() || !nonAllocatingOps[t.Name] {
			return unboundedUse(t.Span, "operation %s runs a handler not known here", t.Name)
		}
		return u
	case KApp:
		if r, ok := projectInstance(c.k, c.functions, t); ok {
			return c.measure(r, env, unique)
		}
		if len(t.Args) == 0 {
			break
		}
		args := c.args(t.Args[1:], env, unique)
		head := t.Args[0]
		if head.Kind != KVar {
			return c.seq(c.seq(c.measure(head, env, unique), args), unboundedUse(t.Span, "a call of a function value"))
		}
		return c.seq(args, c.call(head.Name, t.Args[1:], t, env, unique))
	case KVar:
		if _, local := env[t.Name]; local {
			return zeroUse()
		}
		if d := c.functions.At(t.Name); d != nil && len(d.Params) == 0 {
			return c.call(t.Name, nil, t, env, unique)
		}
		if bytes, ok := c.model.boxed.Get(t.Name); ok && c.res == resAlloc && bytes > 0 {
			return amountUse(linConstant(bytes), t.Span)
		}
		return zeroUse()
	}
	inner, innerUnique := env, unique
	if len(t.Binds) > 0 {
		names := make([]string, len(t.Binds))
		for i, b := range t.Binds {
			names[i] = b.Name
		}
		inner, innerUnique = c.bind(env, names...), shadowUnique(unique, names)
	}
	u := c.args(t.Args, inner, innerUnique)
	if len(t.Cases) > 0 {
		var arms resUse
		for i, cs := range t.Cases {
			arm, _ := c.arm(cs, nil, inner, innerUnique)
			if i == 0 {
				arms = arm
			} else {
				arms = join(arms, arm)
			}
		}
		u = c.seq(u, arms)
	}
	if t.Kind == KNewRegion && len(t.Args) == 1 && !memoryFree(t.Args[0].Type) {
		if c.res == resStack {
			// A copier calls itself for each field of a nested object
			// but a list's tail: as deep as the value is.
			return c.seq(u, unboundedUse(t.Span, "the evacuation of a region's value recurses as deep as the value"))
		}
		u = evacuationUse(u)
	}
	return u
}

// evacuationUse is the allocation of a region whose value may hold arena
// memory, its body allocating u: the region ends by evacuating the value
// (backend evacuate.go), which allocates a forwarding bitmap of a word per
// 64 words of the region's arena and a result slot (at most u + 16
// bytes: 8·⌈u/512⌉ + 8) and the copies of the value's objects in the
// region (at most u), so 3·u + 16 bounds the region.
func evacuationUse(u resUse) resUse {
	if !u.bounded() {
		return u
	}
	out := make([]usePath, len(u.paths))
	for i, p := range u.paths {
		amount := cloneLin(p.amount)
		if addLinChecked(amount, p.amount, 2) != nil || addLinChecked(amount, linConstant(16), 1) != nil {
			return unboundedUse(p.site, "the amount overflows")
		}
		p.amount = amount
		out[i] = p
	}
	return resUse{paths: out}
}

// args measures terms evaluated in sequence; type arguments are erased.
func (c *resourceCheck) args(ts []*Term, env map[string]*LinExpr, unique map[string]bool) resUse {
	u := zeroUse()
	for _, a := range ts {
		if a != nil && !a.IsType() {
			u = c.seq(u, c.measure(a, env, unique))
		}
	}
	return u
}

// arm measures a match arm with its pattern's names bound; cond is the
// arm's condition on an affine scrutinee (a literal pattern).
func (c *resourceCheck) arm(cs *Case, scrut *LinExpr, env map[string]*LinExpr, unique map[string]bool) (resUse, string) {
	p := cs.Pattern
	cond := ""
	inner := env
	var names []string
	switch {
	case p == nil:
	case p.Kind == PatVar && scrut != nil:
		inner = maps.Clone(env)
		inner[p.Name] = scrut
		names = []string{p.Name}
	case p.Kind == PatLiteral && scrut != nil:
		if n, err := strconv.ParseInt(p.Lit, 0, 64); err == nil {
			cond = scrut.String() + " = " + formatInt(n)
		}
	default:
		names = slices.Sorted(maps.Keys(patternNames(p)))
		inner = c.bind(env, names...)
	}
	// A pattern variable is not a unique binding here: an update of one
	// is counted as a copy.
	return c.measure(cs.Body, inner, shadowUnique(unique, names)), cond
}

// shadowUnique is unique with names rebound as bindings that are not
// unique.
func shadowUnique(unique map[string]bool, names []string) map[string]bool {
	out, cloned := unique, false
	for _, n := range names {
		if out[n] {
			if !cloned {
				out, cloned = maps.Clone(unique), true
			}
			delete(out, n)
		}
	}
	return out
}

// resLocals is the uniqueness judgment's view of a measured body's
// locals: env binds them (with the module's constants, which hold no
// memory), unique marks the unique bindings.
type resLocals struct {
	env    map[string]*LinExpr
	unique map[string]bool
}

func (r resLocals) local(name string) (uniqueBinding, bool) {
	if _, ok := r.env[name]; !ok {
		return uniqueBinding{}, false
	}
	u := r.unique[name]
	return uniqueBinding{linear: u, unique: u}, true
}

// uniqueValue reports whether t evaluates to a unique value.
func (c *resourceCheck) uniqueValue(t *Term, env map[string]*LinExpr, unique map[string]bool) bool {
	j := uniqueJudge{env: kernelUniqueEnv{k: c.k, fns: c.unique}, base: resLocals{env: env, unique: unique}}
	return j.value(t)
}

// call measures a call of a global (or a local function value) with its
// arguments, type arguments included.
func (c *resourceCheck) call(name string, args []*Term, at *Term, env map[string]*LinExpr, unique map[string]bool) resUse {
	if _, local := env[name]; local {
		if len(args) == 0 {
			return zeroUse()
		}
		return unboundedUse(at.Span, "a call of the function value %s", name)
	}
	if bytes, ok := c.model.boxed.Get(name); ok {
		if c.res == resAlloc && bytes > 0 {
			return amountUse(linConstant(bytes), at.Span)
		}
		return zeroUse()
	}
	d := c.functions.At(name)
	if d == nil {
		if IsBuiltin(name) {
			return c.builtin(name, at, env, unique)
		}
		return zeroUse()
	}
	if len(args) < len(d.Params) {
		if c.res == resAlloc {
			return unboundedUse(at.Span, "the partial application of %s allocates a closure", name)
		}
		return zeroUse()
	}
	if d.Body == nil {
		return unboundedUse(at.Span, "%s has no body to measure", name)
	}
	bound, declared, err := c.declaredBound(d)
	if err != nil {
		return unboundedUse(at.Span, "the %s bound of %s: %v", c.res, name, err)
	}
	switch {
	case c.group[name]:
		// The induction hypothesis: the group's members meet their
		// declared bounds at every smaller measure.
		if !declared {
			return unboundedUse(at.Span, "%s is recursive and declares no %s bound", name, c.res)
		}
		return c.boundUse(bound, d, args, at, env)
	case c.active[name]:
		if c.res == resStack {
			return unboundedUse(at.Span, "%s is recursive and declares no stack bound", name)
		}
		c.hit[name] = true
		return zeroUse()
	case declared:
		return c.boundUse(bound, d, args, at, env)
	}
	u, ok := c.memo[name]
	if !ok {
		u = c.function(d)
		if len(c.hit) == 0 {
			c.memo[name] = u
		}
	}
	if !u.bounded() {
		return resUse{why: "via " + name + ": " + u.why, at: u.at}
	}
	return c.instantiate(u, d, args, at, env)
}

// boundUse is a declared bound at a call's arguments.
func (c *resourceCheck) boundUse(b *gradeBound, d *Decl, args []*Term, at *Term, env map[string]*LinExpr) resUse {
	if b.op == ir.GInf {
		return unboundedUse(at.Span, "%s declares no finite %s bound", d.Name, c.res)
	}
	var paths []usePath
	for _, p := range b.paths() {
		paths = append(paths, usePath{amount: p.amount, conds: p.conds})
	}
	return c.instantiate(resUse{paths: paths}, d, args, at, env)
}

// instantiate expresses a callee's amount, in its parameters, at a
// call's arguments; an argument that is not linear arithmetic is an
// unknown value, and the callee's own unknowns are renamed apart.
func (c *resourceCheck) instantiate(u resUse, d *Decl, args []*Term, at *Term, env map[string]*LinExpr) resUse {
	sub := map[string]*LinExpr{}
	var facts []string
	for i, p := range d.Params {
		l, fs := c.linFacts(args[i], env)
		if l == nil {
			l = c.freshAtom()
		}
		sub[p.Name] = l
		facts = append(facts, fs...)
	}
	// The callee's own unknowns, wherever they occur in an atom.
	local := func(atom string) {
		for i := strings.Index(atom, "r$"); i >= 0; {
			j := i + 2
			for j < len(atom) && atom[j] >= '0' && atom[j] <= '9' {
				j++
			}
			if x := atom[i:j]; sub[x] == nil {
				sub[x] = c.freshAtom()
			}
			next := strings.Index(atom[j:], "r$")
			if next < 0 {
				break
			}
			i = j + next
		}
	}
	for _, p := range u.paths {
		for a := range p.amount.Coeff {
			local(a)
		}
		for _, cond := range p.conds {
			if f, err := decodeFormula(cond); err == nil {
				atoms := map[string]bool{}
				formulaAtoms(f, atoms)
				for a := range atoms {
					local(a)
				}
			}
		}
	}
	out := make([]usePath, 0, len(u.paths))
	for _, p := range u.paths {
		amount, err := substLin(p.amount, sub)
		if err != nil {
			return unboundedUse(at.Span, "the amount of %s at this call overflows", d.Name)
		}
		q := usePath{amount: amount, conds: slices.Clip(facts), site: at.Span}
		for _, cond := range p.conds {
			f, err := decodeFormula(cond)
			if err != nil {
				continue
			}
			if f, err = substFormula(f, sub); err != nil {
				continue
			}
			if text, err := canonText(f); err == nil {
				q.conds = append(q.conds, text)
			}
		}
		out = append(out, q)
	}
	return compactUse(out)
}

// builtin measures a builtin call: arrays cost a length word and a word
// per element; an update of an array that is not exclusively owned may
// copy it.
func (c *resourceCheck) builtin(name string, at *Term, env map[string]*LinExpr, unique map[string]bool) resUse {
	if c.res == resStack || slices.Contains(nonAllocatingBuiltins, name) {
		return zeroUse()
	}
	_, args, isArray := ArrayCall(at)
	switch {
	case isArray && name == "array_new" && len(args) > 0:
		n := c.lin(args[0], env)
		if n == nil {
			return unboundedUse(at.Span, "array length %s is not linear arithmetic", args[0])
		}
		if isConstLin(n) {
			return amountUse(linConstant((max(n.Const, 0)+1)*arenaWord), at.Span)
		}
		// A negative length allocates no element.
		bytes, err := mulLin(n, linConstant(arenaWord))
		if err != nil || addLinChecked(bytes, linConstant(arenaWord), 1) != nil {
			return unboundedUse(at.Span, "the length of %s overflows", args[0])
		}
		nonNeg := n.String() + " ≥ 0"
		return join(under(amountUse(bytes, at.Span), nonNeg), under(amountUse(linConstant(arenaWord), at.Span), "¬("+nonNeg+")"))
	case isArray && (name == "array_set" || name == ArraySetUnchecked) && len(args) > 0:
		a := args[0]
		if c.uniqueValue(a, env, unique) {
			return zeroUse()
		}
		atom, ok := pureAtom(a)
		if !ok {
			return unboundedUse(at.Span, "array_set may copy an array of unknown length")
		}
		length, err := substLin(linAtom("len("+atom+")"), env)
		if err != nil {
			return unboundedUse(at.Span, "array_set may copy an array of unknown length")
		}
		bytes, err := mulLin(length, linConstant(arenaWord))
		if err != nil || addLinChecked(bytes, linConstant(arenaWord), 1) != nil {
			return unboundedUse(at.Span, "array_set may copy an array of unknown length")
		}
		return amountUse(bytes, at.Span)
	}
	return unboundedUse(at.Span, "builtin %s allocates an amount not known at compile time", name)
}

// moduleConstants are the parameterless functions whose body is a
// constant: their references have that value.
func moduleConstants(functions *track.Table[*Decl], sp *track.Space) *track.Table[*LinExpr] {
	out := newTable(sp, tableConsts, linPrint)
	for name, d := range functions.All() {
		if len(d.Params) != 0 || d.Body == nil {
			continue
		}
		if l := termToLin(d.Body); l != nil && isConstLin(l) {
			out.Set(name, l)
		}
	}
	return out
}
