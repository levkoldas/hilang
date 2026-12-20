package core

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Lawful classes (choices.md C3). A class states laws in its body,
//
//	class Ord (a : Type) extends Eq a where
//	  le : a -> a -> Bool
//	  @[law] theorem le_total (x : a) (y : a) : le x y = true ∨ le y x = true
//
// and every instance proves them. A law is the declaration C.name
// (modifier class_law): a theorem without a proof whose parameters are
// the class's (erased), the instance [self : C params], then the law's
// binders; its statement applies the methods to self (a method the
// formula calls without its instance takes self). The class's data
// declaration lists its laws (its Fields, dataInfo.laws). An instance
// proves each law of its class as the theorem inst.name (modifier
// instance_law), declared after the instance and listed by it (the
// instance's Fields); the kernel derives the statement each proof must
// have from the law at the instance (instanceLaw) and checks the proof as
// any theorem's.
//
// A law is a fact about every instance, so a proof may instantiate it
// (and any theorem proved from it) at an instance — but only at one
// whose lawfulness is established before the proof, so that no instance
// relies on its own laws: a lawful atom (lawfulAtom) is a quantified
// variable of a class type, an instance whose law proofs are all declared
// before the current declaration applied to lawful atoms, or a
// superclass projection of a lawful atom. The constructor of a class
// with laws appears only as the body of an instance declaration
// (checkClassConstruction), whose superclass instances are lawful before
// it: every value of a lawful class is an instance's, so the laws hold of
// every value a program computes, and the mid-end may rewrite with
// theorems proved from them.
//
// Instantiation is directed: `have (Ord.le_trans o x y z)` adds the law's
// statement at those arguments (premises ⇒ conclusion) to the context
// (PHave). A generalized induction (`induction xs ys`) makes each
// induction hypothesis a local law over the generalized variables, which
// `have (ih _)` instantiates alike.

const (
	modClassLaw    = "class_law"
	modInstanceLaw = "instance_law"
)

func hasModifier(d *Decl, m string) bool { return d != nil && slices.Contains(d.Modifiers, m) }

// lawfulClass is the class ty is, when that class has laws.
func lawfulClass(k *kenv, ty *Term) *dataInfo {
	t := eraseRefinements(typeBase(ty))
	if t == nil || t.Kind != KCon {
		return nil
	}
	info := k.data.At(t.Name)
	if info == nil || !info.class || len(info.laws) == 0 {
		return nil
	}
	return info
}

// mentionsLawfulClass reports whether a type names a class with laws
// anywhere.
func mentionsLawfulClass(k *kenv, t *Term) bool {
	if t == nil {
		return false
	}
	if t.Kind == KCon {
		if info := k.data.At(t.Name); info != nil && info.class && len(info.laws) > 0 {
			return true
		}
	}
	for _, a := range t.Args {
		if mentionsLawfulClass(k, a) {
			return true
		}
	}
	for _, b := range t.Binds {
		if mentionsLawfulClass(k, b.Type) {
			return true
		}
	}
	return false
}

// lawShortName is a law's name within its class.
func lawShortName(class, law string) string { return strings.TrimPrefix(law, class+".") }

// classOfLaw identifies a class law's class and the position of its
// instance parameter (after the class's parameters).
func classOfLaw(k *kenv, d *Decl) (*dataInfo, int, error) {
	n := 0
	for n < len(d.Params) && d.Params[n].Implicit && d.Params[n].Mult == ir.Erased {
		n++
	}
	if n >= len(d.Params) || !d.Params[n].Instance {
		return nil, 0, fmt.Errorf("core: class law %s takes its class's parameters, then the instance", d.Name)
	}
	st := typeBase(d.Params[n].Type)
	if st == nil || st.Kind != KCon {
		return nil, 0, fmt.Errorf("core: class law %s: its instance parameter is not of a class type", d.Name)
	}
	info := k.data.At(st.Name)
	if info == nil || !info.class || len(info.tele) != n || len(st.Args) != n {
		return nil, 0, fmt.Errorf("core: class law %s: %s is not a class applied to the law's parameters", d.Name, st)
	}
	for i, a := range st.Args {
		if a.Kind != KVar || a.Name != d.Params[i].Name {
			return nil, 0, fmt.Errorf("core: class law %s: %s is not a class applied to the law's parameters", d.Name, st)
		}
	}
	if !slices.Contains(info.laws, d.Name) {
		return nil, 0, fmt.Errorf("core: %s is not a law the class %s declares", d.Name, info.name)
	}
	return info, n, nil
}

// replaceVar replaces the variable name by arg in t, the atoms of its
// refinements (nested in applications too) by lin.
func replaceVar(t *Term, name string, arg *Term, lin *LinExpr) (*Term, error) {
	out := substTermLin(t, name, arg, lin)
	sub := map[string]*LinExpr{name: lin}
	var err error
	var walk func(t *Term)
	walk = func(t *Term) {
		if t == nil || err != nil {
			return
		}
		walk(t.Type)
		for _, b := range t.Binds {
			if b.Name == name {
				return // shadowed below
			}
			walk(b.Type)
		}
		if t.Formula != nil && !(t.Kind == KRefine && t.Name == name) {
			var f *Formula
			if f, err = substFormula(t.Formula, sub); err != nil {
				return
			}
			t.Formula = f
		}
		for _, a := range t.Args {
			walk(a)
		}
		for _, c := range t.Cases {
			if !patternBinds(c.Pattern, name) {
				walk(c.Body)
			}
		}
	}
	walk(out)
	return out, err
}

// instanceLaw is the statement an instance's proof of a class law must
// have: the instance's binders, then the law's own parameters at the
// instance's class arguments, with the instance (applied to its binders)
// for self. n is the position of the law's instance parameter.
func instanceLaw(info *dataInfo, n int, law, inst *Decl) ([]*Binding, *Term, error) {
	head := eraseRefinements(typeBase(inst.Result))
	if head == nil || head.Kind != KCon || head.Name != info.name || len(head.Args) != n || len(law.Params) <= n {
		return nil, nil, fmt.Errorf("core: %s is not an instance of %s", inst.Name, info.name)
	}
	self := law.Params[n].Name
	instTerm := &Term{Kind: KVar, Name: inst.Name}
	instLin := linAtom(inst.Name)
	taken := map[string]bool{}
	params := make([]*Binding, 0, len(inst.Params)+len(law.Params)-n-1)
	if len(inst.Params) > 0 {
		app := &Term{Kind: KApp, Args: []*Term{instTerm}}
		var args []*LinExpr
		for _, b := range inst.Params {
			app.Args = append(app.Args, &Term{Kind: KVar, Name: b.Name, Type: b.Type})
			if b.Mult != ir.Erased {
				args = append(args, linAtom(b.Name))
			}
			nb := *b
			params = append(params, &nb)
			taken[b.Name] = true
		}
		instTerm = app
		if len(args) > 0 {
			instLin = linAtom(appKey(inst.Name, args))
		}
	}
	// The class's parameters become the instance's arguments (renamed
	// apart first: an argument may mention a name a parameter has).
	types := make([]*Term, 0, len(law.Params)-n)
	for _, b := range law.Params[n+1:] {
		types = append(types, b.Type)
	}
	types = append(types, law.Result)
	tsub := map[string]*Term{}
	for i := range n {
		tmp := "$class" + strconv.Itoa(i)
		for j, t := range types {
			types[j] = substTerm(t, law.Params[i].Name, &Term{Kind: KVar, Name: tmp})
		}
		tsub[tmp] = head.Args[i]
	}
	for j, t := range types {
		t = subst(t, tsub)
		var err error
		if types[j], err = replaceVar(t, self, instTerm, instLin); err != nil {
			return nil, nil, err
		}
	}
	rest := law.Params[n+1:]
	for i, b := range rest {
		nb := *b
		nb.Type = types[i]
		if taken[b.Name] {
			nb.Name = freshName(b.Name, taken, nil)
			v := &Term{Kind: KVar, Name: nb.Name, Type: nb.Type}
			for j := i + 1; j < len(types); j++ {
				var err error
				if types[j], err = replaceVar(types[j], b.Name, v, linAtom(nb.Name)); err != nil {
					return nil, nil, err
				}
			}
		}
		taken[nb.Name] = true
		params = append(params, &nb)
	}
	return params, types[len(types)-1], nil
}

// piOf is the telescope params → result.
func piOf(params []*Binding, result *Term) *Term {
	t := result
	for i := len(params) - 1; i >= 0; i-- {
		t = &Term{Kind: KPi, Binds: []*Binding{params[i]}, Args: []*Term{t}}
	}
	return t
}

// checkClassLaw admits a class law: a proposition without a proof that
// its class lists.
func (env *proofEnv) checkClassLaw(d *Decl) error {
	if d.Proof != nil {
		return errors.New("core: a class law has no proof: each instance proves it")
	}
	if len(d.Contracts) != 0 {
		return errors.New("core: a class law states its premises as parameters")
	}
	if _, _, err := classOfLaw(env.k, d); err != nil {
		return err
	}
	if _, ok := theoremGoal(d); !ok {
		return fmt.Errorf("core: class law %s does not state a proposition of the refinement logic", d.Name)
	}
	return nil
}

// checkClassData requires each law a class lists to be declared as its
// law.
func (env *proofEnv) checkClassData(d *Decl) error {
	if !hasModifier(d, "class") {
		if len(d.Fields) != 0 {
			return fmt.Errorf("core: data %s lists laws but is not a class", d.Name)
		}
		return nil
	}
	for _, f := range d.Fields {
		if l := env.decls.At(f.Name); !hasModifier(l, modClassLaw) {
			return fmt.Errorf("core: class %s lists the law %s, which is not declared as its law", d.Name, f.Name)
		}
	}
	return nil
}

// checkInstanceLaws requires an instance's superclass instances to be
// lawful before it, and a proof of each law of its class: the theorem the
// instance lists for it, declared after the instance, stating the law at
// the instance (instanceLaw). The proofs themselves are checked as
// theorems.
func (env *proofEnv) checkInstanceLaws(d *Decl) error {
	info, ci, _ := structureOf(env.k, d.Result)
	if info == nil || !info.class {
		return fmt.Errorf("core: instance %s: %s is not a class", d.Name, d.Result)
	}
	at, _ := env.order.Get(d.Name)
	body := d.Body
	if body == nil || body.Kind != KApp || len(body.Args) != 1+len(ci.params)+len(ci.fields) ||
		body.Args[0].Kind != KVar || body.Args[0].Name != ci.name {
		if len(info.laws) > 0 || slices.ContainsFunc(ci.fields, func(f *Binding) bool { return f.Instance && lawfulClass(env.k, f.Type) != nil }) {
			return fmt.Errorf("core: instance %s is not its class's constructor applied to its fields", d.Name)
		}
		return nil
	}
	for i, f := range ci.fields {
		if f.Instance && lawfulClass(env.k, f.Type) != nil && !env.lawfulTerm(body.Args[1+len(ci.params)+i], d, at) {
			return fmt.Errorf("core: instance %s: its superclass instance %s is not an instance whose laws are proved before it", d.Name, body.Args[1+len(ci.params)+i])
		}
	}
	if len(d.Fields) != len(info.laws) {
		return fmt.Errorf("core: instance %s lists %d law proofs; its class %s has %d laws", d.Name, len(d.Fields), info.name, len(info.laws))
	}
	for i, lawName := range info.laws {
		name := d.Name + "." + lawShortName(info.name, lawName)
		if d.Fields[i].Name != name {
			return fmt.Errorf("core: instance %s lists %s where the proof of law %s belongs", d.Name, d.Fields[i].Name, lawName)
		}
		p := env.decls.At(name)
		if p == nil || p.Kind != "theorem" || !hasModifier(p, modInstanceLaw) || p.Proof == nil {
			return fmt.Errorf("core: instance %s does not prove the law %s", d.Name, lawName)
		}
		if j, ok := env.order.Get(name); !ok || j <= at {
			return fmt.Errorf("core: the proof %s of law %s is declared before its instance", name, lawName)
		}
		law := env.decls.At(lawName)
		if !hasModifier(law, modClassLaw) {
			return fmt.Errorf("core: %s is not a class law", lawName)
		}
		_, n, err := classOfLaw(env.k, law)
		if err != nil {
			return err
		}
		params, result, err := instanceLaw(info, n, law, d)
		if err != nil {
			return err
		}
		if !alphaEqual(piOf(params, result), piOf(p.Params, p.Result)) {
			return fmt.Errorf("core: %s does not state the law %s of instance %s", name, lawName, d.Name)
		}
	}
	return nil
}

// lawfulAt reports whether the instance declaration name and every proof
// of its class's laws come before position n.
func (env *proofEnv) lawfulAt(name string, n int) bool {
	d := env.decls.At(name)
	if !hasModifier(d, "instance") {
		return false
	}
	if i, ok := env.order.Get(name); !ok || i >= n {
		return false
	}
	for _, f := range d.Fields {
		if i, ok := env.order.Get(f.Name); !ok || i >= n {
			return false
		}
	}
	return true
}

// lawfulTerm reports whether t, an instance's superclass instance, is
// lawful before position at: one of the instance's instance parameters,
// an instance lawful before at applied to lawful terms, or a superclass
// projection of a lawful term.
func (env *proofEnv) lawfulTerm(t *Term, inst *Decl, at int) bool {
	if t == nil {
		return false
	}
	switch t.Kind {
	case KVar:
		if slices.ContainsFunc(inst.Params, func(b *Binding) bool { return b.Instance && b.Name == t.Name }) {
			return true
		}
		d := env.decls.At(t.Name)
		return d != nil && len(d.Params) == 0 && env.lawfulAt(t.Name, at)
	case KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != KVar {
			return false
		}
		head := t.Args[0].Name
		if d := env.decls.At(head); hasModifier(d, "instance") {
			if len(t.Args) != 1+len(d.Params) || !env.lawfulAt(head, at) {
				return false
			}
			for i, b := range d.Params {
				if b.Instance && !env.lawfulTerm(t.Args[1+i], inst, at) {
					return false
				}
			}
			return true
		}
		if info, ci, i, ok := projectionOf(env.k, head); ok && info.class && ci.fields[i].Instance && len(t.Args) == 2+len(ci.params) {
			return env.lawfulTerm(t.Args[len(t.Args)-1], inst, at)
		}
	}
	return false
}

// lawfulAtom reports whether an atom of a class type is lawful at
// position n: a quantified variable, an instance lawful before n applied
// to lawful atoms, or a superclass projection of a lawful atom.
func (env *proofEnv) lawfulAtom(key string, c *pctx, n int) bool {
	if _, ok := c.vars[key]; ok {
		return true
	}
	head, args, isApp := splitApp(key)
	if !isApp {
		d := env.decls.At(key)
		return d != nil && len(d.Params) == 0 && env.lawfulAt(key, n)
	}
	atom := func(text string) (string, bool) {
		l, err := parseLinText(text)
		if err != nil {
			return "", false
		}
		return singleAtom(l)
	}
	if d := env.decls.At(head); hasModifier(d, "instance") {
		if !env.lawfulAt(head, n) {
			return false
		}
		j := 0
		for _, b := range d.Params {
			if b.Mult == ir.Erased {
				continue
			}
			if j >= len(args) || !b.Instance {
				return false
			}
			x, ok := atom(args[j])
			if !ok || !env.lawfulAtom(x, c, n) {
				return false
			}
			j++
		}
		return j == len(args)
	}
	if info, ci, i, ok := projectionOf(env.k, head); ok && info.class && ci.fields[i].Instance && len(args) == 1 {
		x, ok := atom(args[0])
		return ok && env.lawfulAtom(x, c, n)
	}
	return false
}

// matchType matches a parameter's type, whose type variables are vars,
// against an argument's: refinements at the top are the parameter's
// premises (and a Nat argument is an Int), below it the types must agree.
func matchType(pat, ty *Term, vars map[string]bool, sub map[string]*Term) bool {
	p, t := eraseRefinements(typeBase(pat)), eraseRefinements(typeBase(ty))
	if p == nil || t == nil {
		return false
	}
	if p.Kind == KCon && p.Name == "Int" && t.Kind == KCon && t.Name == "Nat" {
		return true
	}
	return matchStrict(p, t, vars, sub)
}

func matchStrict(p, t *Term, vars map[string]bool, sub map[string]*Term) bool {
	if p.Kind == KVar && vars[p.Name] {
		if s, ok := sub[p.Name]; ok {
			return alphaEqual(s, t)
		}
		sub[p.Name] = t
		return true
	}
	if (p.Kind == KCon || p.Kind == KApp) && p.Kind == t.Kind && p.Name == t.Name && len(p.Args) == len(t.Args) {
		for i := range p.Args {
			if !matchStrict(p.Args[i], t.Args[i], vars, sub) {
				return false
			}
		}
		return true
	}
	return alphaEqual(subst(p, sub), t)
}

// keyType is the type of an atom: a quantified variable's, a product of
// integers, the quotient or remainder of integers (an integer of the
// logic), or a global applied to typed arguments (its erased parameters
// matched).
func (env *proofEnv) keyType(key string, c *pctx) (*Term, bool) {
	if ty, ok := c.vars[key]; ok {
		return ty, true
	}
	if isStringAtom(key) {
		return con("String"), true
	}
	if fs := monomialFactors(key); len(fs) > 1 {
		for _, f := range fs {
			if t, ok := env.keyType(f, c); !ok || !isIntType(t) {
				return nil, false
			}
		}
		return con("Int"), true
	}
	head, args, isApp := splitApp(key)
	if !isApp {
		head = key
	}
	if isApp && (head == "$div" || head == "$mod") {
		if len(args) != 2 {
			return nil, false
		}
		for _, a := range args {
			l, err := parseLinText(a)
			if err != nil {
				return nil, false
			}
			if t, ok := env.linType(l, c); !ok || !isIntType(t) && !isNatType(t) {
				return nil, false
			}
		}
		return con("Int"), true
	}
	ty, _, ok := env.appType(head, args, c, nil)
	return ty, ok
}

// appType is the type of head applied to args (a function, constructor,
// builtin or global): its result type with the type variables the
// arguments' types bind and, where the result is dependent (indexFrom's
// names its arguments), the arguments' values substituted; free are the
// type variables no argument binds (Nil's element type). With prem set,
// it collects the premises (valid) under which the arguments are values
// of their parameters' types and a function's requires clauses hold: the
// premises of a program's call, whose result then has the type.
func (env *proofEnv) appType(head string, args []string, c *pctx, prem *[]*Formula) (*Term, map[string]bool, bool) {
	ty, ok := env.k.globalType(head)
	if !ok {
		return nil, nil, false
	}
	vars, sub := map[string]bool{}, map[string]*Term{}
	vals := map[string]*LinExpr{}
	i := 0
	for {
		b, rest, ok := piHead(unwrapComputation(ty))
		if !ok {
			break
		}
		if b.Mult == ir.Erased {
			vars[b.Name] = true
			ty = rest
			continue
		}
		if i == len(args) {
			break
		}
		l, err := parseLinText(args[i])
		if err != nil {
			return nil, nil, false
		}
		at, ok := env.linType(l, c)
		// A Nat parameter takes an Int under the premise (valid) that it
		// is non-negative.
		if !ok || !matchType(b.Type, at, vars, sub) && !(isNatType(b.Type) && isIntType(at)) {
			return nil, nil, false
		}
		if prem != nil {
			ps, ok := env.valid(l, b.Type, vars, sub, c)
			if !ok {
				return nil, nil, false
			}
			*prem = append(*prem, ps...)
		}
		if mentionsName(rest, b.Name) {
			if rest, err = replaceVar(rest, b.Name, linTerm(l), l); err != nil {
				return nil, nil, false
			}
		}
		vals[b.Name] = l
		ty = rest
		i++
	}
	if i != len(args) {
		return nil, nil, false
	}
	if d := env.decls.At(head); prem != nil && d != nil && d.Kind == "fn" {
		for _, ct := range d.Contracts {
			if ct.Kind != "requires" || ct.Formula == nil {
				continue
			}
			f, err := substFormula(ct.Formula, vals)
			if err != nil {
				return nil, nil, false
			}
			*prem = append(*prem, f)
		}
	}
	left := map[string]bool{}
	for v := range vars {
		if _, bound := sub[v]; !bound {
			left[v] = true
		}
	}
	return subst(unwrapComputation(ty), sub), left, true
}

// linTerm stands for the logic's value l in a type: the variable l is,
// else a name no variable has, one per value.
func linTerm(l *LinExpr) *Term {
	if x, ok := singleAtom(l); ok && !strings.ContainsAny(x, "(,") {
		return &Term{Kind: KVar, Name: x}
	}
	return &Term{Kind: KVar, Name: "\x00" + l.String()}
}

// validBuiltins are the builtins building an array of their arguments'
// elements: the array is a program's value when they are.
var validBuiltins = map[string]bool{"array_new": true, "array_set": true, "array_resize": true}

// valid lists the premises under which the logic's value l is a value of
// type ty that a program has. A function's definition and the facts of
// its result (resultFacts) hold of such arguments only: its body was
// checked assuming them, while the logic's terms range further (g(−5)
// for g : Nat → Nat, Some(−5) as an Option Nat, Buf(a, −1) as a
// Builder). The premises are ty's refinements of l and the 64-bit range
// of an integer, 0 or 1 for a Bool, the length bound of a string or
// array, and for another type the premises of the application building
// l (appType), whose result type must be ty's below its refinements. A
// variable of the context is a value of its own type (have establishes
// it of the arguments it instantiates a law at), so it needs only ty's
// refinements. ok is false when the premises are not expressible.
// tvars are ty's type variables (a value of one needs nothing), bound
// in tsub as they match.
func (env *proofEnv) valid(l *LinExpr, ty *Term, tvars map[string]bool, tsub map[string]*Term, c *pctx) ([]*Formula, bool) {
	out, err := instPreds(predsOf(ty), l, nil)
	if err != nil {
		return nil, false
	}
	base := eraseRefinements(typeBase(ty))
	if base == nil {
		return nil, false
	}
	if base.Kind == KVar && tvars[base.Name] {
		return out, true
	}
	x, single := singleAtom(l)
	var own *Term
	if single && c != nil {
		own = c.vars[x]
	}
	switch {
	case isIntType(base):
		// An integer variable is in range when the context says so (a
		// parameter's; not intro's, whose bounds the universal gives).
		if own != nil && slices.Contains(c.ints, x) || isConstLin(l) || c != nil && c.inRange(l) {
			return out, true
		}
		return append(out, atomF(cloneLin(l), CompGe, linConstant(math.MinInt64)), atomF(cloneLin(l), CompLe, linConstant(math.MaxInt64))), true
	case isBoolType(base):
		if own != nil && isBoolType(own) || isConstLin(l) && (l.Const == 0 || l.Const == 1) {
			return out, true
		}
		return append(out, boolRange(l)...), true
	case base.Kind == KCon && base.Name == "String" && len(base.Args) == 0:
		if own != nil && unifyTypes(base, eraseRefinements(typeBase(own)), nil, nil, nil, nil) || single && isStringAtom(x) {
			return out, true
		}
		return append(out, lengthBound(l, base)...), true
	}
	if !single {
		return nil, false
	}
	if own != nil {
		return out, unifyTypes(base, eraseRefinements(typeBase(own)), tvars, nil, tsub, nil)
	}
	head, args, isApp := splitApp(x)
	if !isApp {
		head, args = x, nil
	}
	if env.decls.At(head) == nil && env.k.ctors.At(head) == nil && !validBuiltins[head] {
		return nil, false
	}
	t, free, ok := env.appType(head, args, c, &out)
	if !ok || !unifyTypes(base, eraseRefinements(typeBase(t)), tvars, free, tsub, map[string]*Term{}) {
		return nil, false
	}
	return append(out, lengthBound(l, base)...), true
}

// unifyTypes matches a, whose type variables av bind in as, against b,
// whose type variables bv bind in bs; below the variables the types must
// agree, refinements included.
func unifyTypes(a, b *Term, av, bv map[string]bool, as, bs map[string]*Term) bool {
	if a == nil || b == nil {
		return a == b
	}
	if a.Kind == KVar && av[a.Name] {
		if s, ok := as[a.Name]; ok {
			return alphaEqual(s, b)
		}
		as[a.Name] = b
		return true
	}
	if b.Kind == KVar && bv[b.Name] {
		if s, ok := bs[b.Name]; ok {
			return alphaEqual(a, s)
		}
		bs[b.Name] = a
		return true
	}
	if (a.Kind == KCon || a.Kind == KApp) && a.Kind == b.Kind && a.Name == b.Name && len(a.Args) == len(b.Args) {
		for i := range a.Args {
			if !unifyTypes(a.Args[i], b.Args[i], av, bv, as, bs) {
				return false
			}
		}
		return true
	}
	return alphaEqual(subst(a, as), subst(b, bs))
}

// paramType is a parameter's type with the earlier parameters it names
// (a refinement nested in it: Option {j : Nat | j < n}) replaced by their
// values in sub, all at once: each is renamed apart first, so a value
// naming another parameter is not replaced again.
func paramType(t *Term, sub map[string]*LinExpr) (*Term, error) {
	var names []string
	for name := range sub {
		if mentionsName(t, name) {
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		return t, nil
	}
	sort.Strings(names)
	var err error
	for _, name := range names {
		apart := "$apart$" + name // no source name starts with $
		if t, err = replaceVar(t, name, &Term{Kind: KVar, Name: apart}, linAtom(apart)); err != nil {
			return nil, err
		}
	}
	for _, name := range names {
		if t, err = replaceVar(t, "$apart$"+name, linTerm(sub[name]), sub[name]); err != nil {
			return nil, err
		}
	}
	return t, nil
}

// mentionsName reports whether name occurs free in t, inside the atoms
// of its refinements too (matchesAt(s, t, j, 0) mentions s).
func mentionsName(t *Term, name string) bool {
	free := map[string]bool{}
	freeNames(t, free)
	for k := range free {
		if k == name || atomMentions(k, name) {
			return true
		}
	}
	return false
}

// linType is the type of a polynomial argument: its atom's; a Nat for a
// non-negative combination of naturals (n + 1); else (a literal too) Int.
func (env *proofEnv) linType(l *LinExpr, c *pctx) (*Term, bool) {
	if x, ok := singleAtom(l); ok {
		return env.keyType(x, c)
	}
	nat := l.Const >= 0 && !isConstLin(l)
	for k, n := range l.Coeff {
		if n == 0 {
			continue
		}
		t, ok := env.keyType(k, c)
		if !ok || !isIntType(t) && !isNatType(t) {
			return nil, false
		}
		nat = nat && n > 0 && isNatType(t)
	}
	if nat {
		return con("Nat"), true
	}
	return con("Int"), true
}

// lawSig is what instantiating a law reads: its parameters (erased sort
// parameters are matched, Prop parameters are premises, the others take
// the arguments in order), its premises and its statement.
type lawSig struct {
	params   []*Binding
	tvars    map[string]bool
	requires []*Formula
	stmt     *Formula
	// axiom marks a builtin axiom, which holds of every value of the
	// logic: its arguments need not be in the range of a program's
	// values (haveFact).
	axiom bool
}

func isPropParam(t *Term) bool {
	b := eraseRefinements(typeBase(t))
	return b != nil && (b.Kind == KProp || b.Kind == KCon && b.Name == "Prop")
}

// lawSignature is the law a have instantiates: a local induction
// hypothesis, a theorem or class law declared before the current
// declaration, or an axiom of the builtins (builtinLaw).
func (env *proofEnv) lawSignature(name string, c *pctx) (*lawSig, error) {
	if l, ok := c.laws[name]; ok {
		return l, nil
	}
	d := env.decls.At(name)
	if d == nil {
		if l, ok := builtinLaw(name); ok {
			return l, nil
		}
	}
	if d == nil || (d.Kind != "theorem" && d.Kind != "lemma") {
		return nil, fmt.Errorf("core: %s is not a law", name)
	}
	if d.Proof == nil && !hasModifier(d, modClassLaw) {
		return nil, fmt.Errorf("core: %s is not a proved law", name)
	}
	if i, ok := env.order.Get(name); !ok || i >= env.limit {
		return nil, fmt.Errorf("core: law %s is not declared before its use", name)
	}
	stmt, ok := theoremGoal(d)
	if !ok {
		return nil, fmt.Errorf("core: law %s does not state a proposition", name)
	}
	sig := &lawSig{params: d.Params, tvars: map[string]bool{}, stmt: stmt}
	for _, b := range d.Params {
		if b.Mult != ir.Erased {
			continue
		}
		if s, err := sortOfSort(b.Type); err != nil || s.prop || s.sprop {
			return nil, fmt.Errorf("core: law %s has the erased parameter %s, which no argument instantiates", name, b.Name)
		}
		sig.tvars[b.Name] = true
	}
	for _, ct := range d.Contracts {
		if ct.Kind != "requires" || ct.Formula == nil {
			continue
		}
		f, err := canonFormula(ct.Formula)
		if err != nil {
			return nil, err
		}
		sig.requires = append(sig.requires, f)
	}
	return sig, nil
}

// valueParams are the parameters a have's arguments instantiate: those
// neither erased nor propositions.
func (s *lawSig) valueParams() []*Binding {
	var out []*Binding
	for _, b := range s.params {
		if !s.tvars[b.Name] && !isPropParam(b.Type) {
			out = append(out, b)
		}
	}
	return out
}

// haveFact is the instance of a law at the application atom inst
// (law(a₁,…,aₙ), or the bare law without arguments): its premises — the
// refinements and propositions among its parameters, its requires
// clauses, and the 64-bit range of integer arguments — imply its
// statement. Premises the context already has are left out. Each argument
// must have its parameter's type; one of a lawful class must be a lawful
// atom (lawfulAtom).
func (env *proofEnv) haveFact(law, inst string, c *pctx) (*Formula, error) {
	sig, err := env.lawSignature(law, c)
	if err != nil {
		return nil, err
	}
	head, texts, isApp := splitApp(inst)
	if !isApp {
		head = inst
	}
	if head != law {
		return nil, fmt.Errorf("core: have %s instantiates %s, not %s", inst, head, law)
	}
	args, err := linArgs(texts)
	if err != nil {
		return nil, err
	}
	sub := map[string]*LinExpr{}
	tsub := map[string]*Term{}
	var premises []*Formula
	next := 0
	for _, b := range sig.params {
		if sig.tvars[b.Name] {
			continue
		}
		if isPropParam(b.Type) {
			fs, err := instPreds(predsOf(b.Type), linAtom(b.Name), sub)
			if err != nil {
				return nil, err
			}
			premises = append(premises, fs...)
			continue
		}
		if next == len(args) {
			return nil, fmt.Errorf("core: %s takes %d arguments, not %d", law, len(sig.valueParams()), len(args))
		}
		a := args[next]
		next++
		bt, err := paramType(b.Type, sub)
		if err != nil {
			return nil, err
		}
		pb := *b
		pb.Type = bt
		if err := env.admitArg(&pb, a, sig.tvars, tsub, c); err != nil {
			return nil, fmt.Errorf("core: argument %s of %s for %s: %w", a, law, b.Name, err)
		}
		if base := eraseRefinements(typeBase(bt)); base != nil && !isIntType(base) && !isBoolType(base) &&
			!(base.Kind == KCon && base.Name == "String") && lawfulClass(env.k, bt) == nil {
			// A data value's fields are a program's: the law's proof may
			// assume them of its parameter (cases), so they are premises.
			ps, ok := env.valid(a, bt, sig.tvars, tsub, c)
			if !ok {
				return nil, fmt.Errorf("core: argument %s of %s for %s: not a value of %s that a program has", a, law, b.Name, bt)
			}
			premises = append(premises, ps...)
		}
		fs, err := instPreds(predsOf(b.Type), a, sub)
		if err != nil {
			return nil, err
		}
		premises = append(premises, fs...)
		if isBoolType(b.Type) {
			premises = append(premises, boolRange(a)...)
		}
		if isNatType(b.Type) {
			premises = append(premises, atomF(cloneLin(a), CompGe, linConstant(0)))
		}
		if isIntType(b.Type) && !sig.axiom && !env.typedInt(a, c) {
			premises = append(premises, atomF(cloneLin(a), CompGe, linConstant(math.MinInt64)), atomF(cloneLin(a), CompLe, linConstant(math.MaxInt64)))
		}
		if !sig.axiom {
			for _, f := range lengthBound(a, b.Type) {
				if key, ok := singleAtom(f.Left); ok {
					if v, ok := env.evalBuiltin(key); ok && isConstLin(v) {
						continue // a literal's length, an Int
					}
				}
				premises = append(premises, f)
			}
		}
		sub[b.Name] = a
	}
	if next != len(args) {
		return nil, fmt.Errorf("core: %s takes %d arguments, not %d", law, len(sig.valueParams()), len(args))
	}
	for _, r := range sig.requires {
		f, err := substFormula(r, sub)
		if err != nil {
			return nil, err
		}
		premises = append(premises, f)
	}
	concl, err := substFormula(sig.stmt, sub)
	if err != nil {
		return nil, err
	}
	// Premises the context has, or the result facts of the applications
	// they mention (a length is non-negative, a byte is in [0, 255], …),
	// hold already, as does a comparison these prove (the range of a
	// length bounded in context); each conjunct of a premise is checked.
	allowed := c.allowed()
	facts := env.resultFacts(conj(premises...), c)
	known := map[string]bool{}
	for _, t := range facts {
		if f, err := decodeFormula(t); err == nil {
			known[formulaKey(f)] = true
		}
	}
	var parts []*Formula
	for _, f := range premises {
		parts = conjuncts(f, parts)
	}
	var ctx []string
	var open []*Formula
	for _, f := range parts {
		t, err := canonText(f)
		if err == nil && allowed[t] || known[formulaKey(f)] {
			continue
		}
		if err == nil && f.Kind == FormAtom {
			if ctx == nil {
				ctx = append(append(slices.Clone(c.hyps), rangeFacts(c.ints)...), facts...)
			}
			if env.k.oracle.proves(t, ctx) {
				continue
			}
		}
		open = append(open, f)
	}
	if len(open) == 0 {
		return concl, nil
	}
	return disj(negateFormula(conj(open...)), concl), nil
}

// typedInt reports an argument that is an Int by its type: an integer
// variable of the context, whose range facts hold. An application is not
// one: the logic's value of an Int-typed term need not be a program's
// (string_len of a concatenation of long strings exceeds every Int), so
// its range is a premise.
func (env *proofEnv) typedInt(a *LinExpr, c *pctx) bool {
	x, ok := singleAtom(a)
	return ok && slices.Contains(c.ints, x)
}

// admitArg checks an argument of a have against its parameter b.
func (env *proofEnv) admitArg(b *Binding, a *LinExpr, tvars map[string]bool, tsub map[string]*Term, c *pctx) error {
	if lawfulClass(env.k, b.Type) != nil {
		x, ok := singleAtom(a)
		if !ok {
			return errors.New("an instance argument is an atom")
		}
		ty, ok := env.keyType(x, c)
		if !ok || !matchType(b.Type, ty, tvars, tsub) {
			return fmt.Errorf("%s is not an instance of %s", x, b.Type)
		}
		if !env.lawfulAtom(x, c, env.limit) {
			return fmt.Errorf("%s is not an instance whose laws are proved before this declaration", x)
		}
		return nil
	}
	if mentionsLawfulClass(env.k, b.Type) {
		return fmt.Errorf("the parameter's type %s contains a class with laws; only the class itself is instantiated", b.Type)
	}
	if isBoolType(b.Type) && isConstLin(a) && (a.Const == 0 || a.Const == 1) {
		return nil
	}
	ty, ok := env.linType(a, c)
	if !ok {
		return errors.New("its type is unknown")
	}
	// A Nat parameter takes an Int under the premise (haveFact) that it is
	// non-negative.
	if isNatType(b.Type) && isIntType(ty) {
		return nil
	}
	if !matchType(b.Type, ty, tvars, tsub) {
		return fmt.Errorf("it is a %s, not a %s", ty, b.Type)
	}
	return nil
}

// haveCandidates lists the instances of a law the have tactic tries: the
// given arguments, each hole (nil) filled by a quantified variable of
// the parameter's type (in name order), at most limit of them.
func (env *proofEnv) haveCandidates(law string, given []*LinExpr, c *pctx, limit int) ([]string, error) {
	sig, err := env.lawSignature(law, c)
	if err != nil {
		return nil, err
	}
	params := sig.valueParams()
	if len(given) > len(params) {
		return nil, fmt.Errorf("core: %s takes %d arguments, not %d", law, len(params), len(given))
	}
	vars := make([]string, 0, len(c.vars))
	for v := range c.vars {
		vars = append(vars, v)
	}
	sort.Strings(vars)
	var out []string
	args := make([]*LinExpr, len(params))
	var fill func(i int, tsub map[string]*Term)
	fill = func(i int, tsub map[string]*Term) {
		if len(out) >= limit {
			return
		}
		if i == len(params) {
			if len(args) == 0 {
				out = append(out, law)
			} else {
				out = append(out, appKey(law, args))
			}
			return
		}
		if i < len(given) && given[i] != nil {
			args[i] = given[i]
			fill(i+1, tsub)
			return
		}
		for _, v := range vars {
			next := make(map[string]*Term, len(tsub))
			for k, t := range tsub {
				next[k] = t
			}
			if !matchType(params[i].Type, c.vars[v], sig.tvars, next) {
				continue
			}
			args[i] = linAtom(v)
			fill(i+1, next)
		}
	}
	fill(0, map[string]*Term{})
	return out, nil
}

// checkClassConstruction requires the constructor of a class with laws to
// appear only as the head of an instance declaration's body.
func checkClassConstruction(k *kenv, d *Decl) error {
	var bad string
	var walk func(t *Term, head bool)
	walk = func(t *Term, head bool) {
		if t == nil || bad != "" {
			return
		}
		if (t.Kind == KVar || t.Kind == KCon) && !head {
			if ci := k.ctorInfo.At(t.Name); ci != nil && ci.data.class && len(ci.data.laws) > 0 {
				bad = t.Name
				return
			}
		}
		walk(t.Type, false)
		for _, b := range t.Binds {
			walk(b.Type, false)
		}
		for _, a := range t.Args {
			walk(a, false)
		}
		for _, c := range t.Cases {
			walk(c.Body, false)
		}
	}
	if hasModifier(d, "instance") && d.Body != nil && d.Body.Kind == KApp && len(d.Body.Args) > 0 {
		walk(d.Body.Args[0], true)
		for _, a := range d.Body.Args[1:] {
			walk(a, false)
		}
		walk(d.Body.Type, false)
	} else {
		walk(d.Body, false)
	}
	for _, c := range d.Clauses {
		walk(c.Body, false)
	}
	for _, c := range d.Contracts {
		walk(c.Term, false)
	}
	walk(d.Metric, false)
	if bad != "" {
		return fmt.Errorf("core: %s: the constructor %s of a class with laws builds a value only as an instance's body", d.Name, bad)
	}
	return nil
}

// lawfulBinding reports whether a rewrite with a law of these parameters
// binds each parameter of a lawful class to a lawful atom (and none whose
// type only contains one).
func (env *proofEnv) lawfulBinding(params []*Binding, bind map[string]*LinExpr, c *pctx) bool {
	for _, b := range params {
		if lawfulClass(env.k, b.Type) != nil {
			x, ok := singleAtom(bind[b.Name])
			if !ok || !env.lawfulAtom(x, c, env.limit) {
				return false
			}
			continue
		}
		if mentionsLawfulClass(env.k, b.Type) {
			return false
		}
	}
	return true
}

// generalized reads the generalized variables an induction proof records.
func generalized(text string) []string {
	if text == "" {
		return nil
	}
	return strings.Split(text, ",")
}

// atomHeads adds the names an atom applies or is (its variables too).
func atomHeads(key string, out map[string]bool) {
	for _, m := range monomialFactors(key) {
		head, args, ok := splitApp(m)
		if !ok {
			out[m] = true
			continue
		}
		out[head] = true
		for _, a := range args {
			if l, err := parseLinText(a); err == nil {
				for k := range l.Coeff {
					atomHeads(k, out)
				}
			}
		}
	}
}

// maxHaveInstances bounds the instances one have adds.
const maxHaveInstances = 32

// have adds instances of laws to the context, then proves the goal with
// the remaining tactics: `have (law a₁ … aₙ)` instantiates a theorem, a
// class law or (`ih`) the induction hypotheses of a generalized
// induction; an argument `_` (or one left out at the end) ranges over the
// quantified variables of its parameter's type, and an instance whose
// arguments do not fit is skipped (after an induction, also an instance
// given in full: it may fit only some of the cases).
func (tp *tacticProver) have(goal *Formula, c *pctx, t syntax.Tactic, rest []syntax.Tactic) (*Proof, error) {
	type spec struct {
		law   string
		args  []*LinExpr // nil: a hole
		holes bool
	}
	var specs []spec
	name := func(n string) []string {
		if n == "ih" {
			var out []string
			for k := range c.laws {
				out = append(out, k)
			}
			sort.Strings(out)
			return out
		}
		if _, ok := c.laws[n]; ok || tp.canon == nil {
			return []string{n}
		}
		return []string{tp.canon(n)}
	}
	for _, a := range t.Args {
		for _, n := range name(a) {
			specs = append(specs, spec{law: n, holes: true})
		}
	}
	for i := range t.Terms {
		head, args, err := tp.haveTerm(&t.Terms[i], c)
		if err != nil {
			return nil, err
		}
		holes := slices.Contains(args, nil)
		for _, n := range name(head) {
			s := spec{law: n, args: args, holes: holes}
			if lc, err := tp.env.lawSignature(n, c); err == nil && len(args) < len(lc.valueParams()) {
				s.holes = true
			}
			specs = append(specs, s)
		}
	}
	if len(specs) == 0 && !tp.shared {
		return nil, errors.New("core: have needs a law: have (law a₁ … aₙ)")
	}
	type fact struct{ law, inst string }
	var facts []fact
	cur := c
	for _, s := range specs {
		cands, err := tp.env.haveCandidates(s.law, s.args, cur, maxHaveInstances)
		if err != nil {
			if tp.shared {
				continue
			}
			return nil, err
		}
		for _, inst := range cands {
			h, err := tp.env.haveFact(s.law, inst, cur)
			if err != nil {
				// After an induction the script runs on every case: an
				// instance that does not fit a case is left out there.
				if !s.holes && !tp.shared {
					return nil, err
				}
				continue
			}
			facts = append(facts, fact{s.law, inst})
			cur = cur.add(h)
		}
	}
	if len(facts) == 0 && !tp.shared {
		return nil, fmt.Errorf("core: have: no instance of %s fits", specs[0].law)
	}
	p, err := tp.prove(goal, cur, rest)
	if err != nil {
		return nil, err
	}
	for i := len(facts) - 1; i >= 0; i-- {
		p = &Proof{Kind: PHave, Tactic: facts[i].law, Formula: facts[i].inst, Args: []*Proof{p}, Span: t.Span}
	}
	return p, nil
}

// haveTerm reads `law a₁ … aₙ`: the law's name and its arguments, nil
// for a hole `_`. A name is a quantified variable of the context (x.i the
// field i of a case on x), else a global.
func (tp *tacticProver) haveTerm(x *syntax.Expr, c *pctx) (string, []*LinExpr, error) {
	head, argExprs := x, []*syntax.Expr(nil)
	for head.Kind == syntax.ExprApp {
		argExprs = append(slices.Clone(head.Args), argExprs...)
		head = head.Fn
	}
	law := dottedName(head)
	if law == "" {
		return "", nil, fmt.Errorf("core: have (%s): name a law", x.Kind)
	}
	args := make([]*LinExpr, len(argExprs))
	for i, a := range argExprs {
		if a.Kind == syntax.ExprIdent && a.Name == "_" {
			continue
		}
		l, err := tp.haveArg(a, c)
		if err != nil {
			return "", nil, err
		}
		args[i] = l
	}
	return law, args, nil
}

// haveArg lowers an argument of a have: a variable, a global (applied to
// arguments), an integer, a string literal, or a sum, difference,
// product, quotient or remainder of these (division truncating, as in
// formulas: divValue).
func (tp *tacticProver) haveArg(a *syntax.Expr, c *pctx) (*LinExpr, error) {
	switch a.Kind {
	case syntax.ExprOp:
		if a.Fn == nil || len(a.Args) != 1 {
			break
		}
		switch a.Name {
		case "+", "-", "*", "/", "%":
		default:
			return nil, fmt.Errorf("core: have: the operator %s is outside the refinement logic, which has + - * / %% over the integers", a.Name)
		}
		l, err := tp.haveArg(a.Fn, c)
		if err != nil {
			return nil, err
		}
		r, err := tp.haveArg(a.Args[0], c)
		if err != nil {
			return nil, err
		}
		switch a.Name {
		case "*":
			return mulLin(l, r)
		case "/", "%":
			return divValue(l, r, a.Name == "%")
		}
		scale := int64(1)
		if a.Name == "-" {
			scale = -1
		}
		out := cloneLin(l)
		return out, addLinChecked(out, r, scale)
	case syntax.ExprLit:
		switch a.Lit {
		case syntax.LitInt:
			n, err := parseNum(a.Text)
			if err != nil {
				return nil, err
			}
			return linConstant(n), nil
		case syntax.LitString:
			return linAtom(stringAtom(a.Text)), nil // as in formulas (theories.go)
		}
	case syntax.ExprIdent, syntax.ExprField:
		n := dottedName(a)
		if _, ok := c.vars[n]; ok || n == "" {
			return linAtom(n), nil
		}
		// x.i names field i of the case on x (the variable x$i).
		if f := strings.ReplaceAll(n, ".", "$"); c.vars[f] != nil {
			return linAtom(f), nil
		}
		if tp.canon != nil {
			n = tp.canon(n)
		}
		return linAtom(n), nil
	case syntax.ExprApp:
		head := dottedName(a.Fn)
		if head == "" {
			break
		}
		if tp.canon != nil {
			head = tp.canon(head)
		}
		args := make([]*LinExpr, len(a.Args))
		for i, x := range a.Args {
			l, err := tp.haveArg(x, c)
			if err != nil {
				return nil, err
			}
			args[i] = l
		}
		return linAtom(appKey(logicalBuiltin(head), args)), nil
	}
	return nil, fmt.Errorf("core: have: %s is not an argument a law takes (a variable, an instance, an integer, or arithmetic on these)", a.Kind)
}

// dottedName renders a name or a chain of field accesses on one.
func dottedName(x *syntax.Expr) string {
	switch x.Kind {
	case syntax.ExprIdent:
		return x.Name
	case syntax.ExprField:
		if p := dottedName(x.Value); p != "" {
			return p + "." + x.Name
		}
	}
	return ""
}

// unfoldMethod unfolds the application at of the class projection fn in
// goal, whose instance must be known: to the instance's field
// (methodCall), or a method evaluated as its definition.
func (env *proofEnv) unfoldMethod(goal *Formula, fn, at string) (string, []gval, error) {
	fail := fmt.Errorf("core: %q is no application of %s to a known instance to unfold", at, fn)
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	head, texts, ok := splitApp(at)
	if !atoms[at] || !ok || head != fn || len(texts) == 0 {
		return "", nil, fail
	}
	args, err := linArgs(texts)
	if err != nil {
		return "", nil, err
	}
	h, rest := env.methodCall(fn, args, true)
	if h == fn {
		return "", nil, fail
	}
	if alts, ok := env.inlineMethod(h, rest); ok {
		return at, alts, nil
	}
	// A method of an instance with parameters unfolds only to its
	// definition: as a call it stays in projection form, as definitions
	// keep it (methodCall).
	if h2, _ := env.methodCall(fn, args, false); h2 == fn {
		return "", nil, fail
	}
	key := h
	if len(rest) > 0 {
		key = appKey(h, rest)
	}
	return at, []gval{{val: linAtom(key)}}, nil
}

// boolRange states that a Bool value is 0 or 1.
func boolRange(v *LinExpr) []*Formula {
	return []*Formula{atomF(cloneLin(v), CompGe, linConstant(0)), atomF(cloneLin(v), CompLe, linConstant(1))}
}
