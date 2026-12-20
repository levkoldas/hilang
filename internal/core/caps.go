package core

import (
	"strings"

	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Capabilities (spec §2.7): `cap<Resource(index…), Rights, Role>` is the
// unforgeable authority to act on a resource. A KCap term names the
// resource (Name) and its index terms (Args), the rights (Value, a
// syntax.Rights set of R, W and X) and the deny-capability role (Text):
//
//	iso  unique: may be read, written and executed through, never aliased
//	trn  unique writer: like iso, and may be attenuated to val
//	ref  aliasable within its holder (the default)
//	val  immutable: aliasable, at most R
//	box  read-only view: aliasable, at most R
//	tag  identity only: aliasable, no rights
//
// No term builds a capability: it comes from a parameter (the platform
// grants the entry's), or from attenuating one with revise. A capability
// may stand where one of the same resource with fewer rights and a weaker
// role is expected (capSubsumes); an effect operation or function that
// needs authority takes the capability as a parameter, so the kernel's
// argument check is the rights check, by the operation's own signature.
// Unique capabilities are linear: bound with multiplicity 1, used once on
// every path; revoke(c) ends c's authority (its typestate is revoked and
// any later use is rejected), revise(c, T) trades c for the weaker T.
// Capabilities have no runtime value (cap-strip erases them).

const defaultCapRole = "ref"

func capRights(t *Term) syntax.Rights { return syntax.Rights(t.Value) }

func uniqueRole(role string) bool { return role == "iso" || role == "trn" }

// isUniqueCap reports whether t is a unique (iso or trn) capability type.
func isUniqueCap(t *Term) bool {
	t = unwrapComputation(t)
	return t != nil && t.Kind == KCap && uniqueRole(t.Text)
}

// roleRights is the most authority a role may carry.
func roleRights(role string) syntax.Rights {
	switch role {
	case "val", "box":
		return syntax.RightRead
	case "tag":
		return 0
	}
	return syntax.AllRights
}

// roleSubs lists, per role, the roles a capability of that role may be
// used as (the deny-capability subtyping of Pony: a unique capability is
// consumed where it is passed, so it may become any role; trn may become
// val; ref, val and box may only lose authority).
var roleSubs = map[string]string{
	"iso": "iso trn ref val box tag",
	"trn": "trn ref val box tag",
	"ref": "ref box tag",
	"val": "val box tag",
	"box": "box tag",
	"tag": "tag",
}

func roleSub(a, b string) bool {
	for _, r := range strings.Fields(roleSubs[a]) {
		if r == b {
			return true
		}
	}
	return false
}

// capString renders a capability type.
func capString(t *Term) string {
	var b strings.Builder
	b.WriteString("cap<" + t.Name)
	if len(t.Args) > 0 {
		parts := make([]string, len(t.Args))
		for i, a := range t.Args {
			parts[i] = a.String()
		}
		b.WriteString("(" + strings.Join(parts, ", ") + ")")
	}
	b.WriteString(", " + capRights(t).String() + ", " + t.Text + ">")
	return b.String()
}

// checkCapRole checks a capability's role and that its rights fit it.
func checkCapRole(t *Term) error {
	if _, ok := roleSubs[t.Text]; !ok {
		return typeError(t.Span, "capability role %q is not one of %s", t.Text, strings.Join(syntax.CapRoles, ", "))
	}
	if t.Value&^uint64(syntax.AllRights) != 0 {
		return typeError(t.Span, "capability rights %#x are not a set of R, W and X", t.Value)
	}
	if extra := capRights(t) &^ roleRights(t.Text); extra != 0 {
		return typeError(t.Span, "%s: role %s denies %s", capString(t), t.Text, extra)
	}
	return nil
}

// checkCapType is the kernel's well-formedness of a capability type.
func checkCapType(k *kenv, t *Term) error {
	if t.Name == "" {
		return typeError(t.Span, "capability without a resource")
	}
	if err := checkCapRole(t); err != nil {
		return err
	}
	for _, a := range t.Args {
		if _, err := infer(k, a); err != nil {
			return err
		}
	}
	return nil
}

func sameResource(k *kenv, a, b *Term) bool {
	if a.Name != b.Name || len(a.Args) != len(b.Args) {
		return false
	}
	for i := range a.Args {
		if !defEqIn(k, a.Args[i], b.Args[i]) {
			return false
		}
	}
	return true
}

// capSubsumes reports whether a capability of type got may be used where
// want is expected: the same resource, at least want's rights, and a role
// that may become want's.
func capSubsumes(k *kenv, got, want *Term) bool {
	return sameResource(k, got, want) && capRights(want)&^capRights(got) == 0 && roleSub(got.Text, want.Text)
}

// capMismatch explains why got does not subsume want.
func capMismatch(k *kenv, got, want *Term) string {
	switch {
	case !sameResource(k, got, want):
		return "the capability " + capString(got) + " is for another resource than " + capString(want)
	case capRights(want)&^capRights(got) != 0:
		return "the capability " + capString(got) + " lacks the rights " + (capRights(want) &^ capRights(got)).String() + " that " + capString(want) + " needs"
	}
	return "a capability of role " + got.Text + " cannot be used as role " + want.Text + " (" + capString(want) + ")"
}

// elabCapType elaborates `cap<Resource(index…), Rights, Role>`.
func (e *elaborator) elabCapType(t *syntax.TypeExpr, k *kenv, locals map[string]bool) (*Term, error) {
	c := t.Cap
	out := e.node(KCap, t.Span)
	out.Name, out.Value, out.Text = c.Resource, uint64(c.Rights), c.Role
	if out.Text == "" {
		out.Text = defaultCapRole
	}
	for i := range c.Index {
		a, err := e.elabType(&c.Index[i], k, locals)
		if err != nil {
			return nil, err
		}
		out.Args = append(out.Args, a)
	}
	if err := checkCapRole(out); err != nil {
		return nil, err
	}
	return out, nil
}

func isAuthorityPrim(name string) bool {
	return name == "revoke" || name == "revise" || name == "consume"
}

// elabAuthority elaborates revoke(c), revise(c, T) and consume(x) to the
// primitives of those names over the variable (and, for revise, the type).
func (e *elaborator) elabAuthority(k *kenv, x *syntax.Expr) (*Term, error) {
	out := e.node(KPrim, x.Span)
	out.Name = strings.ToLower(x.Kind.String())
	v, err := e.inferExpr(k, x.Args[0])
	if err != nil {
		return nil, err
	}
	out.Args = []*Term{v}
	if x.Kind == syntax.ExprRevise {
		target, err := e.elabType(x.Type, k, map[string]bool{})
		if err != nil {
			return nil, err
		}
		out.Args = append(out.Args, target)
	}
	if out.Type, err = inferAuthorityPrim(k, out); err != nil {
		return nil, err
	}
	return out, nil
}

// inferAuthorityPrim types the authority primitives:
//
//	consume(x) : A              for a local x : A, whose lifetime ends
//	revoke(c)  : Unit           for a unique capability c
//	revise(c, T) : T            for a unique capability c and a
//	                            capability type T it subsumes
func inferAuthorityPrim(k *kenv, t *Term) (*Term, error) {
	want := 1
	if t.Name == "revise" {
		want = 2
	}
	if len(t.Args) != want || t.Args[0] == nil || t.Args[0].Kind != KVar {
		return nil, typeError(t.Span, "%s takes a variable", t.Name)
	}
	x := t.Args[0]
	b, ok := k.lookup(x.Name)
	if !ok {
		return nil, typeError(x.Span, "%s(%s): %s is not a variable in scope", t.Name, x.Name, x.Name)
	}
	if b.Mult == ir.Erased {
		return nil, typeError(x.Span, "%s(%s): %s is erased", t.Name, x.Name, x.Name)
	}
	ty := unwrapComputation(b.Type)
	if t.Name == "consume" {
		return ty, nil
	}
	if !isUniqueCap(ty) {
		return nil, typeError(t.Span, "%s(%s) needs a unique (iso or trn) capability; %s has type %s", t.Name, x.Name, x.Name, ty)
	}
	if t.Name == "revoke" {
		return unitType(), nil
	}
	target := unwrapComputation(t.Args[1])
	if target == nil || target.Kind != KCap {
		return nil, typeError(t.Span, "revise(%s, %s): the target must be a capability type", x.Name, t.Args[1])
	}
	if err := checkCapType(k, target); err != nil {
		return nil, err
	}
	if !capSubsumes(k, ty, target) {
		return nil, typeError(t.Span, "revise(%s, …) can only attenuate: %s", x.Name, capMismatch(k, ty, target))
	}
	return target, nil
}

// checkCapabilities enforces the capability discipline of one
// declaration beyond its types: a unique capability is bound linearly,
// the SBI builtins (which act on the machine, not on an argument) run
// only while the function holds a live cap<SBI> granting X — one not yet
// revoked, revised, consumed or handed on as a unique value — and a
// device access only through a live cap<MMIO(base, len)> with the right
// it needs (mmio.go; its range is a verification condition). The
// boundary to foreign code is checked here too (checkForeign): a foreign
// function's declaration, and the HILANG functions handed to C.
func checkCapabilities(k *kenv, d *Decl) error {
	if err := checkForeign(k, d); err != nil {
		return typeError(d.Span, "%v", err)
	}
	for _, b := range d.Params {
		if isUniqueCap(b.Type) && b.Mult != ir.Linear {
			return typeError(d.Span, "unique capability %s : %s must be bound with multiplicity 1", b.Name, unwrapComputation(b.Type))
		}
	}
	var lamErr error
	visitTerms(d.Body, func(t *Term) bool {
		if lamErr != nil {
			return false
		}
		if t.Kind == KLam {
			for _, b := range t.Binds {
				if isUniqueCap(b.Type) && b.Mult != ir.Linear {
					lamErr = typeError(t.Span, "unique capability %s : %s must be bound with multiplicity 1", b.Name, unwrapComputation(b.Type))
				}
			}
		}
		return true
	})
	if lamErr != nil || d.Body == nil || !callsAuthorized(d.Body, k) {
		return lamErr
	}
	w := &capWalker{}
	kk := k
	live := map[string]*Term{}
	for _, b := range d.Params {
		kk = kk.bind(b.Name, b.Type, b.Mult)
		if ty := unwrapComputation(b.Type); ty != nil && ty.Kind == KCap {
			live[b.Name] = ty
		}
	}
	_, err := w.walk(d.Body, kk, live)
	return err
}

// visitTerms calls f on t and, while f returns true, its subterms.
func visitTerms(t *Term, f func(*Term) bool) {
	if t == nil || !f(t) {
		return
	}
	for _, a := range t.Args {
		visitTerms(a, f)
	}
	for _, c := range t.Cases {
		visitTerms(c.Body, f)
	}
}

func isSBIBuiltin(t *Term, k *kenv) bool {
	if t.Kind != KApp || len(t.Args) == 0 || t.Args[0].Kind != KVar {
		return false
	}
	name := t.Args[0].Name
	if name != "sbi_call" && name != "sbi_value" || k.defs.At(name) != nil {
		return false
	}
	_, local := k.lookup(name)
	return !local
}

// callsAuthorized reports whether t applies a builtin that needs a live
// capability: the SBI calls or a device access.
func callsAuthorized(t *Term, k *kenv) bool {
	found := false
	visitTerms(t, func(x *Term) bool {
		if _, mmio := isMMIOBuiltin(x, k); mmio || isSBIBuiltin(x, k) {
			found = true
		}
		return !found
	})
	return found
}

type capWalker struct{}

// walk threads the live capabilities through t in evaluation order and
// returns those live after it.
func (w *capWalker) walk(t *Term, k *kenv, live map[string]*Term) (map[string]*Term, error) {
	if t == nil {
		return live, nil
	}
	switch t.Kind {
	case KVar:
		if c, ok := live[t.Name]; ok && uniqueRole(c.Text) {
			delete(live, t.Name) // a unique capability is handed on
		}
		return live, nil
	case KPrim:
		if isAuthorityPrim(t.Name) {
			delete(live, t.Args[0].Name)
			return live, nil
		}
	case KApp:
		if isSBIBuiltin(t, k) {
			held := false
			for _, c := range live {
				if c.Name == "SBI" && capRights(c)&syntax.RightExec != 0 {
					held = true
				}
			}
			if !held {
				return nil, typeError(t.Span, "%s needs a live cap<SBI> granting X (no ambient authority)", t.Args[0].Name)
			}
		}
		if a, ok := isMMIOBuiltin(t, k); ok {
			if err := checkMMIOAccess(t, a, live); err != nil {
				return nil, err
			}
		}
	case KLet:
		if len(t.Binds) == 0 || len(t.Args) < 2 {
			break
		}
		live, err := w.walk(t.Args[0], k, live)
		if err != nil {
			return nil, err
		}
		inner, err := bindLet(k, t)
		if err != nil {
			return nil, err
		}
		name := t.Binds[0].Name
		saved, had := live[name]
		delete(live, name)
		if b, _ := inner.lookup(name); b != nil {
			if ty := unwrapComputation(b.Type); ty != nil && ty.Kind == KCap {
				live[name] = ty
			}
		}
		out, err := w.walk(t.Args[1], inner, live)
		if err != nil {
			return nil, err
		}
		delete(out, name)
		if had {
			out[name] = saved
		}
		return out, nil
	case KIf, KMatch:
		if len(t.Args) == 0 {
			break
		}
		live, err := w.walk(t.Args[0], k, live)
		if err != nil {
			return nil, err
		}
		var branches []*Term
		var envs []*kenv
		if t.Kind == KIf {
			branches, envs = t.Args[1:], []*kenv{k, k}
		} else {
			scrutTy, err := infer(k, t.Args[0])
			if err != nil {
				return nil, err
			}
			for _, c := range t.Cases {
				inner, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), t.Args[0])
				if err != nil {
					return nil, err
				}
				if !absurd {
					branches, envs = append(branches, c.Body), append(envs, inner)
				}
			}
		}
		var out map[string]*Term
		for i, b := range branches {
			arm := make(map[string]*Term, len(live))
			for n, c := range live {
				arm[n] = c
			}
			res, err := w.walk(b, envs[i], arm)
			if err != nil {
				return nil, err
			}
			if out == nil {
				out = res
				continue
			}
			for n := range out {
				if _, ok := res[n]; !ok {
					delete(out, n) // live after the branch only if live after every arm
				}
			}
		}
		if out == nil {
			out = live
		}
		return out, nil
	case KLam:
		inner := k
		arm := make(map[string]*Term, len(live))
		for n, c := range live {
			arm[n] = c
		}
		for _, b := range t.Binds {
			inner = inner.bind(b.Name, b.Type, b.Mult)
			delete(arm, b.Name)
			if ty := unwrapComputation(b.Type); ty != nil && ty.Kind == KCap {
				arm[b.Name] = ty
			}
		}
		if len(t.Args) > 0 {
			if _, err := w.walk(t.Args[0], inner, arm); err != nil {
				return nil, err
			}
		}
		free := map[string]bool{}
		freeNames(t, free)
		for n, c := range live {
			if free[n] && uniqueRole(c.Text) {
				delete(live, n) // captured by the closure
			}
		}
		return live, nil
	}
	inner := k
	for _, b := range t.Binds {
		if b.Type != nil && b.Name != "" {
			inner = inner.bind(b.Name, b.Type, b.Mult)
		}
	}
	for _, a := range t.Args {
		var err error
		if live, err = w.walk(a, inner, live); err != nil {
			return nil, err
		}
	}
	return live, nil
}
