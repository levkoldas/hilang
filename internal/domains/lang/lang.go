// Package lang implements the language-mechanism passes of §14.3 over
// the module's real CORE: borrows (`borrow x in { … }`, KBorrow), Pony
// reference capabilities (std::refcap's Iso, Val, Box, Ref and Tag),
// compile-time evaluation of `@[comptime]` functions, class instances
// (multimethod dispatch), platform effect boundaries (`@[platform(…)]`),
// opaque structures (`@[opaque(…)]`) and the component interface of
// `@[export]` functions.
package lang

import (
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/rewrite"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the language-mechanism passes.
const DiagCode = "domain-lang"

// scope is the set of names bound at a point of a declaration body.
type scope map[string]int

func (s scope) bind(names ...string) {
	for _, n := range names {
		if n != "" {
			s[n]++
		}
	}
}

func (s scope) unbind(names ...string) {
	for _, n := range names {
		if n == "" {
			continue
		}
		if s[n]--; s[n] <= 0 {
			delete(s, n)
		}
	}
}

// patternNames lists the variables a pattern binds.
func patternNames(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar && p.Name != "" {
		out = append(out, p.Name)
	}
	for _, a := range p.Args {
		out = patternNames(a, out)
	}
	return out
}

// binders are the names a term binds for its children: Args[from:] and
// every case body see them.
func binders(t *core.Term) (names []string, from int) {
	switch t.Kind {
	case core.KLet:
		if len(t.Binds) > 0 {
			return []string{t.Binds[0].Name}, 1
		}
	case core.KLam, core.KNewRegion, core.KBorrow, core.KHandle:
		for _, b := range t.Binds {
			names = append(names, b.Name)
		}
	}
	return names, 0
}

// walkScoped visits every term of a declaration body with the names
// bound around it (parameters included).
func walkScoped(d *core.Decl, visit func(t *core.Term, in scope)) {
	s := scope{}
	for _, p := range d.Params {
		s.bind(p.Name)
	}
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil {
			return
		}
		visit(t, s)
		names, from := binders(t)
		for i, a := range t.Args {
			if i == from {
				s.bind(names...)
			}
			walk(a)
		}
		if from < len(t.Args) {
			s.unbind(names...)
		}
		for _, c := range t.Cases {
			if c == nil {
				continue
			}
			pn := patternNames(c.Pattern, nil)
			s.bind(pn...)
			walk(c.Body)
			s.unbind(pn...)
		}
	}
	walk(d.Body)
}

// Borrow is one checked borrow.
type Borrow struct {
	Decl, Owner, OwnerType string
	Uses                   int // uses of the view inside the borrow
	Span                   ir.Span
}

// BorrowCheck verifies every `borrow x in { … }` of the module
// ("borrow-check"): the owner is bound where the borrow starts (the view
// is dominated by its owner); inside, x names the read-only View and the
// owner is unreachable, so it is neither moved nor mutated while the view
// lives; and the view dies with the borrow — no View occurs in the
// borrow's type. The elaborator rejects an escaping view (a result that
// can hold it, or a call with effects that could store it) at the borrow;
// this pass re-checks the admitted CORE and records every borrow.
func BorrowCheck(v *domains.View) ([]Borrow, error) {
	var out []Borrow
	var err error
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		walkScoped(d, func(t *core.Term, in scope) {
			if t.Kind != core.KBorrow || err != nil {
				return
			}
			if len(t.Binds) == 0 || len(t.Args) != 1 {
				err = domains.Diagnostic(DiagCode, t.Span, "%s: malformed borrow", d.Name)
				return
			}
			owner := t.Binds[0]
			if in[owner.Name] == 0 {
				err = domains.Diagnostic(DiagCode, t.Span, "%s: borrow of %s, which is not bound where the borrow starts", d.Name, owner.Name)
				return
			}
			if mentionsCon(t.Type, "View") {
				err = domains.Diagnostic(DiagCode, t.Span, "%s: the view of %s escapes its borrow through the type %s", d.Name, owner.Name, t.Type)
				return
			}
			ownerType := ""
			if owner.Type != nil && len(owner.Type.Args) > 0 {
				ownerType = owner.Type.Args[0].String()
			}
			out = append(out, Borrow{Decl: d.Name, Owner: owner.Name, OwnerType: ownerType, Uses: countFree(t.Args[0], owner.Name), Span: t.Span})
		})
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// mentionsCon reports whether a type mentions the constructor name.
func mentionsCon(t *core.Term, name string) bool {
	found := false
	rewrite.Walk(t, func(x *core.Term) bool {
		if x.Kind == core.KCon && x.Name == name {
			found = true
		}
		for _, b := range x.Binds {
			found = found || mentionsCon(b.Type, name)
		}
		return !found
	})
	return found
}

// countFree counts the free occurrences of name in t.
func countFree(t *core.Term, name string) int {
	if t == nil {
		return 0
	}
	if t.Kind == core.KVar {
		if t.Name == name {
			return 1
		}
		return 0
	}
	names, from := binders(t)
	n := 0
	for i, a := range t.Args {
		if i >= from && slices.Contains(names, name) {
			continue
		}
		n += countFree(a, name)
	}
	for _, c := range t.Cases {
		if c != nil && !slices.Contains(patternNames(c.Pattern, nil), name) {
			n += countFree(c.Body, name)
		}
	}
	return n
}

// maxUses is the largest number of free occurrences of name along one
// evaluation path of t: alternatives (if and match arms) take the
// maximum, everything else adds up. A lambda counts its body once.
func maxUses(t *core.Term, name string) int {
	n, _, _ := usesAt(t, name, 0)
	return n
}

// usesAt is maxUses with the span of the k-th occurrence along a path
// that has at least k (found is false when none has).
func usesAt(t *core.Term, name string, k int) (n int, at ir.Span, found bool) {
	if t == nil {
		return 0, at, false
	}
	seq := func(acc int, xs []*core.Term) int {
		for _, x := range xs {
			m, sp, ok := usesAt(x, name, k-acc)
			if !found && ok && k > acc {
				at, found = sp, true
			}
			acc += m
		}
		return acc
	}
	alt := func(acc int, xs []*core.Term) int {
		best := 0
		for _, x := range xs {
			m, sp, ok := usesAt(x, name, k-acc)
			if !found && ok && k > acc {
				at, found = sp, true
			}
			best = max(best, m)
		}
		return acc + best
	}
	switch t.Kind {
	case core.KVar:
		if t.Name == name {
			return 1, t.Span, k == 1
		}
		return 0, at, false
	case core.KIf:
		if len(t.Args) == 3 {
			n = alt(seq(0, t.Args[:1]), t.Args[1:])
			return n, at, found
		}
	case core.KMatch:
		var arms []*core.Term
		for _, c := range t.Cases {
			if c != nil && !slices.Contains(patternNames(c.Pattern, nil), name) {
				arms = append(arms, c.Body)
			}
		}
		n = alt(seq(0, t.Args), arms)
		return n, at, found
	}
	names, from := binders(t)
	var xs []*core.Term
	for i, a := range t.Args {
		if i >= from && slices.Contains(names, name) {
			continue
		}
		xs = append(xs, a)
	}
	n = seq(0, xs)
	return n, at, found
}

// The std::refcap modes.
const refcap = "std::refcap::"

// mode returns the reference-capability mode a type has ("" for none).
func mode(t *core.Term) string {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t != nil && t.Kind == core.KComputation && len(t.Args) > 0 {
		t = t.Args[0]
	}
	if t == nil || t.Kind != core.KCon {
		return ""
	}
	if m, ok := strings.CutPrefix(t.Name, refcap); ok {
		switch m {
		case "Iso", "Val", "Box", "Ref", "Tag":
			return m
		}
	}
	return ""
}

// unsendable returns what in a type makes a message carrying it unsafe:
// a mutable alias (Ref), a read-only alias of mutable data (Box), a
// borrowed View, a Region or Shared memory; "" when none occurs.
func unsendable(t *core.Term) string {
	bad := ""
	var walk func(x *core.Term)
	walk = func(x *core.Term) {
		if x == nil || bad != "" {
			return
		}
		if x.Kind == core.KCon {
			switch {
			case mode(x) == "Ref", mode(x) == "Box":
				bad = mode(x)
				return
			case mode(x) == "Tag":
				return // an identity: nothing behind it is reachable
			case x.Name == "View", x.Name == "Region", x.Name == "Shared":
				bad = x.Name
				return
			}
		}
		for _, a := range x.Args {
			walk(a)
		}
		for _, b := range x.Binds {
			walk(b.Type)
		}
	}
	walk(t)
	return bad
}

// Cap is one binder or message argument whose mode was checked.
type Cap struct {
	Decl, Name, Mode string
	Span             ir.Span
}

// DenyCheck enforces the deny properties of Pony's reference capabilities
// ("deny-cap-check", §14.2) on the module's real binders and messages:
//
//   - an Iso binder (parameter, let, λ or match variable) is used at most
//     once on every path: it is transferred, never aliased;
//   - a Val holds nothing mutable or borrowed: no Iso, Ref, Box, View,
//     Region or Shared inside it;
//   - a message — an operation of an effect marked @[actor] — carries
//     only sendable values: no Ref, Box, View, Region or Shared.
func DenyCheck(v *domains.View) ([]Cap, error) {
	actors := map[string]bool{}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind == "effect" && hasAttr(d, "actor") {
			actors[d.Name] = true
		}
	}
	var out []Cap
	var err error
	fail := func(span ir.Span, format string, args ...any) {
		if err == nil {
			err = domains.Diagnostic(DiagCode, span, format, args...)
		}
	}
	checkBinder := func(d *core.Decl, name string, ty *core.Term, body *core.Term, span ir.Span) {
		switch m := mode(ty); m {
		case "Iso":
			if n, at, _ := usesAt(body, name, 2); n > 1 {
				fail(at, "%s: %s is iso, but a path uses it %d times (an iso is transferred, never aliased)", d.Name, name, n)
			}
			out = append(out, Cap{Decl: d.Name, Name: name, Mode: m, Span: span})
		case "Val":
			inner := ty
			for inner.Kind == core.KRefine && len(inner.Args) > 0 {
				inner = inner.Args[0]
			}
			for _, a := range inner.Args {
				if bad := unsendable(a); bad != "" || mode(a) == "Iso" || mentionsMode(a, "Iso") {
					if bad == "" {
						bad = "Iso"
					}
					fail(span, "%s: %s is val (deeply immutable) but holds %s", d.Name, name, bad)
				}
			}
			out = append(out, Cap{Decl: d.Name, Name: name, Mode: m, Span: span})
		case "Box", "Ref", "Tag":
			out = append(out, Cap{Decl: d.Name, Name: name, Mode: m, Span: span})
		}
	}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Body == nil || strings.HasPrefix(d.Name, refcap) {
			continue
		}
		for _, p := range d.Params {
			checkBinder(d, p.Name, p.Type, d.Body, p.Span)
		}
		rewrite.Walk(d.Body, func(t *core.Term) bool {
			switch t.Kind {
			case core.KLet:
				if len(t.Binds) > 0 && len(t.Args) == 2 {
					checkBinder(d, t.Binds[0].Name, t.Binds[0].Type, t.Args[1], t.Span)
				}
			case core.KLam:
				for _, b := range t.Binds {
					if len(t.Args) > 0 {
						checkBinder(d, b.Name, b.Type, t.Args[0], t.Span)
					}
				}
			case core.KPerform:
				effect := effectOf(t.Name)
				if !actors[effect] {
					break
				}
				for _, a := range t.Args {
					if bad := unsendable(a.Type); bad != "" {
						fail(a.Span, "%s: message %s to actor %s carries %s (a mutable or borrowed alias)", d.Name, t.Name, effect, bad)
					}
				}
			}
			return err == nil
		})
		if err != nil {
			return nil, err
		}
	}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if !actors[d.Name] {
			continue
		}
		for _, op := range d.Ops {
			for ty := op.Type; ty != nil && ty.Kind == core.KPi && len(ty.Args) > 0; ty = ty.Args[0] {
				for _, b := range ty.Binds {
					if bad := unsendable(b.Type); bad != "" {
						return nil, domains.Diagnostic(DiagCode, op.Span, "%s: message %s takes %s (a mutable or borrowed alias)", d.Name, op.Name, bad)
					}
				}
			}
		}
	}
	return out, nil
}

func mentionsMode(t *core.Term, m string) bool {
	found := false
	rewrite.Walk(t, func(x *core.Term) bool {
		found = found || mode(x) == m
		return !found
	})
	return found
}

// effectOf is the effect of an operation label (`E<T>.op` → E).
func effectOf(label string) string {
	if i := strings.LastIndexByte(label, '.'); i >= 0 {
		label = label[:i]
	}
	if i := strings.IndexByte(label, '<'); i >= 0 {
		label = label[:i]
	}
	return label
}

// hasAttr reports whether a declaration carries attribute name.
func hasAttr(d *core.Decl, name string) bool {
	_, ok := attr(d, name)
	return ok
}

// attr returns the arguments of attribute name of a declaration.
func attr(d *core.Decl, name string) ([]string, bool) {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return domains.AttributeArgs(a), true
		}
	}
	return nil, false
}

// Folded is one call of a @[comptime] function replaced by its value.
type Folded struct {
	Decl, Call, Value, BuildKey string
	Span                        ir.Span
}

// Comptime evaluates the calls of `@[comptime]` functions at compile time
// ("comptime-eval"). Such a function must be total and effect-free (the
// deterministic sandbox: no I/O, no state, no allocation); every call whose
// arguments are closed constants is evaluated by the checked CORE
// evaluator and replaced by its Int, Nat or Bool value. A call that would
// trap or does not finish is an error at the call. The value is hashed
// with the call into the build key. It returns the rewritten module (nil
// when there is no such function).
func Comptime(v *domains.View) (*core.ModuleData, []Folded, error) {
	staged := map[string]*core.Decl{}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if !hasAttr(d, "comptime") {
			continue
		}
		if d.Kind != "fn" || !slices.Contains(d.Modifiers, "total") || len(d.Effect.Labels) > 0 || d.Effect.Tail != "" {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: a @[comptime] function must be total and effect-free (the sandbox has no effects)", d.Name)
		}
		staged[d.Name] = d
	}
	if len(staged) == 0 {
		return nil, nil, nil
	}
	var folded []Folded
	var err error
	out, _ := rewrite.Module(v.Data, func(d *core.Decl) rewrite.Func {
		if staged[d.Name] != nil {
			return nil // a staged function's own recursion stays
		}
		return func(t *core.Term) (*core.Term, bool) {
			head, args := rewrite.Head(t)
			if t.Kind != core.KApp || staged[head] == nil || err != nil {
				return nil, false
			}
			for _, a := range args {
				if _, ok := v.Eval(a); !ok && !a.IsType() {
					return nil, false // not a closed constant: evaluated at run time
				}
			}
			val, ok := v.Eval(t)
			if !ok {
				err = domains.Diagnostic(DiagCode, t.Span, "%s: comptime call %s traps or does not finish", d.Name, t)
				return nil, false
			}
			var lit *core.Term
			switch val.Kind {
			case domains.VInt:
				lit = rewrite.Int(val.Int, t.Span)
			case domains.VNat:
				lit = rewrite.Nat(val.Int, t.Span)
			case domains.VBool:
				lit = rewrite.Bool(val.Bool, t.Span)
			default:
				err = domains.Diagnostic(DiagCode, t.Span, "%s: comptime call %s yields a %s; a staged value is an Int, Nat or Bool", d.Name, t, val.Kind)
				return nil, false
			}
			lit.Type = t.Type
			text := val.String()
			folded = append(folded, Folded{Decl: d.Name, Call: t.String(), Value: text,
				BuildKey: hash.Bytes([]byte(t.String() + "=" + text)).String(), Span: t.Span})
			return lit, true
		}
	})
	if err != nil {
		return nil, nil, err
	}
	return &out, folded, nil
}

// Instance is one class instance with its methods' effect summaries.
type Instance struct {
	Name, Class, Head string
	Methods           map[string]string // method function → effect row and grade
}

// Coherence checks multimethod dispatch over the module's classes
// ("dispatch-coherence", choices.md C9): the instances of a class must not
// overlap — no two heads unify, so every dispatch goal has at most one
// solution and the declaration order never changes the meaning — and it
// records each instance method's effect row and grade, the summary a
// specialised call inherits.
func Coherence(v *domains.View) (map[string][]Instance, error) {
	byClass := map[string][]*core.Decl{}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind != "fn" || !slices.Contains(d.Modifiers, "instance") || d.Result == nil || d.Result.Kind != core.KCon {
			continue
		}
		byClass[d.Result.Name] = append(byClass[d.Result.Name], d)
	}
	out := map[string][]Instance{}
	for _, class := range slices.Sorted(maps.Keys(byClass)) {
		insts := byClass[class]
		for j, b := range insts {
			for _, a := range insts[:j] {
				if unifiable(a, b) {
					return nil, domains.Diagnostic(DiagCode, b.Span, "instance %s overlaps instance %s of %s: both provide %s", b.Name, a.Name, class, b.Result)
				}
			}
		}
		for _, d := range insts {
			inst := Instance{Name: d.Name, Class: class, Head: d.Result.String(), Methods: map[string]string{}}
			if _, args := rewrite.Head(d.Body); len(args) > 0 {
				for _, a := range args {
					if a.Kind != core.KVar {
						continue
					}
					if m := v.Decl(a.Name); m != nil && m.Kind == "fn" {
						inst.Methods[m.Name] = fmt.Sprintf("%s %s", m.Effect, m.Grade)
					}
				}
			}
			out[class] = append(out[class], inst)
		}
	}
	return out, nil
}

// unifiable reports whether the heads of two instances unify, their
// binders being the variables (renamed apart).
func unifiable(a, b *core.Decl) bool {
	vars := map[string]bool{}
	for _, p := range a.Params {
		vars["a:"+p.Name] = true
	}
	for _, p := range b.Params {
		vars["b:"+p.Name] = true
	}
	sub := map[string]*tnode{}
	return unify(toNode(a.Result, "a:", a.Params), toNode(b.Result, "b:", b.Params), vars, sub)
}

// tnode is a first-order type term for unification.
type tnode struct {
	head  string // constructor or literal text; a variable's renamed name
	isVar bool
	args  []*tnode
}

func toNode(t *core.Term, side string, params []*core.Binding) *tnode {
	if t == nil {
		return &tnode{head: "?"}
	}
	if t.Kind == core.KVar && slices.ContainsFunc(params, func(p *core.Binding) bool { return p.Name == t.Name }) {
		return &tnode{head: side + t.Name, isVar: true}
	}
	n := &tnode{head: fmt.Sprintf("%d:%s:%s", t.Kind, t.Name, t.Text)}
	for _, a := range t.Args {
		n.args = append(n.args, toNode(a, side, params))
	}
	return n
}

func resolve(n *tnode, sub map[string]*tnode) *tnode {
	for n.isVar {
		s, ok := sub[n.head]
		if !ok {
			return n
		}
		n = s
	}
	return n
}

func occurs(v string, n *tnode, sub map[string]*tnode) bool {
	n = resolve(n, sub)
	if n.isVar {
		return n.head == v
	}
	for _, a := range n.args {
		if occurs(v, a, sub) {
			return true
		}
	}
	return false
}

func unify(x, y *tnode, vars map[string]bool, sub map[string]*tnode) bool {
	x, y = resolve(x, sub), resolve(y, sub)
	switch {
	case x.isVar && y.isVar && x.head == y.head:
		return true
	case x.isVar:
		if occurs(x.head, y, sub) {
			return false
		}
		sub[x.head] = y
		return true
	case y.isVar:
		return unify(y, x, vars, sub)
	}
	if x.head != y.head || len(x.args) != len(y.args) {
		return false
	}
	for i := range x.args {
		if !unify(x.args[i], y.args[i], vars, sub) {
			return false
		}
	}
	return true
}

// Boundary is a checked platform declaration.
type Boundary struct {
	Decl     string
	Platform []string
	Used     []string // the effect labels the declaration performs
}

// builtinLabels are the effect labels of builtins, named directly in a
// platform list.
func allowedBy(label string, platform []string) bool {
	base := effectOf(label)
	for _, p := range platform {
		if p == label || p == base || strings.HasPrefix(label, p+"<") {
			return true
		}
	}
	return false
}

// PlatformCheck enforces `@[platform(E₁, …)]` ("platform-boundary-check"):
// a declaration running on a platform performs, directly or through any
// function it calls, only operations of the effects the platform lists
// (builtin labels such as io or alloc are listed by name). A perform
// outside the platform is an error at the perform; a call whose effect
// row leaves the platform is an error at the call.
func PlatformCheck(v *domains.View) ([]Boundary, error) {
	var out []Boundary
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		platform, ok := attr(d, "platform")
		if !ok || d.Body == nil {
			continue
		}
		var err error
		used := map[string]bool{}
		rewrite.Walk(d.Body, func(t *core.Term) bool {
			if err != nil {
				return false
			}
			switch t.Kind {
			case core.KPerform:
				used[t.Name] = true
				if !allowedBy(t.Name, platform) {
					err = domains.Diagnostic(DiagCode, t.Span, "%s: operation %s is not provided by platform %s", d.Name, t.Name, strings.Join(platform, ", "))
				}
			case core.KVar:
				callee := v.Decl(t.Name)
				if callee == nil || callee == d {
					break
				}
				for _, l := range callee.Effect.Labels {
					used[l] = true
					if !allowedBy(l, platform) {
						err = domains.Diagnostic(DiagCode, t.Span, "%s: calling %s performs %s, which platform %s does not provide", d.Name, t.Name, l, strings.Join(platform, ", "))
						return false
					}
				}
			}
			return true
		})
		if err != nil {
			return nil, err
		}
		for _, l := range d.Effect.Labels {
			if !allowedBy(l, platform) {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: its effect row has %s, which platform %s does not provide", d.Name, l, strings.Join(platform, ", "))
			}
		}
		labels := slices.Sorted(maps.Keys(used))
		out = append(out, Boundary{Decl: d.Name, Platform: platform, Used: labels})
	}
	return out, nil
}

// Opaque is one opaque structure: its interface and the digest of its
// hidden refinements.
type Opaque struct {
	Type      string
	Interface []string
	Digest    string
}

// OpaqueCheck enforces `@[opaque(f₁, …)]` on a data or structure
// declaration ("opaque-refine"): its constructors, field projections and
// matches on it occur only in the listed interface functions (and the
// projections themselves), so clients rely on the interface, never on the
// representation or its refinement predicates. The predicates' digest is
// recorded for the interface artifact: the proof stays with the module
// while the predicate stays hidden.
func OpaqueCheck(v *domains.View) ([]Opaque, error) {
	var out []Opaque
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		iface, ok := attr(d, "opaque")
		if !ok {
			continue
		}
		if d.Kind != "data" {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[opaque] applies to data and structure declarations", d.Name)
		}
		hidden := map[string]bool{}
		var preds []string
		for _, c := range d.Ctors {
			hidden[c.Name] = true
			preds = append(preds, c.Type.String())
		}
		inside := map[string]bool{}
		for _, f := range iface {
			if v.Decl(f) == nil {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: interface function %s is not declared", d.Name, f)
			}
			inside[f] = true
		}
		for j := range v.Data.Decls {
			p := &v.Data.Decls[j]
			if p.Kind == "fn" && strings.HasPrefix(p.Name, d.Name+".") && slices.Contains(p.Modifiers, "total") && projectionOf(p, d) {
				hidden[p.Name] = true
				inside[p.Name] = true
			}
		}
		for j := range v.Data.Decls {
			c := &v.Data.Decls[j]
			if inside[c.Name] || c.Body == nil {
				continue
			}
			var err error
			rewrite.Walk(c.Body, func(t *core.Term) bool {
				if err != nil {
					return false
				}
				if t.Kind == core.KVar && hidden[t.Name] {
					err = domains.Diagnostic(DiagCode, t.Span, "%s uses %s of opaque %s; its interface is %s", c.Name, t.Name, d.Name, strings.Join(iface, ", "))
				}
				for _, cs := range t.Cases {
					if cs != nil && cs.Pattern != nil && cs.Pattern.Kind == core.PatCtor && hidden[cs.Pattern.Name] {
						err = domains.Diagnostic(DiagCode, cs.Span, "%s matches on opaque %s; its interface is %s", c.Name, d.Name, strings.Join(iface, ", "))
					}
				}
				return err == nil
			})
			if err != nil {
				return nil, err
			}
		}
		sort.Strings(preds)
		out = append(out, Opaque{Type: d.Name, Interface: iface, Digest: hash.Bytes([]byte(strings.Join(preds, "\n"))).String()})
	}
	return out, nil
}

// projectionOf reports whether p is a field projection of structure d
// (one explicit parameter of type d whose body matches it).
func projectionOf(p *core.Decl, d *core.Decl) bool {
	explicit := 0
	var self *core.Binding
	for _, b := range p.Params {
		if b.Mult != ir.Erased {
			explicit++
			self = b
		}
	}
	return explicit == 1 && self.Type != nil && self.Type.Kind == core.KCon && self.Type.Name == d.Name &&
		p.Body != nil && p.Body.Kind == core.KMatch
}
