package core

import (
	"sort"
	"strings"

	"hilang/internal/core/track"
)

// Coverage checking for match expressions with the usefulness algorithm of
// Maranget, "Warnings for pattern matching" (JFP 2007): a row is useful
// with respect to a pattern matrix when some value matches it and no
// earlier row. A match is exhaustive when the wildcard row is useless
// after all arms, and an arm is inaccessible when it is useless after the
// arms above it. Each step specializes the matrix by one constructor;
// the cost is exponential in the worst case (the problem is NP-complete,
// Sekar et al. 1995) but linear in practice for the matrix sizes of
// hand-written matches.

// head identifies a pattern constructor and its arity.
type head struct {
	key   string
	arity int
}

type ctorHead struct {
	head   head
	result *Term
}

type coverage struct {
	signatures *track.Table[*Term]
	info       *track.Table[*ctorInfo]
	ctors      map[string]ctorHead
	data       map[string][]string // data type → sorted constructor names
	// excluded lists the constructors of the scrutinee's family that
	// cannot build its indices (Cons for a Vect 0 a): they need no arm.
	excluded map[string]bool
}

// Only constructor patterns need the family table. Read each signature
// once and reuse its arity and result throughout specialization. A
// constructor pattern's arguments are its index variables then its
// fields.
func (c *coverage) loadConstructors() {
	if c.ctors != nil {
		return
	}
	c.ctors = make(map[string]ctorHead, c.signatures.Len())
	c.data = make(map[string][]string)
	for name, sig := range c.signatures.All() {
		arity := 0
		result := sig
		if ci := c.info.At(name); ci != nil {
			arity = len(ci.locals) + len(ci.fields)
			result = ci.result
		} else {
			fields, res := ctorSignature(sig)
			arity, result = len(fields), res
		}
		c.ctors[name] = ctorHead{head{"c:" + name, arity}, result}
		if result != nil && result.Kind == KCon {
			c.data[result.Name] = append(c.data[result.Name], name)
		}
	}
	for t := range c.data {
		sort.Strings(c.data[t])
	}
}

func isWild(p *Pattern) bool { return p == nil || p.Kind == PatVar || p.Kind == PatWildcard }

func (c *coverage) headOf(p *Pattern) head {
	switch p.Kind {
	case PatCtor:
		c.loadConstructors()
		if ctor, ok := c.ctors[p.Name]; ok {
			return ctor.head
		}
		return head{"c:" + p.Name, 0}
	case PatLiteral:
		return head{"l:" + p.Lit, 0}
	case PatTuple:
		return head{"tuple", len(p.Args)}
	case PatInl:
		return head{"inl", 1}
	case PatInr:
		return head{"inr", 1}
	}
	return head{}
}

// complete returns the full constructor set when the heads cover their
// type, or nil.
func (c *coverage) complete(heads map[string]head) []head {
	has := func(k string) bool { _, ok := heads[k]; return ok }
	for k, h := range heads {
		switch {
		case h.key == "tuple":
			return []head{h}
		case k == "inl" || k == "inr":
			if has("inl") && has("inr") {
				return []head{heads["inl"], heads["inr"]}
			}
			return nil
		case k == "l:true" || k == "l:false":
			if has("l:true") && has("l:false") {
				return []head{heads["l:true"], heads["l:false"]}
			}
			return nil
		case k == "l:()":
			return []head{h}
		case strings.HasPrefix(k, "c:"):
			res := c.ctors[strings.TrimPrefix(k, "c:")].result
			if res == nil || res.Kind != KCon {
				return nil
			}
			var all []head
			for _, name := range c.data[res.Name] {
				if c.excluded[name] {
					continue
				}
				key := c.ctors[name].head.key
				if !has(key) {
					return nil
				}
				all = append(all, heads[key])
			}
			return all
		}
	}
	return nil
}

// specialize keeps the rows compatible with h, replacing their first
// column by its sub-patterns.
func specialize(c *coverage, rows [][]*Pattern, h head) [][]*Pattern {
	var out [][]*Pattern
	for _, r := range rows {
		p := r[0]
		if isWild(p) {
			out = append(out, prependWild(h.arity, r[1:]))
			continue
		}
		if c.headOf(p) != h {
			continue
		}
		out = append(out, prependPatterns(p.Args, r[1:]))
	}
	return out
}

// Coverage only reads its rows, so empty concatenations can borrow either
// side. A nonempty concatenation needs only one allocation and copy.
func prependPatterns(args, tail []*Pattern) []*Pattern {
	if len(args) == 0 {
		return tail
	}
	if len(tail) == 0 {
		return args
	}
	row := make([]*Pattern, len(args)+len(tail))
	copy(row, args)
	copy(row[len(args):], tail)
	return row
}

func prependWild(n int, tail []*Pattern) []*Pattern {
	if n == 0 {
		return tail
	}
	row := make([]*Pattern, n+len(tail))
	copy(row[n:], tail)
	return row
}

// useful reports whether q matches a value no row of rows matches. Only
// non-exhaustiveness diagnostics need a witness.
func (c *coverage) useful(rows [][]*Pattern, q []*Pattern, witness bool) (bool, []string) {
	if len(q) == 0 {
		return len(rows) == 0, nil
	}
	if len(rows) == 0 && !witness {
		return true, nil
	}
	if !isWild(q[0]) {
		h := c.headOf(q[0])
		qs := prependPatterns(q[0].Args, q[1:])
		ok, w := c.useful(specialize(c, rows, h), qs, witness)
		if !ok || !witness {
			return ok, nil
		}
		return true, rebuild(h, w)
	}
	heads := map[string]head{}
	for _, r := range rows {
		if !isWild(r[0]) {
			h := c.headOf(r[0])
			heads[h.key] = h
		}
	}
	if all := c.complete(heads); all != nil {
		for _, h := range all {
			qs := prependWild(h.arity, q[1:])
			if ok, w := c.useful(specialize(c, rows, h), qs, witness); ok {
				if !witness {
					return true, nil
				}
				return true, rebuild(h, w)
			}
		}
		return false, nil
	}
	var def [][]*Pattern
	for _, r := range rows {
		if isWild(r[0]) {
			def = append(def, r[1:])
		}
	}
	ok, w := c.useful(def, q[1:], witness)
	if !ok || !witness {
		return ok, nil
	}
	return true, append([]string{c.missing(heads)}, w...)
}

// missing names a value outside the heads seen in a column.
func (c *coverage) missing(heads map[string]head) string {
	for k := range heads {
		if strings.HasPrefix(k, "c:") {
			res := c.ctors[strings.TrimPrefix(k, "c:")].result
			if res != nil {
				for _, name := range c.data[res.Name] {
					h := c.ctors[name].head
					if _, ok := heads[h.key]; !ok && !c.excluded[name] {
						return strings.TrimSpace(name + strings.Repeat(" _", h.arity))
					}
				}
			}
		}
		if k == "l:true" {
			return "false"
		}
		if k == "l:false" {
			return "true"
		}
		if k == "inl" {
			return "inr _"
		}
		if k == "inr" {
			return "inl _"
		}
	}
	return "_"
}

// rebuild folds a witness's first arity entries under constructor h.
func rebuild(h head, w []string) []string {
	args := w[:h.arity]
	rest := w[h.arity:]
	var s string
	switch {
	case h.key == "tuple":
		s = "(" + strings.Join(args, ", ") + ")"
	case h.key == "inl" || h.key == "inr":
		s = h.key + " " + paren(args[0])
	default:
		parts := []string{strings.TrimPrefix(strings.TrimPrefix(h.key, "c:"), "l:")}
		for _, a := range args {
			parts = append(parts, paren(a))
		}
		s = strings.Join(parts, " ")
	}
	return append([]string{s}, rest...)
}

func paren(s string) string {
	if strings.Contains(s, " ") && !strings.HasPrefix(s, "(") {
		return "(" + s + ")"
	}
	return s
}

// checkCoverage checks every match in t: a non-exhaustive match is an
// error unless partial is set; each inaccessible arm is returned as a
// diagnostic. The walk keeps the typing context so that a match on an
// indexed family needs no arm for a constructor its indices rule out.
func checkCoverage(k *kenv, d *Decl) ([]Diagnostic, error) {
	for _, b := range d.Params {
		k = k.bind(b.Name, b.Type, b.Mult)
	}
	t, partial := d.Body, d.isPartial()
	var diags []Diagnostic
	var walk func(k *kenv, t *Term) error
	walkAll := func(k *kenv, ts []*Term) error {
		for _, a := range ts {
			if err := walk(k, a); err != nil {
				return err
			}
		}
		return nil
	}
	walk = func(k *kenv, t *Term) error {
		if t == nil {
			return nil
		}
		switch t.Kind {
		case KMatch:
			if len(t.Args) == 0 {
				return nil
			}
			c := coverage{signatures: k.ctors, info: k.ctorInfo, excluded: map[string]bool{}}
			scrutTy, tyErr := infer(k, t.Args[0])
			if tyErr == nil {
				if st := whnfType(k, unwrapComputation(scrutTy)); st != nil && st.Kind == KCon && k.data.At(st.Name) != nil {
					for _, name := range k.data.At(st.Name).ctors {
						ci := k.ctorInfo.At(name)
						p := &Pattern{Kind: PatCtor, Name: name, Implicit: len(ci.locals)}
						for _, l := range ci.locals {
							p.Args = append(p.Args, &Pattern{Kind: PatVar, Name: l.Name + "'"})
						}
						for range ci.fields {
							p.Args = append(p.Args, &Pattern{Kind: PatWildcard})
						}
						if info, err := ctorCase(k, scrutTy, p); err == nil && info.absurd {
							c.excluded[name] = true
						}
					}
				}
			}
			var err error
			if diags, err = c.checkMatch(t, partial, diags); err != nil {
				return err
			}
			if err := walk(k, t.Args[0]); err != nil {
				return err
			}
			for _, cs := range t.Cases {
				inner := k
				if tyErr == nil {
					ctx, absurd, err := patternContext(k, cs.Pattern, unwrapComputation(scrutTy), t.Args[0])
					if err != nil || absurd {
						continue
					}
					inner = ctx
				}
				if err := walk(inner, cs.Body); err != nil {
					return err
				}
			}
			return nil
		case KLet:
			if len(t.Args) == 2 && len(t.Binds) > 0 {
				if err := walk(k, t.Args[0]); err != nil {
					return err
				}
				inner, err := bindLet(k, t)
				if err != nil {
					inner = k.bind(t.Binds[0].Name, t.Binds[0].Type, t.Binds[0].Mult)
				}
				return walk(inner, t.Args[1])
			}
		case KLam, KNewRegion, KBorrow:
			inner := k
			for _, b := range t.Binds {
				ty := b.Type
				if t.Kind == KNewRegion {
					ty = con("Region")
				}
				inner = inner.bind(b.Name, ty, b.Mult)
			}
			return walkAll(inner, t.Args)
		}
		if err := walkAll(k, t.Args); err != nil {
			return err
		}
		for _, cs := range t.Cases {
			if err := walk(k, cs.Body); err != nil {
				return err
			}
		}
		return nil
	}
	err := walk(k, t)
	return diags, err
}

func (c *coverage) checkMatch(t *Term, partial bool, diags []Diagnostic) ([]Diagnostic, error) {
	patterns := make([]*Pattern, len(t.Cases))
	rows := make([][]*Pattern, 0, len(t.Cases))
	// Until the first wildcard arm, a concrete arm needs only the
	// previously specialized rows with the same head.
	grouped := map[head][][]*Pattern{}
	var emptyRow [1][]*Pattern
	covered := false
	for i, cs := range t.Cases {
		p := cs.Pattern
		ok := false
		if !covered {
			if isWild(p) {
				ok, _ = c.useful(rows, []*Pattern{nil}, false)
				covered = true
			} else {
				h := c.headOf(p)
				prior := grouped[h]
				ok, _ = c.useful(prior, p.Args, false)
				if len(prior) == 0 && len(p.Args) == 0 {
					grouped[h] = emptyRow[:]
				} else {
					grouped[h] = append(prior, p.Args)
				}
				patterns[i] = p
				rows = append(rows, patterns[i:i+1:i+1])
			}
		}
		if !ok {
			span := cs.Span
			if cs.Body != nil {
				span = cs.Body.Span // point at the arm's body
			}
			diags = append(diags, Diagnostic{Code: "core-coverage", Span: span,
				Message: "inaccessible match arm: earlier arms cover every value it matches"})
		}
	}
	if !partial && !covered {
		if ok, w := c.useful(rows, []*Pattern{nil}, true); ok {
			return diags, typeError(t.Span, "non-exhaustive match: %s is not covered", w[0])
		}
	}
	return diags, nil
}

func (d *Decl) isPartial() bool {
	for _, m := range d.Modifiers {
		if m == "partial" {
			return true
		}
	}
	return false
}
