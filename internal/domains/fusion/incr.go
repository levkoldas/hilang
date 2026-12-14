package fusion

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Self-adjusting computation (incr-name, §15.3): every call of an
// `@[incr]` function is named by its arguments (nominal keys), and its
// result is recorded under that name in a table the outermost call
// allocates; a call whose name is recorded returns the recorded result
// instead of recomputing its dependency cone (Acar, Blelloch and Harper,
// POPL 2002; Adapton's names, PLDI 2014). The function's recursive calls
// go through the table, so overlapping subcomputations run once:
// exponential recursions such as Fibonacci become linear. The table is a
// direct-mapped cache of 1024 slots (a slot holds a valid mark, the name
// and the result; a colliding name evicts). The rewrite is exact because
// the function is pure and total: a recorded call completed without
// trapping and would compute the same result again, and the calls that
// are evaluated happen in the original order.

// incrSlots is the number of slots of a memo table (a power of two).
const incrSlots = 1024

// Memoized is one `@[incr]` function.
type Memoized struct {
	Decl     string
	Function string // the memoizing body
	Names    []string
	Span     ir.Span
}

// Memoize rewrites every `@[incr]` function of the module.
func Memoize(v *domains.View) (*core.ModuleData, []Memoized, error) {
	decls := v.Attributed("incr")
	if len(decls) == 0 {
		return nil, nil, nil
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	p := newPurity(v)
	var record []Memoized
	added := core.Row{}
	changed := map[string]bool{}
	for _, d := range decls {
		if d.Kind != "fn" || d.Body == nil || d.Result == nil || d.Result.Kind != core.KCon || d.Result.Name != "Int" {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "@[incr] %s is not a function returning Int", d.Name)
		}
		var keys []string
		for _, b := range d.Params {
			if b.Mult == ir.Erased || b.Type == nil || b.Type.Kind != core.KCon || (b.Type.Name != "Int" && b.Type.Name != "Nat") {
				return nil, nil, domains.Diagnostic(DiagCode, d.Span, "@[incr] %s: parameter %s is not an Int or a Nat, so it cannot name a call", d.Name, b.Name)
			}
			keys = append(keys, b.Name)
		}
		if len(keys) == 0 {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "@[incr] %s has no parameter to name its calls", d.Name)
		}
		if _, ok := p.global(d.Name); !ok {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "@[incr] %s is not a pure total function: its results cannot be reused", d.Name)
		}
		m, err := memoize(&out, d, keys)
		if err != nil {
			return nil, nil, err
		}
		record = append(record, m)
		changed[d.Name] = true
		changed[m.Function] = true
	}
	for i := range out.Decls {
		if changed[out.Decls[i].Name] {
			added = domains.UnionRow(added, out.Decls[i].Effect)
		}
	}
	// The callers of the rewritten functions take the table's effects.
	for grew := true; grew; {
		grew = false
		for i := range out.Decls {
			d := &out.Decls[i]
			if changed[d.Name] || d.Body == nil {
				continue
			}
			found := false
			walkTerm(d.Body, func(t *core.Term) {
				found = found || t.Kind == core.KVar && changed[t.Name]
			})
			if found {
				changed[d.Name], grew = true, true
				d.Effect = domains.UnionRow(d.Effect, added)
			}
		}
	}
	return &out, record, nil
}

// memoize adds the helpers and the memoizing body of d to out and makes d
// call it with a fresh table.
func memoize(out *core.ModuleData, d *core.Decl, keys []string) (Memoized, error) {
	n := len(keys)
	words := n + 2 // valid mark, the name's words, the result
	base := freshFamily(out, d.Name+"Memo", "Table", "Slot", "Hit", "Get", "Put")
	var ks, kdecls []string
	for i := range n {
		ks = append(ks, fmt.Sprintf("k%d", i+1))
		kdecls = append(kdecls, fmt.Sprintf("(k%d : Int)", i+1))
	}
	// Multiplicative hashing of the name: the slot is bits 40… of
	// (… (k₁ · C) + k₂ …) · C, which every bit of every key reaches.
	hash := "0"
	for _, k := range ks {
		hash = "((" + hash + " +% " + k + ") *% 6364136223846793005)"
	}
	var hit, put []string
	hit = append(hit, "atomic_get s b = 1")
	for i, k := range ks {
		hit = append(hit, fmt.Sprintf("atomic_get s (b + %d) = %s", i+1, k))
		put = append(put, fmt.Sprintf("let u%d = atomic_set s (b + %d) %s in ", i+1, i+1, k))
	}
	src := fmt.Sprintf(`module incr::generated where
  total fn %[1]sTable (words : Int) : Shared = shared_new words

  total fn %[1]sSlot %[2]s : Int = ((%[3]s >> 40) & %[4]d) * %[5]d

  total fn %[1]sHit (s : Shared) (b : Int) %[2]s : Bool = %[6]s

  total fn %[1]sGet (s : Shared) (b : Int) : Int = atomic_get s (b + %[7]d)

  total fn %[1]sPut (s : Shared) (b : Int) %[2]s (v : Int) : Int
    = %[8]slet w = atomic_set s (b + %[7]d) v in let f = atomic_set s b 1 in v
`, base, strings.Join(kdecls, " "), hash, incrSlots-1, words, strings.Join(hit, " ∧ "), n+1, strings.Join(put, ""))
	helpers := []string{base + "Table", base + "Slot", base + "Hit", base + "Get", base + "Put"}
	gen, err := domains.Generate(src, d.Span, helpers...)
	if err != nil {
		return Memoized{}, fmt.Errorf("fusion: the memo table of %s: %w", d.Name, err)
	}
	table, slot, hitD, get, putD := &gen[0], &gen[1], &gen[2], &gen[3], &gen[4]
	span := d.Span
	intT := &core.Term{Kind: core.KCon, Name: "Int", Span: span}
	sharedT := &core.Term{Kind: core.KCon, Name: "Shared", Span: span}
	used := map[string]bool{}
	for _, k := range keys {
		used[k] = true
	}
	walkTerm(d.Body, func(t *core.Term) {
		used[t.Name] = true
		for _, b := range t.Binds {
			if b != nil {
				used[b.Name] = true
			}
		}
	})
	sName := freshPrefix("memo_s", used)
	bName := freshPrefix("memo_b", used)
	sVar := &core.Term{Kind: core.KVar, Name: sName, Type: sharedT, Span: span}
	bVar := &core.Term{Kind: core.KVar, Name: bName, Type: intT, Span: span}
	params := func() []*core.Term {
		out := make([]*core.Term, n)
		for i, b := range d.Params {
			out[i] = &core.Term{Kind: core.KVar, Name: b.Name, Type: b.Type, Span: span}
		}
		return out
	}
	// The memoizing body: d's parameters, then the table.
	memo := *d
	memo.Name = base
	memo.Attributes = slices.DeleteFunc(slices.Clone(d.Attributes), func(a string) bool { return domains.AttributeName(a) == "incr" })
	memo.Params = append(slices.Clone(d.Params), &core.Binding{Name: sName, Mult: ir.Unrestricted, Type: sharedT, Span: span})
	memo.Effect = domains.UnionRow(d.Effect, domains.UnionRow(get.Effect, putD.Effect))
	memoRef := domains.FnRef(&memo, span)
	var recurse func(t *core.Term) (*core.Term, error)
	recurse = func(t *core.Term) (*core.Term, error) {
		if t == nil || t.IsType() {
			return t, nil
		}
		if t.Kind == core.KVar && t.Name == d.Name {
			return nil, domains.Diagnostic(DiagCode, t.Span, "@[incr] %s is used as a value in its own body, not called", d.Name)
		}
		c := *t
		changed := false
		start := 0
		if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar && t.Args[0].Name == d.Name {
			start = 1
		}
		if len(t.Args) > 0 {
			c.Args = slices.Clone(t.Args)
			for i := start; i < len(t.Args); i++ {
				r, err := recurse(t.Args[i])
				if err != nil {
					return nil, err
				}
				if r != t.Args[i] {
					c.Args[i], changed = r, true
				}
			}
		}
		if start == 1 {
			c.Args[0] = memoRef
			c.Args = append(c.Args, sVar)
			c.Effect = domains.UnionRow(t.Effect, memo.Effect)
			return &c, nil
		}
		if len(t.Cases) > 0 {
			c.Cases = slices.Clone(t.Cases)
			for i, k := range t.Cases {
				r, err := recurse(k.Body)
				if err != nil {
					return nil, err
				}
				if r != k.Body {
					nk := *k
					nk.Body = r
					c.Cases[i], changed = &nk, true
				}
			}
		}
		if !changed {
			return t, nil
		}
		return &c, nil
	}
	body, err := recurse(d.Body)
	if err != nil {
		return Memoized{}, err
	}
	withS := func(args ...*core.Term) []*core.Term { return append([]*core.Term{sVar, bVar}, args...) }
	compute := domains.Call(putD, span, append(withS(params()...), body)...)
	cond := domains.Call(hitD, span, withS(params()...)...)
	lookup := &core.Term{Kind: core.KIf, Args: []*core.Term{cond, domains.Call(get, span, sVar, bVar), compute}, Type: intT,
		Effect: memo.Effect, Span: span}
	memo.Body = &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: bName, Mult: ir.Unrestricted, Type: intT, Span: span}},
		Args: []*core.Term{domains.Call(slot, span, params()...), lookup}, Type: intT, Effect: memo.Effect, Span: span}
	size := strconv.Itoa(incrSlots * words)
	tableCall := domains.Call(table, span, &core.Term{Kind: core.KLit, Name: "int", Text: size, Value: uint64(incrSlots * words), Type: intT, Span: span})
	wrapped := domains.Call(&memo, span, append(params(), tableCall)...)
	wrapped.Type = d.Result
	i := slices.IndexFunc(out.Decls, func(x core.Decl) bool { return x.Name == d.Name })
	out.Decls[i].Body = wrapped
	out.Decls[i].Effect = domains.UnionRow(memo.Effect, table.Effect)
	// The wrapper no longer recurses: its termination needs no measure.
	out.Decls[i].Metric, out.Decls[i].DecreaseProof = nil, nil
	out.Decls = append(out.Decls, gen...)
	out.Decls = append(out.Decls, memo)
	return Memoized{Decl: d.Name, Function: base, Names: keys, Span: d.Span}, nil
}
