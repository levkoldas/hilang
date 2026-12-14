package synth

import (
	"fmt"
	"strconv"
	"strings"
)

// holeRange bounds the values a sketch hole takes.
const holeLo, holeHi = -16, 16

// SolveHoles fills the sketch's holes by counterexample-guided inductive
// synthesis (hole-constraint-solve): hole values are searched against a
// working set of examples that starts with the first; a solution failing
// another example adds it as a counterexample, until a solution meets
// every example. It returns the filled sketch and the hole values.
func (p Problem) SolveHoles(sketch *Expr) (*Expr, []int64, error) {
	spec := p.Spec()
	if len(spec) == 0 {
		return nil, nil, fmt.Errorf("synth: %s: no examples constrain the sketch", p.Decl.Name)
	}
	n := sketch.Holes()
	work := []Example{spec[0]}
	vals := make([]int64, n)
	var search func(i int) bool
	search = func(i int) bool {
		if i == n {
			for _, ex := range work {
				if got, ok := sketch.Eval(ex.In, vals); !ok || got != ex.Out {
					return false
				}
			}
			return true
		}
		for v := int64(holeLo); v <= holeHi; v++ {
			vals[i] = v
			if search(i + 1) {
				return true
			}
		}
		return false
	}
	for {
		if !search(0) {
			return nil, nil, fmt.Errorf("synth: %s: no hole values in [%d, %d] meet the examples", p.Decl.Name, holeLo, holeHi)
		}
		filled := sketch.Fill(vals)
		cex := Counterexample(filled, spec)
		if cex == nil {
			return filled, append([]int64(nil), vals...), nil
		}
		work = append(work, *cex)
	}
}

// Enumerate synthesizes the smallest term over the grammar (and the given
// components) meeting every example by bottom-up enumeration with
// observational-equivalence pruning (Udupa et al., TRANSIT, PLDI 2013;
// Albarghouthi et al., ESCHER, CAV 2013): terms are built by size, and a
// term whose outputs on the examples equal an earlier term's is discarded.
// Conditionals let it succeed from examples that do not trace every
// recursive case (live-bidir-synth).
func (p Problem) Enumerate(maxSize int, comps []Component) (*Expr, error) {
	spec := p.Spec()
	if len(spec) == 0 {
		return nil, fmt.Errorf("synth: %s: no examples", p.Decl.Name)
	}
	type term struct {
		e   *Expr
		vec []int64
	}
	key := func(v []int64) string {
		var b strings.Builder
		for _, x := range v {
			b.WriteString(strconv.FormatInt(x, 10))
			b.WriteByte(',')
		}
		return b.String()
	}
	want := make([]int64, len(spec))
	for i, ex := range spec {
		want[i] = ex.Out
	}
	target := key(want)
	seen := map[string]bool{}
	bySize := make([][]term, maxSize+1)
	add := func(size int, e *Expr) *Expr {
		vec := make([]int64, len(spec))
		for i, ex := range spec {
			v, ok := e.Eval(ex.In, nil)
			if !ok {
				return nil
			}
			vec[i] = v
		}
		k := key(vec)
		if seen[k] {
			return nil
		}
		seen[k] = true
		bySize[size] = append(bySize[size], term{e, vec})
		if k == target {
			return e
		}
		return nil
	}
	for i := range p.Arity {
		if r := add(1, &Expr{Op: OpVar, N: int64(i)}); r != nil {
			return r, nil
		}
	}
	for _, c := range p.Grammar.Consts {
		if r := add(1, &Expr{Op: OpLit, N: c}); r != nil {
			return r, nil
		}
	}
	var bins []Op
	for _, b := range []struct {
		on bool
		op Op
	}{{p.Grammar.Add, OpAdd}, {p.Grammar.Sub, OpSub}, {p.Grammar.Mul, OpMul}} {
		if b.on {
			bins = append(bins, b.op)
		}
	}
	for size := 2; size <= maxSize; size++ {
		for _, c := range comps {
			switch c.Arity {
			case 1:
				for _, a := range bySize[size-1] {
					if r := add(size, &Expr{Op: OpCall, Fn: c.Name, Args: []*Expr{a.e}}); r != nil {
						return r, nil
					}
				}
			case 2:
				for ls := 1; ls <= size-2; ls++ {
					for _, a := range bySize[ls] {
						for _, b := range bySize[size-1-ls] {
							if r := add(size, &Expr{Op: OpCall, Fn: c.Name, Args: []*Expr{a.e, b.e}}); r != nil {
								return r, nil
							}
						}
					}
				}
			}
		}
		for _, op := range bins {
			for ls := 1; ls <= size-2; ls++ {
				for _, a := range bySize[ls] {
					for _, b := range bySize[size-1-ls] {
						if r := add(size, &Expr{Op: op, Args: []*Expr{a.e, b.e}}); r != nil {
							return r, nil
						}
					}
				}
			}
		}
		if !p.Grammar.Ite {
			continue
		}
		for s0 := 1; s0 <= size-4; s0++ {
			for s1 := 1; s0+s1 <= size-3; s1++ {
				for s2 := 1; s0+s1+s2 <= size-2; s2++ {
					s3 := size - 1 - s0 - s1 - s2
					for _, a := range bySize[s0] {
						for _, b := range bySize[s1] {
							for _, c := range bySize[s2] {
								for _, d := range bySize[s3] {
									if r := add(size, &Expr{Op: OpIte, Args: []*Expr{a.e, b.e, c.e, d.e}}); r != nil {
										return r, nil
									}
								}
							}
						}
					}
				}
			}
		}
	}
	return nil, fmt.Errorf("synth: %s: no term of size ≤ %d meets the examples", p.Decl.Name, maxSize)
}

// MaxSize bounds enumerated terms.
const MaxSize = 9

// Kind is how a problem is synthesized: from its sketch, from library
// components, or by enumeration over its grammar.
type Kind uint8

const (
	BySketch Kind = iota
	ByComponents
	ByEnumeration
)

// Kind classifies the problem: a sketch is filled; a grammar without
// conditionals and without examples the arithmetic productions meet is
// composed from library components; anything else is enumerated.
func (p Problem) Kind() Kind {
	if p.Sketch != nil {
		return BySketch
	}
	if _, err := p.Enumerate(MaxSize, nil); err != nil {
		return ByComponents
	}
	return ByEnumeration
}

// Synthesize produces the problem's body by its kind.
func (p Problem) Synthesize() (*Expr, error) {
	switch p.Kind() {
	case BySketch:
		e, _, err := p.SolveHoles(p.Sketch)
		return e, err
	case ByComponents:
		return p.Enumerate(MaxSize, Components)
	}
	return p.Enumerate(MaxSize, nil)
}

// Repair is the bounded counterexample-guided repair of a failing
// candidate (hirepair): each round takes the counterexample the candidate
// fails, and repairs replace one literal by a hole solved by CEGIS or one
// operator by another production, the smallest change first; the repaired
// term must meet every example. It returns the repair and the
// counterexamples fed back.
func (p Problem) Repair(c *Expr, rounds int) (*Expr, []Example, error) {
	spec := p.Spec()
	var fed []Example
	cur := c
	for range rounds {
		cex := Counterexample(cur, spec)
		if cex == nil {
			return cur, fed, nil
		}
		fed = append(fed, *cex)
		next := p.repairOnce(cur)
		if next == nil {
			break
		}
		cur = next
	}
	if Counterexample(cur, spec) == nil {
		return cur, fed, nil
	}
	return nil, fed, fmt.Errorf("synth: %s: no repair of %s within %d rounds", p.Decl.Name, c, rounds)
}

// repairOnce tries the single-site repairs of e: a literal or a variable
// turned into a solved hole, then an operator swapped for another the
// grammar produces.
func (p Problem) repairOnce(e *Expr) *Expr {
	sites := 0
	var count func(e *Expr)
	count = func(e *Expr) {
		sites++
		for _, a := range e.Args {
			count(a)
		}
	}
	count(e)
	for k := range sites {
		if sk := replaceAt(e, k, func(n *Expr) *Expr {
			if n.Op == OpLit || n.Op == OpVar {
				return &Expr{Op: OpHole, N: 0}
			}
			return nil
		}); sk != nil {
			if r, _, err := p.SolveHoles(sk); err == nil {
				return r
			}
		}
	}
	for k := range sites {
		for _, op := range []Op{OpAdd, OpSub, OpMul} {
			if r := replaceAt(e, k, func(n *Expr) *Expr {
				if n.Op != OpAdd && n.Op != OpSub && n.Op != OpMul || n.Op == op {
					return nil
				}
				return &Expr{Op: op, Args: n.Args}
			}); r != nil && Counterexample(r, p.Spec()) == nil {
				return r
			}
		}
	}
	return nil
}

// replaceAt replaces the k-th node (preorder) by f(node), or returns nil
// when f declines.
func replaceAt(e *Expr, k int, f func(*Expr) *Expr) *Expr {
	i := 0
	var walk func(e *Expr) (*Expr, bool)
	walk = func(e *Expr) (*Expr, bool) {
		if i == k {
			i++
			r := f(e)
			return r, r != nil
		}
		i++
		for j, a := range e.Args {
			r, ok := walk(a)
			if ok {
				c := *e
				c.Args = append([]*Expr(nil), e.Args...)
				c.Args[j] = r
				return &c, true
			}
		}
		return nil, false
	}
	r, ok := walk(e)
	if !ok {
		return nil
	}
	return r
}
