package backend

import "hilang/internal/core"

// User laws in the e-graph: every `law` (or @[law] theorem) of the source
// program is a kernel-proved equation of integer arithmetic, which holds
// in two's-complement machine arithmetic as well (ℤ → ℤ/2⁶⁴ is a ring
// homomorphism). Each law's source pattern is
// matched against its e-class — a variable binds an e-class, consistently
// across occurrences; an operation matches any member node with that
// opcode (both operand orders for commutative opcodes) — and the
// instantiated target is unioned into the class. Laws run as rules of
// the e-graph's saturation (aegraph.go). Laws are oriented left
// to right (running both directions lets a law like 2x = x + x regrow
// its own left side without bound); the e-graph keeps both sides and
// extraction chooses the cheaper. Matching is
// e-matching restricted to the class members present (de Moura &
// Bjørner, "Efficient E-matching for SMT Solvers", CADE 2007), bounded by
// the e-graph's iteration limit and node budget.

type lawPattern struct {
	op      Opcode
	isVar   bool
	isConst bool
	name    string
	value   uint64
	kids    [2]*lawPattern
}

type egLaw struct {
	name     string
	from, to *lawPattern
}

func compileLawExpr(e *core.LawExpr) *lawPattern {
	switch e.Op {
	case "var":
		return &lawPattern{isVar: true, name: e.Name}
	case "const":
		return &lawPattern{isConst: true, value: uint64(e.Value)}
	}
	op := map[string]Opcode{"+": OpAdd, "-": OpSub, "*": OpMul}[e.Op]
	return &lawPattern{op: op, kids: [2]*lawPattern{compileLawExpr(e.Args[0]), compileLawExpr(e.Args[1])}}
}

func compileLaws(laws []core.Law) []egLaw {
	var out []egLaw
	for _, l := range laws {
		lhs, rhs := compileLawExpr(l.LHS), compileLawExpr(l.RHS)
		out = append(out, egLaw{l.Name, lhs, rhs})
	}
	return out
}

// match binds p's variables so that p denotes class c.
func (g *egraph) match(p *lawPattern, c int32, binds map[string]int32) bool {
	c = g.find(c)
	switch {
	case p.isVar:
		if b, ok := binds[p.name]; ok {
			return g.find(b) == c
		}
		binds[p.name] = c
		return true
	case p.isConst:
		v, ok := g.constOf(c)
		return ok && v == p.value
	}
	found := false
	g.members(c, func(m int32) bool {
		n := g.nodes[m]
		if n.kind != egOp || n.op != p.op || n.arity() != 2 {
			return true
		}
		orders := [][2]int32{{n.kids[0], n.kids[1]}}
		if isCommutative(p.op) {
			orders = append(orders, [2]int32{n.kids[1], n.kids[0]})
		}
		for _, o := range orders {
			trial := make(map[string]int32, len(binds))
			for k, v := range binds {
				trial[k] = v
			}
			if g.match(p.kids[0], o[0], trial) && g.match(p.kids[1], o[1], trial) {
				for k, v := range trial {
					binds[k] = v
				}
				found = true
				return false
			}
		}
		return true
	})
	return found
}

// instantiate builds p under binds.
func (g *egraph) instantiate(p *lawPattern, binds map[string]int32) int32 {
	switch {
	case p.isVar:
		return binds[p.name]
	case p.isConst:
		return g.konst(p.value)
	}
	return g.op(p.op, g.instantiate(p.kids[0], binds), g.instantiate(p.kids[1], binds))
}

func (g *egraph) applyLaws(id int32) {
	for _, l := range g.laws {
		if len(g.nodes) >= egNodeBudget {
			return
		}
		binds := map[string]int32{}
		if g.match(l.from, id, binds) {
			g.lawUnion(l, id, g.instantiate(l.to, binds))
		}
	}
}
