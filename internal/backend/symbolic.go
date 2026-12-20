package backend

import (
	"hilang/internal/bv"
	"hilang/internal/hash"
)

// symbolicPair is the cached symbolicOutcome of one function text.
type symbolicPair struct {
	kind, value *bv.Expr
	ok          bool
}

// symbolicOf is symbolicOutcome through rep's per-report cache, keyed by
// the function's canonical text hash h.
func (rep *Report) symbolicOf(fn *Function, h hash.Hash) symbolicPair {
	if p, ok := rep.symbolic[h]; ok {
		return p
	}
	var p symbolicPair
	p.kind, p.value, p.ok = symbolicOutcome(fn)
	if rep.symbolic == nil {
		rep.symbolic = map[hash.Hash]symbolicPair{}
	}
	rep.symbolic[h] = p
	return p
}

// symbolicOutcome encodes fn as (kind, value) bit-vector expressions over its
// parameters (Var(i) = parameter i): gated SSA over the acyclic CFG, phis as
// Select chains over incoming edge conditions, kind 0 = return, 1 = exit.
// ok is false when fn has a loop or an instruction outside the pure integer
// subset (calls, memory, system calls, atomics, spawn/join, fences, vectors,
// regions, argv, floats, Div, Mod, profile base). A checked operation is
// an exit with overflowExitCode where it overflows.
func symbolicOutcome(fn *Function) (kind, value *bv.Expr, ok bool) {
	return symbolicCall(fn, nil, nil, 0)
}

// symbolicCallDepth bounds the nesting of calls symbolicInlined expands.
const symbolicCallDepth = 4

// symbolicInlined is symbolicOutcome with every call to a function of m
// expanded into the callee's outcome on the call's arguments: an exit of
// the callee exits, a return is the call's value. It proves inlining.
func symbolicInlined(fn *Function, m *Module) symbolicPair {
	callees := make(map[string]*Function, len(m.Functions))
	for i := range m.Functions {
		callees[m.Functions[i].Name] = &m.Functions[i]
	}
	var p symbolicPair
	p.kind, p.value, p.ok = symbolicCall(fn, nil, callees, 0)
	return p
}

// symbolicCall is the outcome of fn with parameters params (nil: the
// variables), expanding calls to callees up to symbolicCallDepth.
func symbolicCall(fn *Function, params []*bv.Expr, callees map[string]*Function, depth int) (kind, value *bv.Expr, ok bool) {
	if len(fn.Blocks) == 0 {
		return nil, nil, false
	}
	cfg := analyzeCFG(fn)
	if len(cfg.loops) > 0 {
		return nil, nil, false
	}
	regs := map[int]*bv.Expr{}
	reach := make([]*bv.Expr, len(fn.Blocks))
	// edge[p][s] is the condition of control passing from p to s.
	edge := make([]map[int]*bv.Expr, len(fn.Blocks))
	zero := bv.Const(0)
	get := func(v Value) (*bv.Expr, bool) {
		switch v.Kind {
		case Immediate:
			return bv.Const(v.Imm), true
		case NoValue:
			return zero, true
		case VReg:
			e, ok := regs[v.ID]
			return e, ok
		}
		return nil, false
	}
	or := func(a, b *bv.Expr) *bv.Expr {
		if a == nil {
			return b
		}
		return bv.Bin("or", a, b)
	}
	cond := func(c Cond, a, b Value) (*bv.Expr, bool) {
		x, ok := get(a)
		if !ok {
			return nil, false
		}
		if c == CondNZ {
			return bv.Set("ne", x, zero), true
		}
		y, ok := get(b)
		if !ok {
			return nil, false
		}
		switch c {
		case CondTestZ:
			return bv.Set("eq", bv.Bin("and", x, y), zero), true
		case CondTestNZ:
			return bv.Set("ne", bv.Bin("and", x, y), zero), true
		}
		return bv.Set(c.String(), x, y), true
	}
	type exit struct {
		reach *bv.Expr
		kind  uint64
		value *bv.Expr
	}
	var exits []exit
	for _, bi := range cfg.rpo {
		b := &fn.Blocks[bi]
		if bi == 0 {
			reach[bi] = bv.Const(1)
		}
		if reach[bi] == nil {
			return nil, nil, false
		}
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Op == OpPrefetch {
				continue // a hint: no value
			}
			if _, dup := regs[inst.Dst.ID]; dup || inst.Dst.Kind != VReg {
				return nil, nil, false
			}
			var r *bv.Expr
			ok = true
			switch inst.Op {
			case OpPhi:
				for k := len(inst.Phi) - 1; k >= 0; k-- {
					pi, known := cfg.index[inst.Phi[k].Pred]
					if !known || cfg.order[pi] < 0 {
						continue
					}
					c := edge[pi][bi]
					v, ok := get(inst.Phi[k].Value)
					if c == nil || !ok {
						return nil, nil, false
					}
					if r == nil {
						r = v
					} else {
						r = bv.Select(c, v, r)
					}
				}
			case OpMov:
				r, ok = get(inst.A)
			case OpLoadParam:
				r = zero
				switch {
				case inst.B.Imm >= uint64(len(fn.Params)):
				case params == nil:
					r = bv.Var(int(inst.B.Imm))
				case inst.B.Imm < uint64(len(params)):
					r = params[inst.B.Imm]
				}
				ok = true
			case OpCall:
				callee := callees[inst.Target]
				if callee == nil || depth >= symbolicCallDepth {
					return nil, nil, false
				}
				args := make([]*bv.Expr, len(inst.Args))
				for i, v := range inst.Args {
					if args[i], ok = get(v); !ok {
						return nil, nil, false
					}
				}
				k, v, okCall := symbolicCall(callee, args, callees, depth+1)
				if !okCall {
					return nil, nil, false
				}
				// k is 1 where the callee exits the program, 0 where it
				// returns v.
				exits = append(exits, exit{bv.Bin("and", reach[bi], k), 1, v})
				reach[bi] = bv.Bin("and", reach[bi], bv.Bin("xor", k, bv.Const(1)))
				r = v
			case OpAdd, OpSub, OpMul, OpAnd, OpOr, OpXor, OpMulHi, OpUMulHi, OpAndNot,
				OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
				a, okA := get(inst.A)
				c, okB := get(inst.B)
				if ok = okA && okB; !ok {
					break
				}
				switch {
				case inst.Op == OpMulHi:
					r = bv.MulHi(a, c)
				case inst.Op == OpUMulHi:
					r = bv.UMulHi(a, c)
				case inst.Op == OpAndNot:
					r = bv.Bin("and", a, bv.Not(c))
				case isSetOp(inst.Op):
					cc, _ := CondOf(inst.Op)
					r = bv.Set(cc.String(), a, c)
				default:
					r = bv.Bin(inst.Op.String(), a, c)
				}
			case OpAddChecked, OpSubChecked, OpMulChecked:
				// The operation exits with overflowExitCode where its
				// signed result does not fit; the rest of the block runs
				// where it does.
				a, okA := get(inst.A)
				c, okB := get(inst.B)
				if ok = okA && okB; !ok {
					break
				}
				r = bv.Bin(wrapping(inst.Op).String(), a, c)
				var over *bv.Expr
				switch inst.Op {
				case OpAddChecked:
					over = bv.Bin("and", bv.Bin("xor", a, r), bv.Bin("xor", c, r))
				case OpSubChecked:
					over = bv.Bin("and", bv.Bin("xor", a, c), bv.Bin("xor", a, r))
				}
				if over != nil {
					over = bv.Set(CondLt.String(), over, zero)
				} else {
					over = bv.Set(CondNe.String(), bv.MulHi(a, c), bv.Shift("sar", r, 63))
				}
				exits = append(exits, exit{bv.Bin("and", reach[bi], over), 1, bv.Const(overflowExitCode)})
				reach[bi] = bv.Bin("and", reach[bi], bv.Bin("xor", over, bv.Const(1)))
			case OpShl, OpSar:
				if inst.B.Kind != Immediate {
					return nil, nil, false
				}
				var a *bv.Expr
				if a, ok = get(inst.A); ok {
					r = bv.Shift(inst.Op.String(), a, inst.B.Imm&63)
				}
			case OpSelect:
				var c, t, f *bv.Expr
				okT, okF := false, false
				if c, ok = cond(inst.Cmp, inst.A, inst.B); ok {
					t, okT = get(inst.C)
					f, okF = get(inst.D)
				}
				if ok = ok && okT && okF; ok {
					r = bv.Select(c, t, f)
				}
			default:
				return nil, nil, false
			}
			if !ok || r == nil {
				return nil, nil, false
			}
			regs[inst.Dst.ID] = r
		}
		t := &b.Term
		addEdge := func(label string, c *bv.Expr) bool {
			si, known := cfg.index[label]
			if !known {
				return false
			}
			if edge[bi] == nil {
				edge[bi] = map[int]*bv.Expr{}
			}
			edge[bi][si] = or(edge[bi][si], c)
			reach[si] = or(reach[si], c)
			return true
		}
		switch t.Kind {
		case TermReturn, TermExit:
			v, ok := get(t.Value)
			if !ok {
				return nil, nil, false
			}
			k := uint64(0)
			if t.Kind == TermExit {
				k = 1
			}
			exits = append(exits, exit{reach[bi], k, v})
		case TermBranch:
			if !addEdge(t.Then, reach[bi]) {
				return nil, nil, false
			}
		case TermIf:
			c, ok := cond(t.Cmp, t.A, t.B)
			if !ok {
				return nil, nil, false
			}
			if t.Then == t.Else {
				ok = addEdge(t.Then, reach[bi])
			} else {
				ok = addEdge(t.Then, bv.Bin("and", reach[bi], c)) &&
					addEdge(t.Else, bv.Bin("and", reach[bi], bv.Bin("xor", c, bv.Const(1))))
			}
			if !ok {
				return nil, nil, false
			}
		default:
			return nil, nil, false
		}
	}
	if len(exits) == 0 {
		return nil, nil, false
	}
	last := exits[len(exits)-1]
	kind, value = bv.Const(last.kind), last.value
	for k := len(exits) - 2; k >= 0; k-- {
		kind = bv.Select(exits[k].reach, bv.Const(exits[k].kind), kind)
		value = bv.Select(exits[k].reach, exits[k].value, value)
	}
	return kind, value, true
}
