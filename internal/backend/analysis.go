package backend

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
)

// Machine-level checks and reports run on the optimized SSA:
//
//   - ct-restrict: in a constant_time function no branch condition, memory
//     address or variable-latency operation (division, remainder) may
//     depend on a secret parameter, and a secret may only be passed to a
//     callee that is itself constant time in that parameter.
//   - flow-check-ir: a parameter a flow contract keeps out of the result
//     reaches neither the returned value nor a branch (implicit flow);
//     re-run after every optimization round.
//   - no-alloc-verify: a no_alloc function and everything it calls
//     contain no allocation.
//   - grade-propagate / wcet-report: per-function worst-case cost in
//     instructions and in latency-weighted cycles over the longest acyclic
//     path, callees included; loops and recursion make the bound ω.
//   - size-budget: functions with @[size(n)] encode in at most n bytes.

// taint computes the registers that depend on the given parameters.
func taint(fn *Function, params []int) map[int]bool {
	src := map[uint64]bool{}
	for _, p := range params {
		src[uint64(p)] = true
	}
	tainted := map[int]bool{}
	for changed := true; changed; {
		changed = false
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				if inst.Dst.Kind != VReg || tainted[inst.Dst.ID] {
					continue
				}
				hit := inst.Op == OpLoadParam && inst.B.Kind == Immediate && src[inst.B.Imm]
				forEachUse(inst, func(v *Value) {
					if v.Kind == VReg && tainted[v.ID] {
						hit = true
					}
				})
				if hit {
					tainted[inst.Dst.ID] = true
					changed = true
				}
			}
		}
	}
	return tainted
}

func isTainted(t map[int]bool, v Value) bool { return v.Kind == VReg && t[v.ID] }

// verifyConstantTime enforces ct-restrict on every constant_time function
// and reports how many it verified.
func verifyConstantTime(m *Module) (int, error) {
	byName := map[string]*Function{}
	for i := range m.Functions {
		byName[m.Functions[i].Name] = &m.Functions[i]
	}
	verified := 0
	for i := range m.Functions {
		fn := &m.Functions[i]
		if len(fn.Facts.Secret) == 0 {
			continue
		}
		verified++
		t := taint(fn, fn.Facts.Secret)
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			if b.Term.Kind == TermIf && (isTainted(t, b.Term.A) || isTainted(t, b.Term.B)) {
				return 0, fmt.Errorf("backend: %s/%s: branch on a secret (not convertible to a select)", fn.Name, b.Label)
			}
			for ii := range b.Insts {
				inst := &b.Insts[ii]
				switch inst.Op {
				case OpDiv, OpMod:
					if isTainted(t, inst.A) || isTainted(t, inst.B) {
						return 0, fmt.Errorf("backend: %s/%s: %s of a secret has data-dependent latency", fn.Name, b.Label, inst.Op)
					}
				case OpLoad, OpStore, OpMMIORead, OpMMIOWrite:
					if isTainted(t, inst.A) || isTainted(t, inst.B) {
						return 0, fmt.Errorf("backend: %s/%s: memory address depends on a secret", fn.Name, b.Label)
					}
				case OpCallIndirect:
					// The callee is unknown, so not constant time in
					// anything; which one runs must not depend on a secret.
					if isTainted(t, inst.A) || slices.ContainsFunc(inst.Args, func(v Value) bool { return isTainted(t, v) }) {
						return 0, fmt.Errorf("backend: %s/%s: secret reaches an indirect call", fn.Name, b.Label)
					}
				case OpAlloc:
					if isTainted(t, inst.A) {
						return 0, fmt.Errorf("backend: %s/%s: allocation size depends on a secret", fn.Name, b.Label)
					}
				case OpCall:
					for k, arg := range inst.Args {
						if !isTainted(t, arg) {
							continue
						}
						callee := byName[inst.Target]
						ok := false
						if callee != nil {
							for _, s := range callee.Facts.Secret {
								ok = ok || s == k
							}
						}
						if !ok {
							return 0, fmt.Errorf("backend: %s/%s: secret passed to %s, which is not constant time in it", fn.Name, b.Label, inst.Target)
						}
					}
				}
			}
		}
	}
	return verified, nil
}

// verifyFlow is flow-check-ir for one function.
func verifyFlow(fn *Function) error {
	if len(fn.Facts.FlowSecret) == 0 {
		return nil
	}
	t := taint(fn, fn.Facts.FlowSecret)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		switch b.Term.Kind {
		case TermReturn, TermExit:
			if isTainted(t, b.Term.Value) {
				return fmt.Errorf("backend: %s/%s: flow violation: the result depends on a secret after optimization", fn.Name, b.Label)
			}
		case TermIf:
			if isTainted(t, b.Term.A) || isTainted(t, b.Term.B) {
				return fmt.Errorf("backend: %s/%s: flow violation: branch on a secret (implicit flow)", fn.Name, b.Label)
			}
		}
	}
	return nil
}

// verifyNoAlloc checks no_alloc functions and their callees and reports how
// many it verified.
func verifyNoAlloc(m *Module) (int, error) {
	byName := map[string]*Function{}
	for i := range m.Functions {
		byName[m.Functions[i].Name] = &m.Functions[i]
	}
	var visit func(fn *Function, seen map[string]bool, root string) error
	visit = func(fn *Function, seen map[string]bool, root string) error {
		if seen[fn.Name] {
			return nil
		}
		seen[fn.Name] = true
		for bi := range fn.Blocks {
			for _, inst := range fn.Blocks[bi].Insts {
				switch inst.Op {
				case OpAlloc:
					return fmt.Errorf("backend: %s is declared no_alloc but %s allocates", root, fn.Name)
				case OpCall:
					if callee := byName[inst.Target]; callee != nil {
						if err := visit(callee, seen, root); err != nil {
							return err
						}
					}
				case OpCallIndirect:
					// The callee's declared row is all that is known.
					if allocates, anything := indirectWrites(&inst); allocates || anything {
						return fmt.Errorf("backend: %s is declared no_alloc but %s calls a closure that may allocate (%s)", root, fn.Name, inst.Target)
					}
				}
			}
		}
		return nil
	}
	verified := 0
	for i := range m.Functions {
		if m.Functions[i].Facts.NoAlloc {
			if err := visit(&m.Functions[i], map[string]bool{}, m.Functions[i].Name); err != nil {
				return 0, err
			}
			verified++
		}
	}
	return verified, nil
}

// costBound is a worst-case bound; unbounded is ω.
type costBound struct {
	insts, cycles int
	unbounded     bool
}

func (c costBound) String() string {
	if c.unbounded {
		return "ω"
	}
	return strconv.Itoa(c.insts)
}

// gradeCosts computes each function's worst-case cost: the longest path
// through its CFG with each call adding its callee's bound. A loop whose
// trip count the induction-variable analysis proves constant costs its
// trip count times its longest iteration (loops are collapsed innermost
// first, so nests multiply — the tree-based WCET calculation of Puschner
// and Schedl, "Computing Maximum Task Execution Times — A Graph-Based
// Approach", Real-Time Systems 13(1), 1997). Any other loop, and recursion,
// is ω.
func gradeCosts(m *Module) map[string]costBound {
	byName := map[string]*Function{}
	for i := range m.Functions {
		byName[m.Functions[i].Name] = &m.Functions[i]
	}
	memo := map[string]costBound{}
	active := map[string]bool{}
	var cost func(name string) costBound
	cost = func(name string) costBound {
		if c, ok := memo[name]; ok {
			return c
		}
		fn := byName[name]
		if fn == nil || active[name] {
			return costBound{unbounded: true}
		}
		active[name] = true
		defer delete(active, name)
		blockCost := func(bi int) costBound {
			here := costBound{insts: 1, cycles: 1} // the terminator
			for _, inst := range fn.Blocks[bi].Insts {
				here.insts++
				here.cycles += opCost(inst.Op)
				if isCall(inst.Op) || inst.Op == OpSpawn {
					// A spawned thread's work bounds the join's wait.
					here = here.plus(cost(inst.Target))
				}
			}
			return here
		}
		walk := uint64(0)
		if name == m.Entry && argumentStringsBounded(m.Target) {
			walk = maxArgumentBytes
		}
		memo[name] = functionCost(fn, blockCost, walk)
		return memo[name]
	}
	out := map[string]costBound{}
	for i := range m.Functions {
		out[gradeName(m, &m.Functions[i])] = cost(m.Functions[i].Name)
	}
	return out
}

// gradeName names a function's grade by the declaration it compiles (a
// worker by its source name), the entry wrapper as its entry's name
// with "$entry", and generated functions by their own names.
func gradeName(m *Module, fn *Function) string {
	switch {
	case fn.Name == m.Entry:
		return fn.Name + "$entry"
	case fn.src.name != "":
		return fn.src.name
	}
	return fn.Name
}

func (c costBound) plus(o costBound) costBound {
	return costBound{insts: c.insts + o.insts, cycles: c.cycles + o.cycles, unbounded: c.unbounded || o.unbounded}
}

// max bounds both: each component is the larger one.
func (c costBound) max(o costBound) costBound {
	return costBound{insts: max(c.insts, o.insts), cycles: max(c.cycles, o.cycles), unbounded: c.unbounded || o.unbounded}
}

// wcetMaxTrip caps trip counts: beyond it a bound is meaningless and the
// loop is ω.
const wcetMaxTrip = 1 << 32

func (c costBound) times(n uint64) costBound {
	if c.unbounded || n > wcetMaxTrip {
		return costBound{unbounded: true}
	}
	return costBound{insts: c.insts * int(n), cycles: c.cycles * int(n)}
}

// maxArgumentBytes bounds the bytes of one command-line argument string,
// its NUL included: Linux's MAX_ARG_STRLEN (32 pages), which execve
// enforces.
const maxArgumentBytes = 32 * 4096

// argumentStringsBounded reports whether the entry's argument strings
// come from a kernel that bounds their length (maxArgumentBytes).
func argumentStringsBounded(t Target) bool {
	return t == X86_64 || t == AArch64 || t == RISCV64
}

// argumentWalk reports whether loop l walks a command-line argument
// string to its NUL: its header tests the byte p[k] and leaves when it
// is 0, k is a header phi starting at a nonnegative value and stepping
// by 1, and p is a word of the argument block (OpArgv). Every argument
// string ends within maxArgumentBytes, so the loop runs at most that
// many iterations (other exits only leave sooner).
func argumentWalk(fn *Function, c *cfgInfo, l int) bool {
	loop := &c.loops[l]
	if len(loop.latches) != 1 {
		return false
	}
	defs := map[int]*Inst{}
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			if inst := &fn.Blocks[bi].Insts[ii]; inst.Dst.Kind == VReg {
				defs[inst.Dst.ID] = inst
			}
		}
	}
	def := func(v Value) *Inst {
		if v.Kind != VReg {
			return nil
		}
		return defs[v.ID]
	}
	h := &fn.Blocks[loop.header]
	t := h.Term
	if t.Kind != TermIf {
		return false
	}
	exitOnZero := ""
	switch {
	case t.Cmp == CondNZ, t.Cmp == CondNe && t.B == immediate(0):
		exitOnZero = t.Else
	case t.Cmp == CondEq && t.B == immediate(0):
		exitOnZero = t.Then
	default:
		return false
	}
	if x, ok := c.index[exitOnZero]; !ok || loop.body.has(x) {
		return false
	}
	load := def(t.A)
	if load == nil || load.Op != OpLoadByte || !slices.ContainsFunc(h.Insts, func(i Inst) bool { return i.Dst == load.Dst }) {
		return false
	}
	// p: an argument word, defined before the loop.
	p := def(load.A)
	if p == nil || p.Op != OpLoad || p.B.Kind != Immediate || p.B.Imm < 1 {
		return false
	}
	if block := def(p.A); block == nil || block.Op != OpArgv {
		return false
	}
	for bi := range fn.Blocks {
		if loop.body.has(bi) && slices.ContainsFunc(fn.Blocks[bi].Insts, func(i Inst) bool { return i.Dst == p.Dst }) {
			return false
		}
	}
	// k: a header phi from a nonnegative start, stepping by 1.
	k := def(load.B)
	if k == nil || k.Op != OpPhi || len(k.Phi) != 2 {
		return false
	}
	latch := fn.Blocks[loop.latches[0]].Label
	for _, a := range k.Phi {
		if a.Pred == latch {
			step := def(a.Value)
			if step == nil || step.Op != OpAdd || !(step.A == k.Dst && step.B == immediate(1) || step.B == k.Dst && step.A == immediate(1)) {
				return false
			}
			continue
		}
		switch start := def(a.Value); {
		case a.Value.Kind == Immediate && int64(a.Value.Imm) >= 0:
		case start != nil && isSetOp(start.Op):
		default:
			return false
		}
	}
	return true
}

// functionCost is the longest path from entry to an exit with every loop
// collapsed into a node costing its whole execution. walk, when not 0,
// bounds the trips of a loop walking a command-line argument
// (argumentWalk).
func functionCost(fn *Function, blockCost func(int) costBound, walk uint64) costBound {
	c := analyzeCFG(fn)
	n := len(fn.Blocks)
	// node[b] is the block standing for b: the header of the outermost
	// loop already collapsed around b, or b itself.
	node := make([]int, n)
	for b := range node {
		node[b] = b
	}
	own := make([]costBound, n)
	for b := range fn.Blocks {
		if c.reachable(b) {
			own[b] = blockCost(b)
		}
	}
	// longest computes the longest paths from start over the blocks in
	// region (collapsed nodes only), ignoring edges into start (back
	// edges), and returns them per node.
	longest := func(start int, region func(int) bool) (map[int]costBound, bool) {
		indeg := map[int]int{}
		succs := map[int][]int{}
		var nodes []int
		seen := map[int]bool{}
		for b := range fn.Blocks {
			if !c.reachable(b) || !region(b) {
				continue
			}
			u := node[b]
			if !seen[u] {
				seen[u] = true
				nodes = append(nodes, u)
			}
			for _, s := range c.succ[b] {
				if !region(s) {
					continue
				}
				v := node[s]
				if v == u || v == start {
					continue
				}
				succs[u] = append(succs[u], v)
				indeg[v]++
			}
		}
		best := map[int]costBound{start: own[start]}
		queue := []int{start}
		visited := 0
		for len(queue) > 0 {
			u := queue[0]
			queue = queue[1:]
			visited++
			for _, v := range succs[u] {
				cand := best[u].plus(own[v])
				if cur, ok := best[v]; !ok {
					best[v] = cand
				} else {
					best[v] = cur.max(cand)
				}
				if indeg[v]--; indeg[v] == 0 {
					queue = append(queue, v)
				}
			}
		}
		// Every node reachable from start must have been ordered; a
		// remaining cycle is an irreducible region.
		for _, u := range nodes {
			if _, ok := best[u]; ok && indeg[u] > 0 {
				return nil, false
			}
		}
		return best, true
	}
	// Collapse loops innermost first (c.loops lists parents first).
	for l := len(c.loops) - 1; l >= 0; l-- {
		loop := &c.loops[l]
		var trips uint64
		ok := false
		if s := (&loopShape{}); s.build(fn, c, l) {
			if tc, found := s.trip(fn); found {
				trips, ok = s.constantTrip(fn, tc)
			}
		}
		if !ok && walk > 0 && argumentWalk(fn, c, l) {
			trips, ok = walk, true
		}
		if !ok || len(loop.latches) != 1 {
			return costBound{unbounded: true}
		}
		inLoop := func(b int) bool { return loop.body.has(b) }
		paths, ok := longest(loop.header, inLoop)
		if !ok {
			return costBound{unbounded: true}
		}
		iteration := paths[node[loop.latches[0]]]
		total := iteration.times(trips).plus(own[loop.header]) // the final, exiting test
		for b := range fn.Blocks {
			if inLoop(b) {
				node[b] = loop.header
			}
		}
		own[loop.header] = total
	}
	paths, ok := longest(c.rpo[0], func(int) bool { return true })
	if !ok {
		return costBound{unbounded: true}
	}
	result := costBound{}
	for b := range fn.Blocks {
		if !c.reachable(b) {
			continue
		}
		switch fn.Blocks[b].Term.Kind {
		case TermReturn, TermExit:
			if p, ok := paths[node[b]]; ok {
				result = result.max(p)
			}
		}
	}
	return result
}

// gradeReport renders the per-function bounds deterministically: of the
// module's functions, and of the user functions inlined away (rep).
func gradeReport(m *Module, rep *Report) (map[string]string, map[string]string) {
	costs := gradeCosts(m)
	for name, c := range rep.removedCosts {
		if _, ok := costs[name]; !ok {
			costs[name] = c
		}
	}
	grades, wcet := map[string]string{}, map[string]string{}
	names := make([]string, 0, len(costs))
	for n := range costs {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		c := costs[n]
		grades[n] = c.String()
		if c.unbounded {
			wcet[n] = "ω"
		} else {
			wcet[n] = strconv.Itoa(c.cycles)
		}
	}
	return grades, wcet
}

// encodedSizes encodes each function on its own to measure its bytes.
func encodedSizes(m *Module) (map[string]int, error) {
	out := map[string]int{}
	env := m.env()
	for i := range m.Functions {
		fn := m.Functions[i]
		entry := fn.Name == m.Entry
		var n int
		switch m.Target {
		case X86_64, "":
			code, err := encodeX86Function(&fn, entry, env)
			if err != nil {
				return nil, err
			}
			n = len(code.code)
		case AArch64:
			code, err := encodeArm64Function(fn, entry, env)
			if err != nil {
				return nil, err
			}
			n = 4 * len(code.code)
		case RISCV64:
			code, err := encodeRiscv64Function(fn, entry, env)
			if err != nil {
				return nil, err
			}
			n = 4 * len(code.code)
		default:
			continue
		}
		out[fn.Name] = n
	}
	return out, nil
}

// verifySizeBudgets rejects functions encoded beyond their @[size(n)].
func verifySizeBudgets(m *Module) error {
	any := false
	for i := range m.Functions {
		any = any || m.Functions[i].Facts.SizeBudget > 0
	}
	if !any {
		return nil
	}
	sizes, err := encodedSizes(m)
	if err != nil {
		return err
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		if b := fn.Facts.SizeBudget; b > 0 && sizes[fn.Name] > b {
			return fmt.Errorf("backend: %s encodes in %d bytes, over its size budget of %d", fn.Name, sizes[fn.Name], b)
		}
	}
	return nil
}
