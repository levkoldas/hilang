package backend

import (
	"cmp"
	"maps"
	"math/bits"
	"slices"
	"strings"

	"hilang/internal/bv"
	"hilang/internal/vg"
)

// vgBudget bounds the nodes of one value graph.
const vgBudget = 1 << 16

// worldReg is the pseudo-register threading the world through effects;
// phiReg names the value a phi merges.
const (
	worldReg = -1
	phiReg   = -2
)

// vgBuilder adds one function to a shared value graph (valueGraph).
// Values live in the context of the innermost loop of their block: a
// value of a block in loop L is a stream over L's iterations. Joins in a
// context become gamma chains over the edge conditions, loop-header joins
// mu(depth; init, next), and values leaving loop L become eta(depth;
// exitAny(L), v), where exitAny(L) is the condition of leaving L in the
// current iteration.
type vgBuilder struct {
	g      *vg.Graph
	fn     *Function
	cfg    *cfgInfo
	failed bool
	// rf is the register file of allocated code (valueGraphAllocated),
	// nil for virtual registers; callClobbers lists the registers a call
	// destroys under the target's calling convention, allocClobbers the
	// scratch registers the target's allocation sequence destroys.
	rf            *regFile
	callClobbers  []int
	allocClobbers []int

	blocks    []vgBlock
	byLabel   []int    // reachable blocks in label order
	shapes    []uint64 // memoized shape per node, 0 when not computed
	loops     []vgLoop
	patches   []vgPatch
	operands  []int32  // current slab of graph-owned operands
	constants [2]int32 // cached node IDs plus one
	none      int32
	world0    int32
	// known memoizes constantNode.
	known map[int32]vgConstant
}

// vgConstant is a node's constant value, when ok.
type vgConstant struct {
	v  uint64
	ok bool
}

type vgBlock struct {
	defs  map[int]int32 // local definitions and memoized live-ins
	preds []int
	edge  [2]int32 // conditional edge nodes, encoded as node ID plus one
	reach int32    // node ID plus one
	state uint8    // 0 new, 1 processing, 2 done
}

type vgLoop struct {
	preds []int        // predecessors of the header from outside the loop
	defs  map[int]bool // registers and world defined anywhere in the loop
	entry int32        // node ID plus one
	exit  int32        // node ID plus one, or -1 while computing it
}

// vgIncoming selects what to read at the end of each predecessor.
type vgIncoming struct {
	reg int
	phi map[int]Value // explicit operands, only for phiReg
}

// vgPatch completes a loop-header mu once its latch values can be read.
type vgPatch struct {
	mu, init int32
	loop     int
	incoming vgIncoming
}

// valueGraph adds fn to g by on-the-fly SSA construction over its
// registers (Braun et al., "Simple and Efficient Construction of SSA
// Form", CC 2013), gated: joins in acyclic regions become gamma chains
// over the edge conditions (as symbolicOutcome builds them), loop-header
// joins become mu(depth; init, next) and values leaving a loop become
// eta(depth; exitCond, v). Effectful instructions thread a world value:
// op(world, operands…) with proj 0 the result, proj 1 the next world;
// stack slots are slotload/slotstore over the world. It returns the node
// outcome(kind, value, world) combined over the exits like
// symbolicOutcome, or ok=false for an irreducible CFG or more than
// vgBudget nodes. Self calls in tail position are read as loops
// (tailCallsAsLoops).
func valueGraph(g *vg.Graph, fn *Function) (root int32, ok bool) {
	return buildValueGraph(g, tailCallsAsLoops(fn), nil, nil, nil)
}

// valueGraphAllocated is valueGraph for allocated code of target, whose
// registers are rf's colors (and, in lifted machine code, other machine
// registers and temporaries), in the machine model liftMachine shares:
// at entry every register holds its own entry value ("entry", Imm =
// register; parameters are read by OpLoadParam); a division or
// remainder is one "idiv" effect (world, dividend, divisor) yielding the
// quotient in quotColor and the remainder in remColor as proj(2+color);
// a call, system call, spawn or join leaves every register it clobbers
// (clobberMask and the calling convention's callClobbers), and an
// allocation its scratch registers, as proj(2+register) of the effect.
func valueGraphAllocated(g *vg.Graph, fn *Function, rf *regFile, target Target) (root int32, ok bool) {
	var alloc []int
	if target == X86_64 || target == "" {
		alloc = []int{x86R10, x86R11}
	}
	return buildValueGraph(g, fn, rf, callClobbers(target), alloc)
}

// callClobbers lists the registers (colors, which are the hardware
// register numbers) a call destroys: x86-64 System V rax, rcx, rdx, rsi,
// rdi and r8–r11; AAPCS64 x0–x18; RISC-V LP64 ra, t0–t6 and a0–a7.
func callClobbers(t Target) []int {
	switch t {
	case X86_64, "":
		return []int{x86RAX, x86RCX, x86RDX, x86RSI, x86RDI, x86R8, x86R9, x86R10, x86R11}
	case AArch64:
		return colorRange(armX0, 18)
	case RISCV64:
		return append(append(append([]int{riscvRA}, colorRange(riscvT0, riscvT2)...), colorRange(riscvA0, riscvA7)...), colorRange(riscvT3, riscvT6)...)
	case BPF:
		return []int{bpfR0, bpfR1, bpfR2, bpfR3, bpfR4, bpfR5}
	}
	return nil
}

func buildValueGraph(g *vg.Graph, fn *Function, rf *regFile, callClobbers, allocClobbers []int) (root int32, ok bool) {
	if len(fn.Blocks) == 0 {
		return 0, false
	}
	cfg := analyzeCFG(fn)
	for _, p := range cfg.rpo {
		for _, h := range cfg.succ[p] {
			if cfg.order[h] <= cfg.order[p] && !cfg.dominates(h, p) {
				return 0, false // irreducible
			}
		}
	}
	b := &vgBuilder{g: g, fn: fn, cfg: cfg, rf: rf, callClobbers: callClobbers, allocClobbers: allocClobbers,
		blocks: make([]vgBlock, len(fn.Blocks)), loops: make([]vgLoop, len(cfg.loops))}
	// Joins, reach and exit conditions combine blocks in label order, not
	// block or RPO order, so passes that reorder blocks or invert
	// branches (layout, SSA destruction) yield the same gamma chains.
	b.byLabel = slices.Clone(cfg.rpo)
	b.sortByLabel(b.byLabel)
	for _, bi := range cfg.rpo {
		preds := vgPredecessors(cfg, bi)
		if !slices.IsSortedFunc(preds, b.compareLabels) {
			preds = b.sortByLabel(slices.Clone(preds))
		}
		b.blocks[bi].preds = preds
	}
	for i := range cfg.loops {
		loop := &cfg.loops[i]
		for _, p := range b.blocks[loop.header].preds {
			if !loop.body.has(p) {
				b.loops[i].preds = append(b.loops[i].preds, p)
			}
		}
	}
	b.indexLoopDefinitions()
	// Exit events in the order of their conditions' shapes (ties by
	// key). An exit block outside loops is one event per path reaching
	// it through unconditional branches (exitPaths), so a shared return
	// meets the same return duplicated into its predecessors, however
	// long the chain of jumps between them.
	type event struct {
		key                      string
		cond, kind, value, world int32
	}
	var events []event
	exit := func(key string, t *Term, cond int32, from int, value, world int32) {
		kind := uint64(0)
		if t.Kind == TermExit {
			kind = 1
			if b.rf != nil {
				// An exit status is observable only in its low byte; the
				// machine passes a constant status as 32 bits.
				value = b.op("and", value, b.konst(0xff))
			}
		}
		events = append(events, event{key: key, cond: b.liftCond(cond, from, -1), kind: b.konst(kind),
			value: b.lift(value, from, -1, false), world: b.lift(world, from, -1, true)})
	}
	for _, bi := range b.byLabel {
		t := &fn.Blocks[bi].Term
		if t.Kind != TermReturn && t.Kind != TermExit {
			continue
		}
		if b.splitsExit(bi) {
			for _, path := range b.exitPaths(bi) {
				read := b.evaluatePath(path)
				value := b.konst(0)
				switch v := t.Value; v.Kind {
				case Immediate:
					value = b.konst(v.Imm)
				case VReg:
					value = read(v.ID)
				case StackSlot:
					value = b.op("slotload", read(worldReg), b.konst(uint64(v.ID)))
				}
				key, cond := fn.Blocks[path.chain[0]].Label, b.konst(1)
				if o := path.origin; o >= 0 {
					key = fn.Blocks[o].Label + "\x00" + key
					cond = b.liftCond(b.edgeCond(o, path.chain[0]), cfg.loopOf[o], -1)
				}
				exit(key, t, cond, -1, value, read(worldReg))
			}
			continue
		}
		exit(fn.Blocks[bi].Label, t, b.reach(bi), cfg.loopOf[bi], b.valueAtEnd(t.Value, bi), b.readEnd(worldReg, bi))
	}
	slices.SortStableFunc(events, func(x, y event) int {
		if c := cmp.Compare(b.shape(x.cond), b.shape(y.cond)); c != 0 {
			return c
		}
		return strings.Compare(x.key, y.key)
	})
	for len(b.patches) > 0 && !b.failed {
		p := b.patches[0]
		b.patches = b.patches[1:]
		loop := &cfg.loops[p.loop]
		next := b.join(loop.header, b.sortByLabel(slices.Clone(loop.latches)), p.loop, p.incoming)
		g.Patch(p.mu, b.packOperands([]int32{p.init, next}))
	}
	if b.failed || len(events) == 0 || len(g.Nodes) > vgBudget {
		return 0, false
	}
	// Exactly one exit event happens: each component is the choice
	// among the events, whose order carries no meaning.
	kind, value, world := events[0].kind, events[0].value, events[0].world
	if len(events) > 1 {
		ks := make([]int32, 0, 2*len(events))
		vs := make([]int32, 0, 2*len(events))
		ws := make([]int32, 0, 2*len(events))
		for _, e := range events {
			ks = append(ks, e.cond, e.kind)
			vs = append(vs, e.cond, e.value)
			ws = append(ws, e.cond, e.world)
		}
		kind, value, world = b.add("choice", 0, "", ks...), b.add("choice", 0, "", vs...), b.add("choice", 0, "w", ws...)
	}
	return b.add("outcome", 0, "", kind, value, world), len(g.Nodes) <= vgBudget
}

// indexLoopDefinitions scans each block in its innermost loop and then
// propagates write sets outward through the natural-loop nesting tree.
func (b *vgBuilder) indexLoopDefinitions() {
	var scratch [32]int
	for _, bi := range b.cfg.rpo {
		i := b.cfg.loopOf[bi]
		if i < 0 {
			continue
		}
		insts := b.fn.Blocks[bi].Insts
		if len(insts) == 0 {
			continue
		}
		loop := &b.loops[i]
		if loop.defs == nil {
			loop.defs = make(map[int]bool)
		}
		for j := range insts {
			in := &insts[j]
			effect := b.effect(in)
			if in.Dst.Kind == VReg {
				loop.defs[in.Dst.ID] = true
			}
			if in.Dst.Kind == StackSlot || effect {
				loop.defs[worldReg] = true
			}
			if b.rf != nil && effect {
				for _, r := range b.clobbers(in, scratch[:0]) {
					loop.defs[r] = true
				}
			}
		}
	}
	for i := len(b.loops) - 1; i >= 0; i-- {
		p := b.cfg.loops[i].parent
		defs := b.loops[i].defs
		if p >= 0 && len(defs) != 0 {
			parent := &b.loops[p]
			if parent.defs == nil {
				parent.defs = make(map[int]bool, len(defs))
			}
			for r := range defs {
				parent.defs[r] = true
			}
		}
	}
}

// vgEffect reports whether inst is world-threaded: everything but pure
// operations, phis, copies and parameter reads. A division is pure only by
// a constant that cannot trap, a checked operation only on constants that
// do not overflow: otherwise the exit they may take is ordered with every
// other effect. A prefetch is a hint with no effect.
func vgEffect(inst *Inst) bool {
	switch inst.Op {
	case OpPhi, OpMov, OpLoadParam, OpSelect, OpDataAddr, OpArgv, OpPrefetch:
		return false
	}
	return !isSpeculatable(inst)
}

// effect is vgEffect, except that allocated code divides by one idiv
// effect even by a safe constant (as the machine does).
func (b *vgBuilder) effect(inst *Inst) bool {
	if b.rf != nil && (inst.Op == OpDiv || inst.Op == OpMod) {
		return true
	}
	return vgEffect(inst)
}

// clobbers appends the registers an effect of allocated code redefines
// besides its destination.
func (b *vgBuilder) clobbers(inst *Inst, out []int) []int {
	switch inst.Op {
	case OpDiv, OpMod:
		for _, c := range [2]int{b.rf.quotColor, b.rf.remColor} {
			if c >= 0 {
				out = append(out, c)
			}
		}
	case OpAlloc:
		out = append(out, b.allocClobbers...)
	case OpCall, OpSys, OpSpawn, OpJoin:
		for mask := clobberMask(b.rf, inst); mask != 0; mask &= mask - 1 {
			out = append(out, bits.TrailingZeros64(mask))
		}
		for _, c := range b.callClobbers {
			if !slices.Contains(out, c) {
				out = append(out, c)
			}
		}
	}
	return out
}

func (b *vgBuilder) konst(v uint64) int32 {
	if v >= 2 {
		return b.g.Add(vg.Node{Op: "const", Imm: v})
	}
	if c := b.constants[v]; c != 0 {
		return c - 1
	}
	c := b.g.Add(vg.Node{Op: "const", Imm: v})
	b.constants[v] = c + 1
	return c
}

// cannotTrap reports whether op over the nodes x and y cannot trap: a
// checked operation of constants that does not overflow, or a division or
// remainder by a constant other than 0 and −1.
func (b *vgBuilder) cannotTrap(op Opcode, x, y int32) bool {
	switch {
	case op == OpDiv || op == OpMod:
		d, ok := b.constantNode(y)
		return ok && d != 0 && d != ^uint64(0)
	case isCheckedOp(op):
		u, ok1 := b.constantNode(x)
		v, ok2 := b.constantNode(y)
		if !ok1 || !ok2 {
			return false
		}
		_, ok := bv.EvalOp(op.String(), u, v)
		return ok
	}
	return false
}

// constantNode evaluates node x when the graph shows it constant: a
// constant, a binary operation of constants (a checked one that does not
// overflow), or a value choice on a constant condition, via cycle-guarded
// memoized DFS over the acyclic non-mu subgraph.
func (b *vgBuilder) constantNode(x int32) (uint64, bool) {
	if c, ok := b.known[x]; ok {
		return c.v, c.ok
	}
	visiting := map[int32]bool{}
	var eval func(id int32) (uint64, bool)
	eval = func(id int32) (uint64, bool) {
		if c, ok := b.known[id]; ok {
			return c.v, c.ok
		}
		if visiting[id] {
			return 0, false
		}
		visiting[id] = true
		n := &b.g.Nodes[id]
		var c vgConstant
		switch {
		case n.Op == "const":
			c = vgConstant{n.Imm, true}
		case n.Op == "gamma" && n.Text == "" && len(n.Kids) == 3:
			if cond, ok := eval(n.Kids[0]); ok {
				arm := n.Kids[2]
				if cond != 0 {
					arm = n.Kids[1]
				}
				c.v, c.ok = eval(arm)
			}
		case len(n.Kids) == 2 && n.Imm == 0 && n.Text == "":
			u, ok1 := eval(n.Kids[0])
			v, ok2 := eval(n.Kids[1])
			if ok1 && ok2 {
				c.v, c.ok = bv.EvalOp(n.Op, u, v)
			}
		}
		delete(visiting, id)
		if b.known == nil {
			b.known = map[int32]vgConstant{}
		}
		b.known[id] = c
		return c.v, c.ok
	}
	return eval(x)
}

// packOperands copies into fixed slabs to avoid one allocation per node.
// Published operands cannot be grown into a neighbor's slice.
func (b *vgBuilder) packOperands(kids []int32) []int32 {
	if cap(b.operands)-len(b.operands) < len(kids) {
		b.operands = make([]int32, 0, max(64, len(kids)))
	}
	start := len(b.operands)
	b.operands = append(b.operands, kids...)
	end := len(b.operands)
	return b.operands[start:end:end]
}

func (b *vgBuilder) add(op string, imm uint64, text string, kids ...int32) int32 {
	before := len(b.g.Nodes)
	id := b.g.Add(vg.Node{Op: op, Imm: imm, Text: text, Kids: b.packOperands(kids)})
	if len(b.g.Nodes) == before {
		// Interning found an existing node and did not retain these operands.
		b.operands = b.operands[:len(b.operands)-len(kids)]
	}
	return id
}

func (b *vgBuilder) op(op string, kids ...int32) int32 {
	return b.add(op, 0, "", kids...)
}

func worldText(world bool) string {
	if world {
		return "w"
	}
	return ""
}

// gamma is the node choosing t when the 0/1 condition c holds. A negated
// comparison selects the other way round, so both forms meet.
func (b *vgBuilder) gamma(c, t, f int32, world bool) int32 {
	if n := &b.g.Nodes[c]; n.Op == "xor" && len(n.Kids) == 2 && b.isOne(n.Kids[1]) && b.isCompare(n.Kids[0]) {
		c, t, f = n.Kids[0], f, t
	}
	return b.add("gamma", 0, worldText(world), c, t, f)
}

func (b *vgBuilder) isOne(x int32) bool {
	n := &b.g.Nodes[x]
	return n.Op == "const" && n.Imm == 1
}

func (b *vgBuilder) isCompare(x int32) bool {
	op := b.g.Nodes[x].Op
	return op == "seteq" || op == "setlt"
}

// and conjoins 0/1 conditions; a true conjunct drops out.
func (b *vgBuilder) and(x, y int32) int32 {
	switch {
	case b.isOne(x):
		return y
	case b.isOne(y):
		return x
	}
	return b.op("and", x, y)
}

// anyOf is the disjunction of conds in the order of their shapes (ties
// in the given order), or 0 when there are none.
func (b *vgBuilder) anyOf(conds []int32) int32 {
	if len(conds) == 0 {
		return b.konst(0)
	}
	if len(conds) > 1 {
		slices.SortStableFunc(conds, func(x, y int32) int { return cmp.Compare(b.shape(x), b.shape(y)) })
	}
	r := conds[0]
	for _, c := range conds[1:] {
		r = b.op("or", r, c)
	}
	return r
}

// shape is a structural hash of node x independent of node numbering:
// its operation, immediate and text and its operands' shapes, a mu
// contributing only its depth and kind (its operands may still be
// pending, and they close a cycle). Corresponding values of the two
// functions of a proof have equal shapes, so ordering by shape orders
// them alike.
func (b *vgBuilder) shape(x int32) uint64 {
	if int(x) < len(b.shapes) && b.shapes[x] != 0 {
		return b.shapes[x]
	}
	n := &b.g.Nodes[x]
	h := uint64(14695981039346656037)
	mix := func(v uint64) {
		h ^= v
		h *= 1099511628211
	}
	for i := 0; i < len(n.Op); i++ {
		mix(uint64(n.Op[i]))
	}
	mix(n.Imm)
	for i := 0; i < len(n.Text); i++ {
		mix(uint64(n.Text[i]))
	}
	if n.Op != "mu" {
		for _, k := range n.Kids {
			mix(b.shape(k))
		}
	}
	h |= 1
	if int(x) >= len(b.shapes) {
		b.shapes = append(b.shapes, make([]uint64, len(b.g.Nodes)-len(b.shapes))...)
	}
	b.shapes[x] = h
	return h
}

func (b *vgBuilder) or(x, y int32) int32 {
	if x < 0 {
		return y
	}
	return b.op("or", x, y)
}

// not negates a 0/1 value; a double negation cancels.
func (b *vgBuilder) not(x int32) int32 {
	if n := &b.g.Nodes[x]; n.Op == "xor" && len(n.Kids) == 2 && b.isOne(n.Kids[1]) {
		return n.Kids[0]
	}
	return b.op("xor", x, b.konst(1))
}

// compare is the 0/1 node of x c y, normalized to seteq and setlt (with
// swapped operands and negation), so every way of writing a comparison
// (an encoder swaps operands and inverts branches) meets in one node. A
// 0/1 value tested against zero is itself, so a branch on a comparison's
// result meets the branch on the comparison.
func (b *vgBuilder) compare(c Cond, x, y int32) int32 {
	switch c {
	case CondNZ:
		if b.isBoolNode(x) {
			return x
		}
		return b.not(b.op("seteq", x, b.konst(0)))
	case CondEq:
		return b.op("seteq", x, y)
	case CondNe:
		return b.not(b.op("seteq", x, y))
	case CondLt:
		return b.op("setlt", x, y)
	case CondGt:
		return b.op("setlt", y, x)
	case CondLe:
		return b.not(b.op("setlt", y, x))
	default: // CondGe
		return b.not(b.op("setlt", x, y))
	}
}

// isBoolNode reports whether node x is a comparison or the negation of
// one: a value that is 0 or 1.
func (b *vgBuilder) isBoolNode(x int32) bool {
	n := &b.g.Nodes[x]
	switch {
	case (n.Op == "seteq" || n.Op == "setlt") && len(n.Kids) == 2:
		return true
	case n.Op == "xor" && len(n.Kids) == 2 && b.isOne(n.Kids[1]):
		return b.isBoolNode(n.Kids[0])
	}
	return false
}

// cond is the 0/1 node of the condition c over a, b, read by read.
func (b *vgBuilder) cond(c Cond, x, y Value, read func(Value) int32) int32 {
	if c == CondNZ {
		return b.compare(c, read(x), -1)
	}
	return b.compare(c, read(x), read(y))
}

// process computes the definitions of block bi.
func (b *vgBuilder) process(bi int) {
	block := &b.blocks[bi]
	switch block.state {
	case 2:
		return
	case 1:
		b.failed = true
		return
	}
	block.state = 1
	cur := map[int]int32{}
	b.evaluate(bi, cur, func(reg int) int32 { return b.readReg(cur, reg, bi) }, func(inst *Inst) int32 {
		args := map[int]Value{}
		for _, pa := range inst.Phi {
			if p, ok := b.cfg.index[pa.Pred]; ok {
				args[p] = pa.Value
			}
		}
		return b.merge(bi, true, vgIncoming{reg: phiReg, phi: args})
	})
	block.defs = cur
	block.state = 2
	if len(b.g.Nodes) > vgBudget {
		b.failed = true
	}
}

// vgPath is a path to an exit block: control leaves origin (-1: the path
// starts at the function's entry) into chain[0], and every chain block
// but the last (the exit) ends in an unconditional branch to the next.
type vgPath struct {
	origin int
	chain  []int
}

// exitPaths lists the paths to exit block x through jump-only blocks
// outside loops: walking back from x, a predecessor ending in an
// unconditional branch joins the chain, any other is an origin. Each
// chain block has one successor, so the paths form a tree and number
// the origin edges.
func (b *vgBuilder) exitPaths(x int) []vgPath {
	var paths []vgPath
	var walk func(c int, suffix []int)
	walk = func(c int, suffix []int) {
		chain := append([]int{c}, suffix...)
		if c == 0 {
			paths = append(paths, vgPath{origin: -1, chain: chain})
			return
		}
		for _, p := range b.blocks[c].preds {
			if b.chains(p) {
				walk(p, chain)
			} else {
				paths = append(paths, vgPath{origin: p, chain: chain})
			}
		}
	}
	walk(x, nil)
	return paths
}

// chains reports whether block p joins an exit path: outside loops,
// ending in an unconditional branch.
func (b *vgBuilder) chains(p int) bool {
	return b.cfg.loopOf[p] < 0 && b.fn.Blocks[p].Term.Kind == TermBranch
}

// evaluatePath evaluates path's chain blocks in order, as entered from
// its origin: live-ins are their values at the end of the origin (or at
// function entry), and the phis of each block take their operands from
// the block before, all read before any is written. It returns the
// reader of registers (and the world) at the end of the path.
func (b *vgBuilder) evaluatePath(path vgPath) func(reg int) int32 {
	cur := map[int]int32{}
	base := func(reg int) int32 {
		if path.origin < 0 {
			return b.start(reg)
		}
		return b.lift(b.readEnd(reg, path.origin), b.cfg.loopOf[path.origin], -1, reg == worldReg)
	}
	read := func(reg int) int32 {
		if v, ok := cur[reg]; ok {
			return v
		}
		v := base(reg)
		cur[reg] = v
		return v
	}
	prevLabel := ""
	if path.origin >= 0 {
		prevLabel = b.fn.Blocks[path.origin].Label
	}
	for i, bi := range path.chain {
		var prev map[int]int32
		if i > 0 {
			prev = maps.Clone(cur)
		}
		b.evaluate(bi, cur, read, func(inst *Inst) int32 {
			in, ok := phiInput(inst, prevLabel)
			if !ok {
				b.failed = true
				return b.konst(0)
			}
			if i == 0 && path.origin >= 0 {
				return b.lift(b.valueAtEnd(in, path.origin), b.cfg.loopOf[path.origin], -1, false)
			}
			switch in.Kind {
			case Immediate:
				return b.konst(in.Imm)
			case VReg:
				if v, ok := prev[in.ID]; ok {
					return v
				}
				return base(in.ID)
			}
			b.failed = true
			return b.konst(0)
		})
		prevLabel = b.fn.Blocks[bi].Label
	}
	return read
}

// evaluate translates the instructions of block bi into cur, reading
// registers (and the world) through readReg and phis through phi.
func (b *vgBuilder) evaluate(bi int, cur map[int]int32, readReg func(reg int) int32, phi func(*Inst) int32) {
	fn := b.fn
	world := func() int32 { return readReg(worldReg) }
	read := func(v Value) int32 {
		switch v.Kind {
		case Immediate:
			return b.konst(v.Imm)
		case VReg:
			return readReg(v.ID)
		case StackSlot:
			return b.op("slotload", world(), b.konst(uint64(v.ID)))
		}
		return b.konst(0)
	}
	readEffect := func(v Value) int32 {
		if v.Kind == NoValue {
			if b.none == 0 {
				b.none = b.g.Add(vg.Node{Op: "none"}) + 1
			}
			return b.none - 1
		}
		return read(v)
	}
	blk := &fn.Blocks[bi]
	var scratch [32]int
	for ii := range blk.Insts {
		if b.failed {
			return
		}
		inst := &blk.Insts[ii]
		if inst.Op == OpPrefetch {
			continue // a hint: no value, the world unchanged
		}
		var val int32 = -1
		switch {
		case inst.Op == OpPhi:
			val = phi(inst)
		case inst.Op == OpMov:
			val = read(inst.A)
		case inst.Op == OpLoadParam:
			val = b.konst(0)
			if inst.B.Imm < uint64(len(fn.Params)) {
				val = b.g.Add(vg.Node{Op: "param", Imm: inst.B.Imm})
			}
		case inst.Op == OpDataAddr:
			// A constant's address: the same symbol, the same value.
			val = b.add("dataaddr", 0, inst.Target)
		case inst.Op == OpArgv:
			// The argument block's address: fixed for the whole run.
			val = b.add("argv", 0, "")
		case inst.Op == OpSelect:
			val = b.gamma(b.cond(inst.Cmp, inst.A, inst.B, read), read(inst.C), read(inst.D), false)
		case inst.Op == OpLoad || inst.Op == OpLoadByte:
			// A load reads the world and leaves it unchanged: MIR loads
			// address valid memory (DCE deletes unused ones), so two
			// loads of one address with no write between are equal.
			val = b.add(inst.Op.String(), 0, "", world(), readEffect(inst.A), readEffect(inst.B))
		case b.rf == nil && (isCheckedOp(inst.Op) || inst.Op == OpDiv || inst.Op == OpMod) && b.effect(inst) &&
			b.cannotTrap(inst.Op, read(inst.A), read(inst.B)):
			// Operands the graph shows constant make a checked
			// operation or a division that cannot trap pure, as an
			// immediate operand would.
			val = b.op(inst.Op.String(), read(inst.A), read(inst.B))
		case !b.effect(inst) && isSetOp(inst.Op):
			c, _ := CondOf(inst.Op)
			val = b.compare(c, read(inst.A), read(inst.B))
		case !b.effect(inst):
			switch {
			case inst.Op == OpPopcnt || inst.Op == OpClz || inst.Op == OpCtz || isUnaryFloatOp(inst.Op):
				val = b.op(inst.Op.String(), read(inst.A))
			case inst.Op == OpSub && inst.B.Kind == Immediate:
				// x − c is x + (−c) in Z/2⁶⁴: one form for both, as
				// RISC-V has only addi, so a loop counting down by c
				// matches its encoding.
				val = b.op(OpAdd.String(), read(inst.A), b.konst(-inst.B.Imm))
			default:
				val = b.op(inst.Op.String(), read(inst.A), read(inst.B))
			}
		case b.rf != nil && (inst.Op == OpDiv || inst.Op == OpMod):
			eff := b.op("idiv", world(), read(inst.A), read(inst.B))
			cur[worldReg] = b.add("proj", 1, "", eff)
			// proj(2+quotColor) and proj(2+remColor); without fixed
			// colors, the quotient is proj 0 and the remainder proj 2.
			quot, rem := uint64(0), uint64(2)
			if b.rf.quotColor >= 0 && b.rf.remColor >= 0 {
				quot, rem = uint64(2+b.rf.quotColor), uint64(2+b.rf.remColor)
				cur[b.rf.quotColor] = b.add("proj", quot, "", eff)
				cur[b.rf.remColor] = b.add("proj", rem, "", eff)
			}
			val = b.add("proj", quot, "", eff)
			if inst.Op == OpMod {
				val = b.add("proj", rem, "", eff)
			}
		default:
			var small [8]int32
			kids := append(small[:0], world())
			for _, v := range [...]Value{inst.A, inst.B, inst.C, inst.D} {
				kids = append(kids, readEffect(v))
			}
			for _, v := range inst.Args {
				kids = append(kids, readEffect(v))
			}
			// A region's enter and exit are the arena's mark and reset
			// (expandRegions; the interpreter runs them alike).
			op := inst.Op
			switch op {
			case OpRegionEnter:
				op = OpHeapMark
			case OpRegionExit:
				op = OpHeapReset
			}
			eff := b.add(op.String(), uint64(inst.Cmp), inst.Target, kids...)
			cur[worldReg] = b.add("proj", 1, "", eff)
			val = b.add("proj", 0, "", eff)
			if b.rf != nil {
				for _, c := range b.clobbers(inst, scratch[:0]) {
					cur[c] = b.add("proj", uint64(2+c), "", eff)
				}
			}
		}
		switch inst.Dst.Kind {
		case VReg:
			cur[inst.Dst.ID] = val
		case StackSlot:
			cur[worldReg] = b.op("slotstore", world(), b.konst(uint64(inst.Dst.ID)), val)
		}
	}
}

// readEnd is register reg (or the world) at the end of block p.
func (b *vgBuilder) readEnd(reg, p int) int32 {
	b.process(p)
	if b.failed {
		return b.konst(0)
	}
	return b.readReg(b.blocks[p].defs, reg, p)
}

// valueAtEnd is operand v read at the end of block p.
func (b *vgBuilder) valueAtEnd(v Value, p int) int32 {
	switch v.Kind {
	case Immediate:
		return b.konst(v.Imm)
	case VReg:
		return b.readEnd(v.ID, p)
	case StackSlot:
		return b.op("slotload", b.readEnd(worldReg, p), b.konst(uint64(v.ID)))
	}
	return b.konst(0)
}

// readReg memoizes a live-in alongside local definitions. A later write
// replaces it; an unwritten register keeps its live-in at block exit.
func (b *vgBuilder) readReg(row map[int]int32, reg, bi int) int32 {
	if v, ok := row[reg]; ok {
		return v
	}
	v := b.readStart(reg, bi)
	row[reg] = v
	return v
}

// readStart is register reg (or the world) at the start of block bi.
func (b *vgBuilder) readStart(reg, bi int) int32 {
	carried := false
	if l := b.header(bi); l >= 0 {
		carried = b.loops[l].defs[reg]
	}
	return b.merge(bi, carried, vgIncoming{reg: reg})
}

// start is the value of reg at function entry: the initial world, else
// 0 for virtual registers and, for allocated code, the register's own
// entry value.
func (b *vgBuilder) start(reg int) int32 {
	switch {
	case reg == worldReg:
		if b.world0 == 0 {
			b.world0 = b.g.Add(vg.Node{Op: "world0"}) + 1
		}
		return b.world0 - 1
	case b.rf == nil || reg < 0:
		return b.konst(0)
	}
	return b.g.Add(vg.Node{Op: "entry", Imm: uint64(reg)})
}

// vgPredecessors borrows the CFG row unless it contains an unreachable
// source or a duplicate. Rows are ordered by source block, so duplicates
// are adjacent and filtering preserves the original order.
func vgPredecessors(cfg *cfgInfo, bi int) []int {
	preds := cfg.pred[bi]
	for i, p := range preds {
		if cfg.reachable(p) && (i == 0 || p != preds[i-1]) {
			continue
		}
		out := make([]int, i, len(preds)-1)
		copy(out, preds[:i])
		for _, p := range preds[i+1:] {
			if cfg.reachable(p) && (len(out) == 0 || p != out[len(out)-1]) {
				out = append(out, p)
			}
		}
		return out
	}
	return preds
}

// splitsExit reports whether exit block bi, outside loops, is read once
// per path reaching it (exitPaths), as if duplicated along each: one
// return of a join then meets the same return duplicated into the
// join's predecessors, and one shared exit the separate ones it
// replaced. Allocated code keeps one event per exit block.
func (b *vgBuilder) splitsExit(bi int) bool {
	return b.cfg.loopOf[bi] < 0 && b.rf == nil
}

// phiInput is phi's operand from the predecessor labelled pred.
func phiInput(phi *Inst, pred string) (Value, bool) {
	for _, a := range phi.Phi {
		if a.Pred == pred {
			return a.Value, true
		}
	}
	return Value{}, false
}

// sortByLabel orders blocks by label in place and returns them.
func (b *vgBuilder) sortByLabel(blocks []int) []int {
	slices.SortFunc(blocks, b.compareLabels)
	return blocks
}

func (b *vgBuilder) compareLabels(x, y int) int {
	return strings.Compare(b.fn.Blocks[x].Label, b.fn.Blocks[y].Label)
}

// header returns the loop headed by bi, or -1.
func (b *vgBuilder) header(bi int) int {
	if l := b.cfg.loopOf[bi]; l >= 0 && b.cfg.loops[l].header == bi {
		return l
	}
	return -1
}

// merge reads the incoming register or explicit phi operands. A loop
// header uses its entry value and, for a carried value, a pending mu;
// other blocks merge their predecessors' values.
func (b *vgBuilder) merge(bi int, carried bool, in vgIncoming) int32 {
	l := b.header(bi)
	if l < 0 {
		preds := b.blocks[bi].preds
		if len(preds) == 0 {
			return b.start(in.reg)
		}
		return b.join(bi, preds, b.cfg.loopOf[bi], in)
	}
	loop := &b.cfg.loops[l]
	entries := b.loops[l].preds
	var init int32
	if bi == 0 || len(entries) == 0 {
		init = b.start(in.reg)
	} else {
		init = b.join(bi, entries, loop.parent, in)
	}
	if !carried {
		return init
	}
	mu := b.g.Placeholder("mu", uint64(loop.depth), worldText(in.reg == worldReg))
	b.patches = append(b.patches, vgPatch{mu: mu, init: init, loop: l, incoming: in})
	return mu
}

func (b *vgBuilder) incomingValue(in vgIncoming, p int) int32 {
	if in.phi != nil {
		return b.valueAtEnd(in.phi[p], p)
	}
	return b.readEnd(in.reg, p)
}

// join merges the values of preds at the start of bi in context ctx.
func (b *vgBuilder) join(bi int, preds []int, ctx int, in vgIncoming) int32 {
	world := in.reg == worldReg
	if len(preds) == 1 {
		p := preds[0]
		return b.lift(b.incomingValue(in, p), b.cfg.loopOf[p], ctx, world)
	}
	type arm struct {
		cond, val int32
		shape     uint64
	}
	var small [4]arm
	arms := small[:0]
	for _, p := range preds {
		c := b.liftCond(b.edgeCond(p, bi), b.cfg.loopOf[p], ctx)
		arms = append(arms, arm{cond: c, val: b.lift(b.incomingValue(in, p), b.cfg.loopOf[p], ctx, world), shape: b.shape(c)})
	}
	if len(arms) == 2 {
		// The two edges of one branch (R ∧ a and R ∧ ¬a) meet: within
		// the block, which only runs under R, the value is chosen by a
		// alone, as in gated SSA. The value where the block does not run
		// is never observed (a chain's last arm is such a default too),
		// so control-flow shapes that test R differently meet.
		if a, ok := b.branchOf(arms[0].cond, arms[1].cond); ok {
			return b.gamma(a, arms[0].val, arms[1].val, world)
		}
		if a, ok := b.branchOf(arms[1].cond, arms[0].cond); ok {
			return b.gamma(a, arms[1].val, arms[0].val, world)
		}
	}
	// Arms in the order of their conditions' shapes (ties in label
	// order), so a join keeps its gamma chain when blocks are renamed,
	// reordered or threaded.
	slices.SortStableFunc(arms, func(x, y arm) int { return cmp.Compare(x.shape, y.shape) })
	r := arms[len(arms)-1].val
	for k := len(arms) - 2; k >= 0; k-- {
		r = b.gamma(arms[k].cond, arms[k].val, r, world)
	}
	return r
}

// branchOf returns a when the conditions are R ∧ a and R ∧ ¬a for one R
// (possibly 1): the two edges of one branch on a.
func (b *vgBuilder) branchOf(c1, c2 int32) (int32, bool) {
	split := func(c int32) [2][2]int32 {
		if n := &b.g.Nodes[c]; n.Op == "and" && len(n.Kids) == 2 {
			return [2][2]int32{{n.Kids[0], n.Kids[1]}, {n.Kids[1], n.Kids[0]}}
		}
		return [2][2]int32{{-1, c}, {-1, c}}
	}
	for _, x := range split(c1) {
		for _, y := range split(c2) {
			if x[0] == y[0] && b.negation(x[1], y[1]) {
				return x[1], true
			}
		}
	}
	return 0, false
}

// negation reports whether 0/1 nodes x and y are each other's negation
// as not builds it.
func (b *vgBuilder) negation(x, y int32) bool {
	isNot := func(n, of int32) bool {
		nd := &b.g.Nodes[n]
		return nd.Op == "xor" && len(nd.Kids) == 2 && nd.Kids[0] == of && b.isOne(nd.Kids[1])
	}
	return isNot(x, y) || isNot(y, x)
}

// lift carries v from loop context from out to the enclosing context to,
// through one eta per loop left.
func (b *vgBuilder) lift(v int32, from, to int, world bool) int32 {
	for l := from; l != to; l = b.cfg.loops[l].parent {
		if l < 0 {
			b.failed = true
			return v
		}
		v = b.add("eta", uint64(b.cfg.loops[l].depth), worldText(world), b.exitAny(l), v)
	}
	return v
}

// liftCond carries the condition c from context from out to to: in each
// loop left, the loop was entered and c held at the exiting iteration.
func (b *vgBuilder) liftCond(c int32, from, to int) int32 {
	for l := from; l != to; l = b.cfg.loops[l].parent {
		if l < 0 {
			b.failed = true
			return c
		}
		eta := b.add("eta", uint64(b.cfg.loops[l].depth), "", b.exitAny(l), c)
		c = b.and(b.entry(l), eta)
	}
	return c
}

// edgeCond is the condition, in p's context, of control passing p → t.
func (b *vgBuilder) edgeCond(p, t int) int32 {
	term := &b.fn.Blocks[p].Term
	if term.Kind != TermIf || term.Then == term.Else {
		return b.reach(p)
	}
	side := 0
	if b.cfg.index[term.Then] != t {
		side = 1
	}
	cached := &b.blocks[p].edge[side]
	if *cached != 0 {
		return *cached - 1
	}
	r := b.reach(p)
	c := b.cond(term.Cmp, term.A, term.B, func(v Value) int32 { return b.valueAtEnd(v, p) })
	if side == 1 {
		c = b.not(c)
	}
	v := b.and(r, c)
	if !b.failed {
		*cached = v + 1
	}
	return v
}

// reach is the condition, in bi's context, of reaching bi: 1 at the entry
// and at loop headers (every iteration starts there).
func (b *vgBuilder) reach(bi int) int32 {
	if bi == 0 || b.header(bi) >= 0 {
		return b.konst(1)
	}
	block := &b.blocks[bi]
	if block.reach != 0 {
		return block.reach - 1
	}
	conds := make([]int32, 0, len(block.preds))
	for _, p := range block.preds {
		conds = append(conds, b.liftCond(b.edgeCond(p, bi), b.cfg.loopOf[p], b.cfg.loopOf[bi]))
	}
	r := b.anyOf(conds)
	block.reach = r + 1
	return r
}

// entry is the condition, in the parent context, of entering loop l.
func (b *vgBuilder) entry(l int) int32 {
	cached := &b.loops[l]
	if cached.entry != 0 {
		return cached.entry - 1
	}
	loop := &b.cfg.loops[l]
	var conds []int32
	if loop.header == 0 {
		conds = append(conds, b.konst(1))
	}
	for _, p := range cached.preds {
		conds = append(conds, b.liftCond(b.edgeCond(p, loop.header), b.cfg.loopOf[p], loop.parent))
	}
	e := b.anyOf(conds)
	cached.entry = e + 1
	return e
}

// exitAny is the condition, in l's context, of leaving l during the
// current iteration: an edge out of its body or a return in it.
func (b *vgBuilder) exitAny(l int) int32 {
	cached := &b.loops[l]
	if e := cached.exit; e != 0 {
		if e < 0 {
			b.failed = true
			return b.konst(0)
		}
		return e - 1
	}
	cached.exit = -1
	loop := &b.cfg.loops[l]
	var conds []int32
	for _, x := range b.byLabel {
		if !loop.body.has(x) || b.failed {
			continue
		}
		term := &b.fn.Blocks[x].Term
		if term.Kind == TermReturn || term.Kind == TermExit {
			conds = append(conds, b.liftCond(b.reach(x), b.cfg.loopOf[x], l))
			continue
		}
		for _, t := range b.cfg.succ[x] {
			if !loop.body.has(t) {
				conds = append(conds, b.liftCond(b.edgeCond(x, t), b.cfg.loopOf[x], l))
			}
		}
	}
	e := b.anyOf(conds)
	cached.exit = e + 1
	return e
}
