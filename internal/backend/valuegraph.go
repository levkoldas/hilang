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
// phiReg names the value a phi merges; memoryReg is the memory a load reads:
// the world after the last effect that may write memory (every effect but
// a checked operation or division, which returns its value or traps, and
// a vector reduction or fold, which stores nothing: vg.MemoryNeutral).
const (
	worldReg  = -1
	phiReg    = -2
	memoryReg = -3
)

// vgSort is what a value of the graph is: a plain value, the memory
// (memoryReg) or the world (worldReg). The memory and the world are world
// nodes (Text "w"); only the world observes termination, so a loop exit
// of an invariant plain value or memory is the invariant itself (vg's
// invariant-eta rule), which a load or a value reads after the loop as
// it read it before.
type vgSort uint8

const (
	sortValue vgSort = iota
	sortMemory
	sortWorld
)

// sortOf is the sort of register reg's values.
func sortOf(reg int) vgSort {
	switch reg {
	case worldReg:
		return sortWorld
	case memoryReg:
		return sortMemory
	}
	return sortValue
}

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
	// tso: the target is x86-64, whose seq_cst load (atomic get) is a
	// plain mov (the C++ to x86-TSO mapping, Batty et al., POPL 2011), so
	// it is a load of the world, not an effect.
	tso bool
	// calls summarizes the callees (callsummary.go): a call to a value
	// is a value node, any other call an effect writing what its summary
	// says. Nil: every call is an effect that may write anything.
	calls callSummaries
	// llvm: the graph is of the MIR or of llc's lifted code
	// (valueGraphLLVM), whose comparisons against a constant are written
	// either way round: c < x is built as ¬(x < c + 1), so a constant is
	// the second operand of every order comparison.
	llvm bool

	blocks    []vgBlock
	byLabel   []int    // reachable blocks in label order
	shapes    []uint64 // memoized shape per node, 0 when not computed
	coarse    []uint64 // memoized coarseShape per node, likewise
	loops     []vgLoop
	patches   []vgPatch
	operands  []int32  // current slab of graph-owned operands
	constants [2]int32 // cached node IDs plus one
	none      int32
	world0    int32
	// known memoizes constantNode.
	known map[int32]vgConstant
	// variance memoizes variant per loop depth: 1 invariant, 2 variant.
	variance map[uint64][]int8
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
// (tailCallsAsLoops), and a phi of one value (besides itself) as that
// value (phisSimplified), so a pass that drops such a phi meets the
// graph it leaves. Calls are modelled by their callees' summaries in
// calls (vgBuilder.calls).
func valueGraph(g *vg.Graph, fn *Function, calls callSummaries) (root int32, ok bool) {
	return buildValueGraph(g, tailCallsAsLoops(phisSimplified(fn)), nil, nil, nil, false, false, calls)
}

// phisSimplified returns fn with its trivial phis replaced by their
// values (simplifyPhis) and its operations on constants that cannot trap
// replaced by their results (constantInsts), to a fixpoint, or fn itself
// when it has neither. A block left without instructions forwards
// (vgBuilder.forwards), so the optimizing lowering's folded constants
// meet the reference lowering's operations on immediates.
func phisSimplified(fn *Function) *Function {
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			in := &b.Insts[ii]
			_, k := constantInst(in)
			if !k && in.Op == OpPhi {
				_, k = trivialPhi(in, nil)
			}
			if k {
				out := cloneFunction(fn)
				for simplifyPhis(out)+foldConstantInsts(out) > 0 {
				}
				return out
			}
		}
	}
	return fn
}

// constantInst is the result of inst when it is a pure integer operation
// of two immediates that does not trap.
func constantInst(inst *Inst) (uint64, bool) {
	if !isPureOp(inst.Op) || inst.Op == OpSelect || isFloatOp(inst.Op) || inst.Dst.Kind != VReg ||
		inst.A.Kind != Immediate || inst.B.Kind != Immediate || inst.C.Kind != NoValue {
		return 0, false
	}
	return evalOp(inst.Op, inst.A.Imm, inst.B.Imm)
}

// foldConstantInsts replaces every constantInst by its result and
// reports how many it replaced.
func foldConstantInsts(fn *Function) int {
	subst := substitution{}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		b.Insts = slices.DeleteFunc(b.Insts, func(in Inst) bool {
			v, ok := constantInst(&in)
			if ok {
				subst[in.Dst.ID] = immValue(v)
			}
			return ok
		})
	}
	subst.apply(fn)
	return len(subst)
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
// On x86-64 an atomic get is a load (vgBuilder.tso).
func valueGraphAllocated(g *vg.Graph, fn *Function, rf *regFile, target Target) (root int32, ok bool) {
	var alloc []int
	x86 := target == X86_64 || target == ""
	if x86 {
		alloc = []int{x86R10, x86R11}
	}
	return buildValueGraph(g, fn, rf, callClobbers(target), alloc, x86, false, nil)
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

func buildValueGraph(g *vg.Graph, fn *Function, rf *regFile, callClobbers, allocClobbers []int, tso, llvm bool, calls callSummaries) (root int32, ok bool) {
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
	b := &vgBuilder{g: g, fn: fn, cfg: cfg, rf: rf, callClobbers: callClobbers, allocClobbers: allocClobbers, tso: tso, llvm: llvm, calls: calls,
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
			value: b.lift(value, from, -1, sortValue), world: b.lift(world, from, -1, sortWorld)})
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
					value = b.op("slotload", read(memoryReg), b.konst(uint64(v.ID)))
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
	// An exit whose condition is constantly false never happens.
	events = slices.DeleteFunc(events, func(e event) bool { return b.isZero(e.cond) })
	slices.SortStableFunc(events, func(x, y event) int {
		// By shape, which the two sides of a proof share; the keys are
		// block labels, which they do not (a lifted function's are its
		// addresses), so they only break ties the shapes leave.
		for _, c := range [...]int{
			cmp.Compare(b.shape(x.cond), b.shape(y.cond)),
			cmp.Compare(b.shape(x.kind), b.shape(y.kind)),
			cmp.Compare(b.shape(x.value), b.shape(y.value)),
			cmp.Compare(b.shape(x.world), b.shape(y.world)),
		} {
			if c != 0 {
				return c
			}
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
			if in.Dst.Kind == StackSlot || b.writesMemory(in) {
				loop.defs[memoryReg] = true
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
	case OpPhi, OpMov, OpLoadParam, OpSelect, OpDataAddr, OpFuncAddr, OpArgv, OpPrefetch, OpFrameAddr:
		return false
	}
	return !isSpeculatable(inst)
}

// writesMemory reports whether effect inst may write memory (memoryReg):
// every effect but one vg.MemoryNeutral reads as writing none.
func (b *vgBuilder) writesMemory(inst *Inst) bool {
	return b.effect(inst) && !vg.MemoryNeutral(inst.Op.String(), b.callImm(inst), inst.Target)
}

// effect is vgEffect, except that allocated code divides by one idiv
// effect even by a safe constant (as the machine does).
func (b *vgBuilder) effect(inst *Inst) bool {
	if b.rf != nil && (inst.Op == OpDiv || inst.Op == OpMod) {
		return true
	}
	if b.tsoGet(inst) {
		return false
	}
	if _, ok := b.valueCall(inst); ok {
		return false
	}
	return vgEffect(inst)
}

// valueCall returns the summary of the callee of inst when inst calls a
// value (callSummary.value): its result is the node "callv" (Text = the
// callee; its arguments) or, when the callee reads memory, "callr"
// (Text = the callee; the world, its arguments), which reads the world
// and leaves it unchanged.
func (b *vgBuilder) valueCall(inst *Inst) (callSummary, bool) {
	if inst.Op != OpCall || b.calls == nil {
		return callSummary{}, false
	}
	s, ok := b.calls[inst.Target]
	return s, ok && s.value
}

// callImm is the Imm of a "call" effect node: 0 for a call that may write
// any memory, else bit 63, bit 62 when the callee is total, and the
// parameters whose blocks it may write (vg calls.go); its operand 1 is
// then the arguments the callee may retain (callSummary.retains).
func (b *vgBuilder) callImm(inst *Inst) uint64 {
	if inst.Op != OpCall || b.calls == nil {
		return uint64(inst.Cmp)
	}
	s, ok := b.calls[inst.Target]
	if !ok || s.any {
		return 0
	}
	imm := 1<<63 | s.writes
	if s.total {
		imm |= 1 << 62
	}
	return imm
}

// load is the value op (OpLoad or OpLoadByte) reads at base a, index i
// from memory m. A word load reads the value of a word store of the same
// address that m comes after, past word stores of the same base at other
// constant indices, which write other words: so a block's word stored
// and then read meets the value stored, however the program reads it.
func (b *vgBuilder) load(op Opcode, m, a, i int32) int32 {
	for op == OpLoad {
		w := &b.g.Nodes[m]
		if w.Op != "proj" || w.Imm != 1 {
			break
		}
		st := &b.g.Nodes[w.Kids[0]]
		if st.Op != OpStore.String() || st.Kids[1] != a {
			break
		}
		if st.Kids[2] == i {
			return st.Kids[3]
		}
		if b.g.Nodes[i].Op != "const" || b.g.Nodes[st.Kids[2]].Op != "const" {
			break
		}
		m = st.Kids[0]
	}
	return b.add(op.String(), 0, "", m, a, i)
}

// tsoGet reports whether inst is an atomic get the x86-TSO graph reads as
// a load.
func (b *vgBuilder) tsoGet(inst *Inst) bool {
	return b.tso && inst.Op == OpAtomic && inst.Target == atomicGet && len(inst.Args) == 2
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
	case OpCall, OpCallIndirect, OpSys, OpSpawn, OpJoin:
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

// op is the node applying op to kids. An add of a negation, (0 − a) + b
// or b + (0 − a), is built as b − a, equal in Z/2^64: encoders lower a
// subtraction into its second operand's register as neg then add, and
// loops built separately for the two programs meet only by
// bisimulation, which compares node shapes.
// byteAddress is the canonical split of the byte address base + index:
// the sum of its non-constant terms (flattened through adds, ordered by
// node kind) as the base and the sum of its constants as the index. Two
// programs split one byte address differently (llc swaps the base and
// index registers of an x86 address); inside a loop, whose variables
// meet only structurally, the split must not depend on the program.
// In LLVM graphs (vgBuilder.llvm) the constants join the base too and
// the index is 0: llc's loop strength reduction advances one pointer
// where the MIR adds a counter to a base, and the prover's mu
// introduction (vg/induction.go) relates that pointer to the whole sum,
// so the access over it meets the MIR's only when the sum is its base.
func (b *vgBuilder) byteAddress(base, index int32) (int32, int32) {
	var terms []int32
	var off uint64
	var walk func(x int32)
	walk = func(x int32) {
		nd := &b.g.Nodes[x]
		switch {
		case nd.Op == "const":
			off += nd.Imm
		case nd.Op == "add" && len(nd.Kids) == 2:
			walk(nd.Kids[0])
			walk(nd.Kids[1])
		default:
			terms = append(terms, x)
		}
	}
	walk(base)
	walk(index)
	if len(terms) == 0 {
		return b.konst(off), b.konst(0)
	}
	slices.SortStableFunc(terms, func(x, y int32) int {
		nx, ny := &b.g.Nodes[x], &b.g.Nodes[y]
		return cmp.Or(strings.Compare(nx.Op, ny.Op), strings.Compare(nx.Text, ny.Text), cmp.Compare(nx.Imm, ny.Imm))
	})
	sum := terms[0]
	for _, t := range terms[1:] {
		sum = b.add("add", 0, "", sum, t)
	}
	if b.llvm && off != 0 {
		return b.add("add", 0, "", sum, b.konst(off)), b.konst(0)
	}
	return sum, b.konst(off)
}

// wordAddressHint adds, in LLVM graphs (vgBuilder.llvm), the address
// base + 8·index of a word access at a variable index as a value of the
// graph: llc's loop strength reduction advances one pointer where the
// MIR indexes a base with a counter, and the prover's mu introduction
// (vg/induction.go) relates that pointer to the address only when the
// address is a value the graph holds.
// wordAddress is, in LLVM graphs (vgBuilder.llvm), the canonical split
// of the word address base + 8·index at a constant index: whole words
// the base adds as a constant move into the index, as llc addresses an
// array's header word from the block or from the array, either way.
func (b *vgBuilder) wordAddress(base, index int32) (int32, int32) {
	if !b.llvm {
		return base, index
	}
	k, ok := b.constantNode(index)
	if !ok {
		return base, index
	}
	moved := false
	for {
		n := &b.g.Nodes[base]
		if n.Op != "add" || len(n.Kids) != 2 {
			break
		}
		c, ok := b.constantNode(n.Kids[1])
		if !ok || c%8 != 0 {
			break
		}
		base, k, moved = n.Kids[0], k+c/8, true
	}
	if !moved {
		return base, index
	}
	return base, b.konst(k)
}

func (b *vgBuilder) wordAddressHint(base, index int32) {
	if !b.llvm || b.g.Nodes[index].Op == "const" {
		return
	}
	b.add("add", 0, "", base, b.add("mul", 0, "", index, b.konst(8)))
}

func (b *vgBuilder) op(op string, kids ...int32) int32 {
	if b.llvm && len(kids) == 2 {
		if x, ok := b.llvmCanonical(op, kids[0], kids[1]); ok {
			return x
		}
	}
	if op == "add" && len(kids) == 2 {
		for i, k := range kids {
			if n := &b.g.Nodes[k]; n.Op == "sub" && len(n.Kids) == 2 && n.Imm == 0 && n.Text == "" && b.isZero(n.Kids[0]) {
				return b.add("sub", 0, "", kids[1-i], n.Kids[1])
			}
		}
	}
	return b.add(op, 0, "", kids...)
}

// llvmCanonical is, in LLVM graphs (vgBuilder.llvm), the canonical node
// of op over x and y when it has one other than the node itself: llc
// writes one value in forms the MIR does not, each an identity in
// Z/2⁶⁴ the graph of either program builds alike:
//   - mulhi(x, 1), the high word of x·1 sign-extended, is sar(x, 63);
//   - x ⊕ 2⁶³ is x + 2⁶³ (flipping the top bit adds it, carry lost),
//     which lea folds into an address;
//   - sar(y, 63) ∧ 1, x86's shr by 63, is y < 0;
//   - ((y ∧ c₁) ∨ v) ∧ c₂ with c₁ ∧ c₂ = 0 is v ∧ c₂: a byte register
//     written over a word and read back (setcc then test);
//   - a 0/1 value masked by an odd constant is itself;
//   - ¬y < 0, the sign of y's complement, is ¬(y < 0);
//   - (y ∧ c₁) ∧ c₂ is y ∧ (c₁ ∧ c₂), and a low mask over a sum,
//     difference or product drops a covering mask of an operand: llc
//     computes a stored byte in byte registers;
//   - x << k is x·2ᵏ, as llc scales indices by shifts and leas, and
//     x ∧ −8 is 8·(x >> 3);
//   - a product by constants, or a sum or difference of two such
//     products of one x (x itself is x·1), is x·c in one canonical
//     form (scaledBy): llc multiplies by a constant with shifts and adds
//     ((x << 1) + x for x·3), which in a loop meets the MIR's product
//     only structurally;
//   - over a 0/1 value c: ¬c·k is k − c·k, and a mask
//     covering both values of c·k + e leaves it;
//   - mulhi(x, −1), the high word of −x, is 0 − sar(x, 63) − (x ≠ 0);
//   - (z + c) ∧ −2ᵏ = 0 for 2ᵏ ≤ 4 is z = −c ∨ z = −c + 1 ∨ … (seteq).
func (b *vgBuilder) llvmCanonical(op string, x, y int32) (int32, bool) {
	const top = uint64(1) << 63
	switch op {
	case "mulhi":
		if b.isOne(x) {
			x, y = y, x
		}
		if b.isOne(y) {
			return b.op("sar", x, b.konst(63)), true
		}
		if k, ok := b.constantNode(y); ok && k == ^uint64(0) {
			// The high word of −x, as 128 bits: 0 − sar(x, 63) less the
			// borrow of 0 − x.
			hi := b.op("sub", b.konst(0), b.op("sar", x, b.konst(63)))
			return b.op("sub", hi, b.not(b.op("seteq", x, b.konst(0)))), true
		}
	case "shl":
		if k, ok := b.constantNode(y); ok && k < 64 {
			return b.op("mul", x, b.konst(1<<k)), true
		}
	case "mul":
		if _, ok := b.constantNode(x); ok {
			x, y = y, x
		}
		k, ok := b.constantNode(y)
		if n := &b.g.Nodes[x]; ok && n.Op == "xor" && len(n.Kids) == 2 && b.isOne(n.Kids[1]) && b.isBoolNode(n.Kids[0]) {
			return b.op("add", b.op("mul", n.Kids[0], b.konst(-k)), y), true
		}
		if _, constX := b.constantNode(x); ok && !constX {
			base, c := b.scaledTerm(x)
			return b.scaledBy(base, c*k), true
		}
	case "add", "sub":
		bx, cx := b.scaledTerm(x)
		by, cy := b.scaledTerm(y)
		if _, isConst := b.constantNode(bx); bx != by || isConst {
			return 0, false
		}
		if op == "sub" {
			cy = -cy
		}
		return b.scaledBy(bx, cx+cy), true
	case "seteq":
		if _, ok := b.constantNode(x); ok {
			x, y = y, x
		}
		if k, ok := b.constantNode(y); !ok || k != 0 {
			return 0, false
		}
		n := &b.g.Nodes[x]
		if n.Op != "and" || len(n.Kids) != 2 {
			return 0, false
		}
		m, ok := b.constantNode(n.Kids[1])
		if span := -m; !ok || span&(span-1) != 0 || span < 2 || span > 4 {
			return 0, false
		}
		// (z ∧ −2ᵏ) = 0 is z <u 2ᵏ; for z = x + c it is x one of the
		// 2ᵏ values −c, −c + 1, …: llc's test of membership in a small
		// range, which the MIR writes as equalities.
		z, c := n.Kids[0], uint64(0)
		if a := &b.g.Nodes[z]; a.Op == "add" && len(a.Kids) == 2 {
			if k, ok := b.constantNode(a.Kids[1]); ok {
				z, c = a.Kids[0], k
			}
		}
		r := int32(-1)
		for i := range -m {
			r = b.or(r, b.op("seteq", z, b.konst(i-c)))
		}
		return r, true
	case "setlt":
		if k, ok := b.constantNode(y); ok && k == 0 {
			if n := &b.g.Nodes[x]; n.Op == "xor" && len(n.Kids) == 2 {
				if m, ok := b.constantNode(n.Kids[1]); ok && m == ^uint64(0) {
					return b.not(b.op("setlt", n.Kids[0], y)), true
				}
			}
		}
	case "xor":
		if k, ok := b.constantNode(x); ok && k == top {
			x, y = y, x
		}
		if k, ok := b.constantNode(y); ok && k == top {
			return b.op("add", x, y), true
		}
	case "and":
		if _, ok := b.constantNode(x); ok {
			x, y = y, x
		}
		c2, ok := b.constantNode(y)
		if !ok {
			return 0, false
		}
		n := &b.g.Nodes[x]
		switch {
		case c2 == ^uint64(7):
			// x rounded down to whole words is 8·(x >> 3), the scaled
			// word index the prover reads a pointer's advance from.
			return b.op("mul", b.op("sar", x, b.konst(3)), b.konst(8)), true
		case c2 == 1 && n.Op == "sar" && len(n.Kids) == 2:
			if k, ok := b.constantNode(n.Kids[1]); ok && k == 63 {
				return b.less(n.Kids[0], b.konst(0)), true
			}
		case n.Op == "or" && len(n.Kids) == 2:
			for i, k := range n.Kids {
				m := &b.g.Nodes[k]
				if m.Op != "and" || len(m.Kids) != 2 {
					continue
				}
				if c1, ok := b.constantNode(m.Kids[1]); ok && c1&c2 == 0 {
					return b.op("and", n.Kids[1-i], y), true
				}
			}
		case c2&1 == 1 && b.isBoolNode(x):
			return x, true
		case b.fitsMask(x, c2):
			return x, true
		case n.Op == "and" && len(n.Kids) == 2:
			if c1, ok := b.constantNode(n.Kids[1]); ok {
				return b.op("and", n.Kids[0], b.konst(c1&c2)), true
			}
		case c2&(c2+1) == 0 && (n.Op == "add" || n.Op == "sub" || n.Op == "mul") && len(n.Kids) == 2:
			// The low bits of a sum, difference or product are those
			// of the operands' low bits: a mask covering them is moot.
			kids := [2]int32{n.Kids[0], n.Kids[1]}
			moot := false
			for i, k := range kids {
				m := &b.g.Nodes[k]
				if m.Op != "and" || len(m.Kids) != 2 {
					continue
				}
				if c1, ok := b.constantNode(m.Kids[1]); ok && c1&c2 == c2 {
					kids[i], moot = m.Kids[0], true
				}
			}
			if moot {
				return b.op("and", b.op(n.Op, kids[0], kids[1]), y), true
			}
		}
	}
	return 0, false
}

// scaledTerm splits x into base·c: through products by constants, down
// to the first node that is none (c is 1 for that node itself).
func (b *vgBuilder) scaledTerm(x int32) (base int32, c uint64) {
	c = 1
	for {
		n := &b.g.Nodes[x]
		if n.Op != "mul" || len(n.Kids) != 2 || n.Imm != 0 || n.Text != "" {
			return x, c
		}
		k, ok := b.constantNode(n.Kids[1])
		next := n.Kids[0]
		if !ok {
			if k, ok = b.constantNode(n.Kids[0]); !ok {
				return x, c
			}
			next = n.Kids[1]
		}
		x, c = next, c*k
	}
}

// scaledBy is the canonical node of x·c: 0, x itself, 8·(x·(c/8)) for
// a multiple of 8 other than 8 (the word scaling of an address stays
// visible, as wordAddressHint builds it), else the product.
func (b *vgBuilder) scaledBy(x int32, c uint64) int32 {
	switch {
	case c == 0:
		return b.konst(0)
	case c == 1:
		return x
	case c%8 == 0 && c != 8:
		return b.add("mul", 0, "", b.scaledBy(x, c/8), b.konst(8))
	}
	return b.add("mul", 0, "", x, b.konst(c))
}

// fitsMask reports whether x, an affine function c·k + e of a 0/1
// value c, has both its values within mask.
func (b *vgBuilder) fitsMask(x int32, mask uint64) bool {
	var values func(x int32) ([2]uint64, bool)
	values = func(x int32) ([2]uint64, bool) {
		if b.isBoolNode(x) {
			return [2]uint64{0, 1}, true
		}
		n := &b.g.Nodes[x]
		if (n.Op != "add" && n.Op != "mul") || len(n.Kids) != 2 {
			return [2]uint64{}, false
		}
		a, kid := n.Kids[0], n.Kids[1]
		k, ok := b.constantNode(kid)
		if !ok {
			if k, ok = b.constantNode(a); !ok {
				return [2]uint64{}, false
			}
			a = kid
		}
		v, ok := values(a)
		if !ok {
			return v, false
		}
		if n.Op == "add" {
			return [2]uint64{v[0] + k, v[1] + k}, true
		}
		return [2]uint64{v[0] * k, v[1] * k}, true
	}
	v, ok := values(x)
	return ok && v[0]&mask == v[0] && v[1]&mask == v[1]
}

func (b *vgBuilder) isZero(x int32) bool {
	n := &b.g.Nodes[x]
	return n.Op == "const" && n.Imm == 0
}

func worldText(world bool) string {
	if world {
		return "w"
	}
	return ""
}

// gamma is the node choosing t when the 0/1 condition c holds. A choice
// between one value is that value (a trivial phi), so a value read
// through joins it reaches on every path meets the value read where it
// was written. A negated comparison selects the other way round, so
// both forms meet.
//
// In LLVM graphs, x86's absolute value, neg then cmovs, choosing x when
// −x < 0 and −x otherwise, is the MIR's choice of −x when x < 0 and x
// otherwise: the two agree at every x (both are x at 0 and at −2⁶³).
// And a choice between two constants is arithmetic on the condition.
func (b *vgBuilder) gamma(c, t, f int32, world bool) int32 {
	if t == f {
		return t
	}
	if k, ok := b.constantNode(c); ok {
		if k != 0 {
			return t
		}
		return f
	}
	if n := &b.g.Nodes[c]; n.Op == "xor" && len(n.Kids) == 2 && b.isOne(n.Kids[1]) && b.isCompare(n.Kids[0]) {
		c, t, f = n.Kids[0], f, t
	}
	if b.llvm && !world {
		if n := &b.g.Nodes[c]; n.Op == "setlt" && len(n.Kids) == 2 && b.isZero(n.Kids[1]) && n.Kids[0] == f {
			if m := &b.g.Nodes[f]; m.Op == "sub" && len(m.Kids) == 2 && b.isZero(m.Kids[0]) && m.Kids[1] == t {
				c, t, f = b.op("setlt", t, n.Kids[1]), f, t
			}
		}
		for i, arm := range [2]int32{t, f} {
			// One arm the other plus a constant k: the choice adds the
			// choice of k and 0 to the other (AArch64's csel of a
			// pointer and the pointer advanced).
			other := [2]int32{f, t}[i]
			if n := &b.g.Nodes[arm]; n.Op == "add" && len(n.Kids) == 2 && n.Kids[0] == other && b.g.Nodes[n.Kids[1]].Op == "const" {
				if i == 0 {
					return b.op("add", other, b.gamma(c, n.Kids[1], b.konst(0), false))
				}
				return b.op("add", other, b.gamma(c, b.konst(0), n.Kids[1], false))
			}
		}
		if nt, nf := &b.g.Nodes[t], &b.g.Nodes[f]; nt.Op == "add" && nf.Op == "add" && len(nt.Kids) == 2 && len(nf.Kids) == 2 &&
			nt.Kids[1] == nf.Kids[1] && b.g.Nodes[nt.Kids[1]].Op == "const" {
			// Both arms add one constant: the choice adds it after.
			return b.op("add", b.gamma(c, nt.Kids[0], nf.Kids[0], false), nt.Kids[1])
		}
		if nt, nf := &b.g.Nodes[t], &b.g.Nodes[f]; nt.Op == "const" && nf.Op == "const" && b.isBoolNode(c) {
			// A choice of two constants by a 0/1 condition is f + c·(t − f),
			// as llc computes it from setcc.
			v := c
			if d := nt.Imm - nf.Imm; d != 1 {
				v = b.op("mul", c, b.konst(d))
			}
			if nf.Imm != 0 {
				v = b.op("add", v, f)
			}
			return v
		}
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
	case b.isOne(x), b.isZero(y):
		return y
	case b.isOne(y), b.isZero(x):
		return x
	}
	return b.op("and", x, y)
}

// anyOf is the disjunction of conds in the order of their shapes (ties
// in the given order), or 0 when there are none. The two edges of one
// branch, R ∧ a and R ∧ ¬a, join into R first, so reaching a block
// through both arms of a branch is reaching the branch.
func (b *vgBuilder) anyOf(conds []int32) int32 {
	conds = slices.DeleteFunc(conds, b.isZero)
	if len(conds) == 0 {
		return b.konst(0)
	}
	for joined := true; joined && len(conds) > 1; {
		joined = false
	pairs:
		for i := range conds {
			for j := i + 1; j < len(conds); j++ {
				if _, guard, ok := b.branchOf(conds[i], conds[j]); ok {
					if guard < 0 {
						guard = b.konst(1)
					}
					conds[i] = guard
					conds = slices.Delete(conds, j, j+1)
					joined = true
					break pairs
				}
			}
		}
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
// pending, and they close a cycle), and the two operands of a
// commutative operation (vg.CommutedPair) in shape order, so an encoder
// that swaps them (x86's two-operand add into the second source's
// register) keeps the shape. A world (or memory) contributes only that it
// is one: a pass that removes an effect (a dead allocation and its
// stores) leaves every world after it different, and the values read
// from them keep their shapes. Corresponding values of the two functions
// of a proof have equal shapes, so ordering by shape orders them alike.
func (b *vgBuilder) shape(x int32) uint64 { return b.shapeOf(x, &b.shapes, "mu") }

// coarseShape is shape with every eta, like every mu, contributing only
// its depth and kind: the shape of a value as it leaves its loops, which
// two programs whose loops differ (llc's strength reduction) share where
// they compute it alike outside the loops.
func (b *vgBuilder) coarseShape(x int32) uint64 { return b.shapeOf(x, &b.coarse, "eta") }

// shapeOf computes shape, memoized in memo, with the operands of mu
// nodes and of opaque nodes left out.
func (b *vgBuilder) shapeOf(x int32, memo *[]uint64, opaque string) uint64 {
	if int(x) < len(*memo) && (*memo)[x] != 0 {
		return (*memo)[x]
	}
	n := &b.g.Nodes[x]
	if n.Op == "world0" || n.Op == "proj" && n.Imm == 1 || n.Op == "slotstore" || n.Text == "w" {
		return worldShape
	}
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
	if n.Op != "mu" && n.Op != opaque {
		pair := vg.CommutedPair(n.Op, len(n.Kids))
		for i := 0; i < len(n.Kids); i++ {
			if i == pair {
				s, t := b.shapeOf(n.Kids[i], memo, opaque), b.shapeOf(n.Kids[i+1], memo, opaque)
				mix(min(s, t))
				mix(max(s, t))
				i++
				continue
			}
			mix(b.shapeOf(n.Kids[i], memo, opaque))
		}
	}
	h |= 1
	if int(x) >= len(*memo) {
		*memo = append(*memo, make([]uint64, len(b.g.Nodes)-len(*memo))...)
	}
	(*memo)[x] = h
	return h
}

// worldShape is the shape of every world.
const worldShape = 3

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
	switch {
	case b.isZero(x):
		return b.konst(1)
	case b.isOne(x):
		return b.konst(0)
	}
	return b.op("xor", x, b.konst(1))
}

// compare is the 0/1 node of x c y, normalized to seteq and setlt (with
// swapped operands and negation), so every way of writing a comparison
// (an encoder swaps operands and inverts branches) meets in one node. A
// 0/1 value tested against zero is itself, so a branch on a comparison's
// result meets the branch on the comparison.
func (b *vgBuilder) compare(c Cond, x, y int32) int32 {
	if u, ok := b.constantNode(x); ok {
		var v uint64
		if c != CondNZ {
			v, ok = b.constantNode(y)
		}
		if ok {
			// A comparison of constants is its outcome: a reference
			// lowering's check of a constant operand meets the code
			// that omits it.
			if c.Holds(u, v) {
				return b.konst(1)
			}
			return b.konst(0)
		}
	}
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
		return b.less(x, y)
	case CondGt:
		return b.less(y, x)
	case CondLe:
		return b.not(b.less(y, x))
	case CondGe:
		return b.not(b.less(x, y))
	case CondTestZ:
		return b.op("seteq", b.op("and", x, y), b.konst(0))
	case CondTestNZ:
		return b.not(b.op("seteq", b.op("and", x, y), b.konst(0)))
	}
	b.failed = true
	return b.konst(0)
}

// less is the 0/1 node of x < y (signed). Building the graph of the MIR
// or of llc's code (vgBuilder.llvm), a constant k < y is ¬(y < k + 1)
// (and false for the greatest k), so every order comparison against a
// constant has it second, however the code wrote it.
func (b *vgBuilder) less(x, y int32) int32 {
	if b.llvm {
		if k, ok := b.constantNode(x); ok {
			if _, ok := b.constantNode(y); !ok {
				if k == 1<<63-1 {
					return b.konst(0)
				}
				return b.not(b.op("setlt", y, b.konst(k+1)))
			}
		}
	}
	return b.op("setlt", x, y)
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
		return b.lift(b.readEnd(reg, path.origin), b.cfg.loopOf[path.origin], -1, sortOf(reg))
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
				return b.lift(b.valueAtEnd(in, path.origin), b.cfg.loopOf[path.origin], -1, sortValue)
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
	memory := func() int32 { return readReg(memoryReg) }
	read := func(v Value) int32 {
		switch v.Kind {
		case Immediate:
			return b.konst(v.Imm)
		case VReg:
			return readReg(v.ID)
		case StackSlot:
			return b.op("slotload", memory(), b.konst(uint64(v.ID)))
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
	insts := blk.Insts
	if slices.ContainsFunc(insts, func(in Inst) bool { return in.Op == OpFreeTop }) {
		// A release is the arena reset the regions stage lowers it to,
		// over registers past the function's.
		next := maxVReg(fn)
		insts = expandFreeTops(insts, func() Value {
			next++
			return regValue(next)
		})
	}
	var scratch [32]int
	for ii := range insts {
		if b.failed {
			return
		}
		inst := &insts[ii]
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
		case inst.Op == OpFuncAddr:
			// A function's code address, likewise. An indirect call
			// through it is a world effect ("calli", the default below):
			// a call to an unknown function, with its declared row.
			val = b.add("funcaddr", 0, inst.Target)
		case inst.Op == OpFrameAddr:
			// A word of the activation's frame: one address for the
			// whole activation.
			val = b.add("frameaddr", inst.B.Imm, "")
		case inst.Op == OpArgv:
			// The argument block's address: fixed for the whole run.
			val = b.add("argv", 0, "")
		case inst.Op == OpSelect:
			val = b.gamma(b.cond(inst.Cmp, inst.A, inst.B, read), read(inst.C), read(inst.D), false)
		case inst.Op == OpLoad || inst.Op == OpLoadByte:
			// A load reads the memory and leaves it unchanged: MIR loads
			// address valid memory (DCE deletes unused ones), so two
			// loads of one address with no write between are equal.
			a, i := readEffect(inst.A), readEffect(inst.B)
			if inst.Op == OpLoadByte {
				a, i = b.byteAddress(a, i)
			} else {
				a, i = b.wordAddress(a, i)
				b.wordAddressHint(a, i)
			}
			val = b.load(inst.Op, memory(), a, i)
		case b.tsoGet(inst):
			val = b.load(OpLoad, memory(), readEffect(inst.Args[0]), readEffect(inst.Args[1]))
		case inst.Op == OpCall && !b.effect(inst):
			s, _ := b.valueCall(inst)
			var small [8]int32
			kids := small[:0]
			op := "callv"
			if s.reads {
				op = "callr"
				kids = append(kids, memory())
			}
			for _, v := range inst.Args {
				kids = append(kids, read(v))
			}
			val = b.add(op, 0, inst.Target, kids...)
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
			// A division writes no memory (vg.MemoryNeutral).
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
			if inst.Op == OpStore {
				kids[1], kids[2] = b.wordAddress(kids[1], kids[2])
				b.wordAddressHint(kids[1], kids[2])
			}
			if inst.Op == OpStoreByte {
				kids[1], kids[2] = b.byteAddress(kids[1], kids[2])
				// Only the value's low byte is stored.
				kids[3] = b.op("and", kids[3], b.konst(255))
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
			imm := b.callImm(inst)
			if op == OpCall && imm>>63 != 0 {
				// A summarized call's first unused operand lists the
				// arguments its callee may retain (vg calls.go).
				kids[1] = b.konst(b.calls[inst.Target].retains)
			}
			if op == OpAtomic && isRuntimeFunction(b.fn.Name) {
				// The runtime's atomics are the output lock, which
				// hands plain words (the output buffers) from thread to
				// thread: Imm 1 keeps every load of a word another
				// thread may write after them (vg forwardAtomic).
				imm = 1
			}
			eff := b.add(op.String(), imm, inst.Target, kids...)
			cur[worldReg] = b.add("proj", 1, "", eff)
			if !vg.MemoryNeutral(op.String(), imm, inst.Target) {
				cur[memoryReg] = cur[worldReg]
			}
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
			cur[memoryReg] = cur[worldReg]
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
		return b.op("slotload", b.readEnd(memoryReg, p), b.konst(uint64(v.ID)))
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

// start is the value of reg at function entry: the initial world (and
// memory), else 0 for virtual registers and, for allocated code, the
// register's own entry value.
func (b *vgBuilder) start(reg int) int32 {
	switch {
	case reg == worldReg || reg == memoryReg:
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
// replaced. Allocated and lifted code split alike: one exit block
// reached from two edges is otherwise one event whose world is a gamma
// on one edge's condition, which the order of the predecessors picks,
// and the two orders agree only where the conditions are disjoint, a
// fact the prover cannot derive from conditions leaving loops.
func (b *vgBuilder) splitsExit(bi int) bool {
	return b.cfg.loopOf[bi] < 0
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
	mu := b.g.Placeholder("mu", uint64(loop.depth), worldText(sortOf(in.reg) != sortValue))
	b.patches = append(b.patches, vgPatch{mu: mu, init: init, loop: l, incoming: in})
	return mu
}

// incomingValue is the value e brings to the join: the phi's operand
// from e.direct, or the register, read at the end of e.from.
func (b *vgBuilder) incomingValue(in vgIncoming, e vgEdge) int32 {
	if in.phi != nil {
		return b.valueAtEnd(in.phi[e.direct], e.from)
	}
	return b.readEnd(in.reg, e.from)
}

// vgEdge is a control edge from → via that reaches the joining block
// through the empty forwarding blocks from via to direct, its
// predecessor (via = direct = the predecessor for a direct edge).
type vgEdge struct{ from, via, direct int }

// forwards reports whether block p only passes control on in context
// ctx: no instructions, an unconditional branch, not the entry or a loop
// header. Its values at the end are its values at the start, the join of
// its predecessors'.
func (b *vgBuilder) forwards(p, ctx int) bool {
	blk := &b.fn.Blocks[p]
	return p != 0 && len(blk.Insts) == 0 && blk.Term.Kind == TermBranch && b.cfg.loopOf[p] == ctx &&
		b.header(p) < 0 && len(b.blocks[p].preds) > 0
}

// edges lists the edges into preds' successor bi in context ctx with
// every forwarding predecessor replaced by the edges into it, ordered by
// source label and branch side. A join over a forwarding block is the
// join over its edges, and exactly one edge was taken, so the flattened
// list denotes the same choice; flattening makes it independent of
// whether control passes through forwarding blocks, which CFG
// simplification removes, inserts and redirects edges around.
func (b *vgBuilder) edges(bi int, preds []int, ctx int) []vgEdge {
	out := make([]vgEdge, 0, len(preds))
	var walk func(p, via, direct int)
	walk = func(p, via, direct int) {
		if !b.forwards(p, ctx) {
			out = append(out, vgEdge{from: p, via: via, direct: direct})
			return
		}
		for _, q := range b.blocks[p].preds {
			walk(q, p, direct)
		}
	}
	for _, p := range preds {
		walk(p, bi, p)
	}
	slices.SortStableFunc(out, func(x, y vgEdge) int {
		if c := b.compareLabels(x.from, y.from); c != 0 {
			return c
		}
		return cmp.Compare(b.side(x), b.side(y))
	})
	return out
}

// side is 0 when e leaves its source by the Then side of a branch, 1 by
// the Else side.
func (b *vgBuilder) side(e vgEdge) int {
	if t := &b.fn.Blocks[e.from].Term; t.Kind == TermIf && b.cfg.index[t.Then] != e.via {
		return 1
	}
	return 0
}

// join merges the values of preds at the start of bi in context ctx.
func (b *vgBuilder) join(bi int, preds []int, ctx int, in vgIncoming) int32 {
	sort := sortOf(in.reg)
	world := sort != sortValue
	edges := b.edges(bi, preds, ctx)
	if len(edges) == 1 {
		e := edges[0]
		return b.lift(b.incomingValue(in, e), b.cfg.loopOf[e.from], ctx, sort)
	}
	type arm = vgArm
	var small [4]arm
	arms := small[:0]
	for k, e := range edges {
		c := b.liftCond(b.edgeCond(e.from, e.via), b.cfg.loopOf[e.from], ctx)
		arms = append(arms, arm{cond: c, val: b.lift(b.incomingValue(in, e), b.cfg.loopOf[e.from], ctx, sort), shape: b.shape(c), edge: k})
	}
	// An edge whose condition is constantly false is never taken.
	dead := func(a arm) bool { return b.isZero(a.cond) }
	if slices.ContainsFunc(arms, dead) && !slices.ContainsFunc(arms, func(a arm) bool { return !dead(a) }) {
		arms = arms[:1]
	} else {
		arms = slices.DeleteFunc(arms, dead)
	}
	if len(arms) == 1 {
		return arms[0].val
	}
	if len(arms) == 2 {
		// The two edges of one branch (R ∧ a and R ∧ ¬a) meet: within
		// the block, which only runs under R, the value is chosen by a
		// alone, as in gated SSA. The value where the block does not run
		// is never observed (a chain's last arm is such a default too),
		// so control-flow shapes that test R differently meet.
		if a, _, ok := b.branchOf(arms[0].cond, arms[1].cond); ok {
			return b.gamma(a, arms[0].val, arms[1].val, world)
		}
		if a, _, ok := b.branchOf(arms[1].cond, arms[0].cond); ok {
			return b.gamma(a, arms[1].val, arms[0].val, world)
		}
		// Arms reached from the two sides of the branch that dominates
		// the block, through other blocks (loops among them): the side
		// the dominator took last chooses the arm, as in gated SSA. The
		// arms' own conditions describe the paths and differ between
		// programs that rewrite the code on them (strip-mined against
		// vectorized loops), which would order the arms differently.
		if !b.llvm {
			if a, first, ok := b.dominatingBranch(bi, ctx, edges[arms[0].edge], edges[arms[1].edge]); ok {
				t, f := arms[0].val, arms[1].val
				if first != 0 {
					t, f = f, t
				}
				return b.gamma(a, t, f, world)
			}
		}
	}
	if b.llvm {
		// In LLVM graphs, two arms of one branch, R ∧ a and R ∧ ¬a, are
		// one arm R choosing by a: gamma(R ∧ a, x, gamma(R ∧ ¬a, y, z))
		// is gamma(R, gamma(a, x, y), z) wherever the conditions are
		// 0/1. Of the arms left, exactly one holds wherever the block
		// runs, and the value where it does not is never observed (as
		// above), so three or more are a choice (vg/choice.go), whose
		// pairs form a set: llc's strength reduction rewrites loops, so
		// the conditions leaving them have shapes the two programs do
		// not share, and a gamma chain sorted by them need not meet.
		// Two arms form a gamma ordered by their conditions' shapes
		// outside loops (coarseShape), which they share.
		for folded := true; folded && len(arms) > 2; {
			folded = false
		pairs:
			for i := range arms {
				for j := range arms {
					if i == j {
						continue
					}
					if a, guard, ok := b.branchOf(arms[i].cond, arms[j].cond); ok && guard >= 0 {
						arms[i] = arm{cond: guard, val: b.gamma(a, arms[i].val, arms[j].val, world), shape: b.shape(guard)}
						arms = slices.Delete(arms, j, j+1)
						folded = true
						break pairs
					}
				}
			}
		}
		slices.SortStableFunc(arms, func(x, y arm) int {
			return cmp.Or(cmp.Compare(b.coarseShape(x.cond), b.coarseShape(y.cond)), cmp.Compare(x.shape, y.shape))
		})
		if len(arms) > 2 {
			kids := make([]int32, 0, 2*len(arms))
			for _, a := range arms {
				kids = append(kids, a.cond, a.val)
			}
			return b.add("choice", 0, worldText(world), kids...)
		}
	} else {
		if len(arms) > 2 {
			if r, ok := b.gated(arms, edges, ctx, world, -1); ok {
				return r
			}
		}
		// Arms in the order of their conditions' shapes (ties in edge
		// order), so a join keeps its gamma chain when blocks are
		// renamed, reordered or threaded.
		slices.SortStableFunc(arms, func(x, y arm) int { return cmp.Compare(x.shape, y.shape) })
	}
	r := arms[len(arms)-1].val
	for k := len(arms) - 2; k >= 0; k-- {
		r = b.gamma(arms[k].cond, arms[k].val, r, world)
	}
	return r
}

// vgArm is one incoming edge of a join: the condition under which it is
// taken (from the entry, in the join's context), the value it brings, the
// condition's shape, and its index in the join's edges.
type vgArm struct {
	cond, val int32
	shape     uint64
	edge      int
}

// gated builds the gamma tree choosing among arms by the branches that
// decide which edge into the block was taken, as gated SSA does: the
// nearest common dominator d of the arms' sources branches on a
// (branchSides), and the arms from each side of d are the gamma's arms on
// a, chosen among recursively. Unlike the arms' conditions, which describe
// the paths from the entry and differ between programs that rewrite code
// on them (strip-mined against vectorized loops), the tree depends only on
// the branches between d and the block, which such programs share, so
// their joins meet. ok is false when a source is unreachable, d is the
// enclosing call's d (above) again, or d does not decide every arm.
func (b *vgBuilder) gated(arms []vgArm, edges []vgEdge, ctx int, world bool, above int) (int32, bool) {
	if len(arms) == 1 {
		return arms[0].val, true
	}
	d := edges[arms[0].edge].from
	for _, x := range arms {
		s := edges[x.edge].from
		if !b.cfg.reachable(s) {
			return 0, false
		}
		for !b.cfg.dominates(d, s) {
			d = b.cfg.idom[d]
		}
	}
	if d == above {
		return 0, false
	}
	es := make([]vgEdge, len(arms))
	for k, x := range arms {
		es[k] = edges[x.edge]
	}
	a, sides, ok := b.branchSides(d, ctx, es)
	if !ok {
		return 0, false
	}
	var then, other []vgArm
	for k, x := range arms {
		if sides[k] == 0 {
			then = append(then, x)
		} else {
			other = append(other, x)
		}
	}
	if len(then) == 0 || len(other) == 0 {
		return 0, false
	}
	t, ok := b.gated(then, edges, ctx, world, d)
	if !ok {
		return 0, false
	}
	f, ok := b.gated(other, edges, ctx, world, d)
	if !ok {
		return 0, false
	}
	return b.gamma(a, t, f, world), true
}

// dominatingBranch returns the condition a of the branch d nearest bi
// among its dominators (the blocks between end in unconditional jumps),
// and which of edges e0 and e1 (0 or 1) comes from its Then side, when
// each comes from a different side (branchSides). Jumps between d and bi
// do not change the branch: a block merged into its jump's target, or
// split at a jump, keeps it.
func (b *vgBuilder) dominatingBranch(bi, ctx int, e0, e1 vgEdge) (a int32, first int, ok bool) {
	d := b.cfg.idom[bi]
	for d > 0 && d != bi && b.fn.Blocks[d].Term.Kind == TermBranch {
		bi, d = d, b.cfg.idom[d]
	}
	if d < 0 || d == bi {
		return 0, 0, false
	}
	a, sides, ok := b.branchSides(d, ctx, []vgEdge{e0, e1})
	if !ok || sides[0] == sides[1] {
		return 0, 0, false
	}
	return a, sides[0], true
}

// branchSides returns the condition a of block d's two-way branch and the
// side of it (0 Then, 1 Else) each edge comes from, when each comes from
// one side only: its source is d itself, leaving by that side, or is
// reached from that side's successor and not from the other's without
// passing d again. d must run once per iteration of ctx (it is in no loop
// nested there), so the last time d ran before the edge was taken, in its
// iteration, it took the side the edge comes from, and a then held (Then)
// or did not (Else).
func (b *vgBuilder) branchSides(d, ctx int, es []vgEdge) (a int32, sides []int, ok bool) {
	if b.cfg.loopOf[d] != ctx {
		return 0, nil, false
	}
	term := &b.fn.Blocks[d].Term
	if term.Kind != TermIf || term.Then == term.Else {
		return 0, nil, false
	}
	succ := [2]int{b.cfg.index[term.Then], b.cfg.index[term.Else]}
	if succ[0] == d || succ[1] == d {
		return 0, nil, false
	}
	// reached[s][x]: block x is reached from succ[s] without passing d.
	var reached [2][]bool
	for s := range succ {
		seen := make([]bool, len(b.fn.Blocks))
		stack := []int{succ[s]}
		seen[succ[s]] = true
		for len(stack) > 0 {
			x := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for _, y := range b.cfg.succ[x] {
				if y != d && !seen[y] {
					seen[y] = true
					stack = append(stack, y)
				}
			}
		}
		reached[s] = seen
	}
	sides = make([]int, len(es))
	for k, e := range es {
		switch in0, in1 := reached[0][e.from], reached[1][e.from]; {
		case e.from == d:
			sides[k] = b.side(e)
		case in0 && !in1:
			sides[k] = 0
		case in1 && !in0:
			sides[k] = 1
		default:
			return 0, nil, false
		}
	}
	a, _, ok = b.branchOf(b.edgeCond(d, succ[0]), b.edgeCond(d, succ[1]))
	return a, sides, ok
}

// branchOf returns a when the conditions are R ∧ a and R ∧ ¬a for one R
// (possibly 1): the two edges of one branch on a. guard is R, or -1 for
// 1.
func (b *vgBuilder) branchOf(c1, c2 int32) (a, guard int32, ok bool) {
	split := func(c int32) [2][2]int32 {
		if n := &b.g.Nodes[c]; n.Op == "and" && len(n.Kids) == 2 {
			return [2][2]int32{{n.Kids[0], n.Kids[1]}, {n.Kids[1], n.Kids[0]}}
		}
		return [2][2]int32{{-1, c}, {-1, c}}
	}
	for _, x := range split(c1) {
		for _, y := range split(c2) {
			if x[0] == y[0] && b.negation(x[1], y[1]) {
				return x[1], x[0], true
			}
		}
	}
	return 0, 0, false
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

// lift carries v, of sort sort, from loop context from out to the
// enclosing context to, through one eta per loop left.
func (b *vgBuilder) lift(v int32, from, to int, sort vgSort) int32 {
	for l := from; l != to; l = b.cfg.loops[l].parent {
		if l < 0 {
			b.failed = true
			return v
		}
		v = b.eta(l, v, sort)
	}
	return v
}

// eta is the value of v, of sort sort, at the exit of loop l: eta(depth;
// exitAny(l), v). A plain value or memory invariant in the loop is itself
// (vgSort). In LLVM graphs a constant v adds is added after the exit, so
// a value and the value offset from it (an array and its block) meet as
// one plus a constant.
func (b *vgBuilder) eta(l int, v int32, sort vgSort) int32 {
	d := uint64(b.cfg.loops[l].depth)
	if sort != sortWorld && !b.variant(d, v) {
		return v
	}
	if b.llvm && sort == sortValue {
		if n := &b.g.Nodes[v]; n.Op == "add" && len(n.Kids) == 2 {
			if k := &b.g.Nodes[n.Kids[1]]; k.Op == "const" {
				return b.op("add", b.eta(l, n.Kids[0], sortValue), n.Kids[1])
			}
		}
	}
	return b.add("eta", d, worldText(sort != sortValue), b.exitAny(l), v)
}

// variant reports whether node x varies in a loop at depth d: whether a
// mu of depth d or deeper is reachable from it other than through an
// eta of depth d (vg's variance, with the mus of nested loops, whose
// operands may still be pending, taken as variant). A mu of a shallower
// depth is an enclosing loop's value, which a loop at depth d reads as
// one value throughout.
func (b *vgBuilder) variant(d uint64, x int32) bool {
	if b.variance == nil {
		b.variance = map[uint64][]int8{}
	}
	memo := b.variance[d]
	var walk func(x int32) bool
	walk = func(x int32) bool {
		if int(x) < len(memo) && memo[x] != 0 {
			return memo[x] == 2
		}
		n := &b.g.Nodes[x]
		v := false
		switch {
		case n.Op == "mu":
			v = n.Imm >= d
		case n.Op == "eta" && n.Imm == d:
		default:
			for _, k := range n.Kids {
				if walk(k) {
					v = true
					break
				}
			}
		}
		if int(x) >= len(memo) {
			memo = append(memo, make([]int8, len(b.g.Nodes)-len(memo))...)
		}
		memo[x] = 1
		if v {
			memo[x] = 2
		}
		return v
	}
	v := walk(x)
	b.variance[d] = memo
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
		c = b.and(b.entry(l), b.eta(l, c, sortValue))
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
	ctx := b.cfg.loopOf[bi]
	edges := b.edges(bi, block.preds, ctx)
	conds := make([]int32, 0, len(edges))
	for _, e := range edges {
		conds = append(conds, b.liftCond(b.edgeCond(e.from, e.via), b.cfg.loopOf[e.from], ctx))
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
	for _, e := range b.edges(loop.header, cached.preds, loop.parent) {
		conds = append(conds, b.liftCond(b.edgeCond(e.from, e.via), b.cfg.loopOf[e.from], loop.parent))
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
