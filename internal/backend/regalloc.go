package backend

import (
	"fmt"
	"math/bits"
	"slices"
)

// Register allocation by iterated register coalescing (George & Appel,
// "Iterated Register Coalescing", TOPLAS 1996) on the interference graph of
// the out-of-SSA program.
//
//   - Liveness is solved per block with bit sets (backward dataflow to a
//     fixpoint in postorder), then each block is scanned backwards to add
//     interference edges. Move sources do not interfere with move
//     destinations, so copies stay coalescable.
//   - Target constraints are clobber masks: a value live across a call,
//     division or variable shift may not take a color the instruction
//     destroys. Each node therefore has its own number of usable colors K(n);
//     the simplify/coalesce tests use the node's own K, a standard
//     generalization for irregular register files (Smith, Ramsey & Holloway,
//     PLDI 2004).
//   - Coalescing uses the Briggs and George conservative tests; frozen and
//     constrained moves still bias color selection toward a partner's color.
//   - Spilled values become stack-slot operands that the encoder accesses
//     directly (all encoders keep private scratch registers), so no spill
//     temporaries or second coloring round are needed. Values defined only
//     as one constant are rematerialized as immediates instead. Spill slots
//     are themselves colored over the interference graph so non-overlapping
//     spills share a slot.
//
// Liveness uses O(B·N/64) word operations per round. Interference scans
// visit live registers in node order and skip empty words in large sets.

type raNodeState uint8

const (
	raInitial raNodeState = iota
	raSimplify
	raFreeze
	raSpill
	raSpilled
	raCoalesced
	raColored
	raSelect
)

type raMoveState uint8

const (
	raMoveWorklist raMoveState = iota
	raMoveActive
	raMoveCoalesced
	raMoveConstrained
	raMoveFrozen
)

type raMove struct {
	dst, src int
	freq     float64 // estimated executions of the copy
	state    raMoveState
}

type allocator struct {
	fn   *Function
	rf   *regFile
	sigs map[string]Signature // every callee's calling convention

	denseNode  []int       // virtual register -> one-based node
	sparseNode map[int]int // IDs outside the dense range
	n          int

	adj       bitset                   // flat triangle for small graphs
	adjTiles  []*[raAdjTileSize]uint32 // lower triangle of lazily allocated tiles
	adjList   [][]int
	edgeLog   *raEdgeLog // only while building packed adjacency rows
	degree    []int
	forbidden []uint64
	hints     [][]int
	cost      []float64
	remat     []uint64
	rematOK   []bool

	moves    []raMove
	moveList [][]int
	float    []bool  // the node lives in the floating-point register class
	tied     [][]int // operands whose register the definition may reuse

	state      []raNodeState
	alias      []int
	color      []int
	selectStk  []int
	simplifyWL []int
	freezeWL   []int
	spillWL    []int
	moveWL     []int
}

// Allocate assigns registers to every function in m. On return VReg IDs are
// colors of the target register file, spilled values are StackSlot operands
// and constants that were spilled are immediates. Optimization level 4
// selects the PBQP allocator; lower levels use iterated register coalescing.
func Allocate(m *Module, opt int) (Report, error) {
	var rep Report
	if m == nil {
		return rep, fmt.Errorf("backend: allocate: nil module")
	}
	rf := regFileOf(m)
	pbqp := opt >= 4
	if pbqp {
		rep.Strategies = append(rep.Strategies, "pbqp-regalloc")
	} else {
		rep.Strategies = append(rep.Strategies, "iterated-register-coalescing")
	}
	sigs := m.signatures()
	for fi := range m.Functions {
		if err := allocateFunction(&m.Functions[fi], rf, sigs, pbqp, &rep); err != nil {
			return rep, err
		}
	}
	return rep, nil
}

// A single terminal block cannot have a loop or any live-out values.
var raTerminalCFG = cfgInfo{rpo: []int{0}, succ: [][]int{nil}, loopOf: []int{-1}}

func allocateFunction(fn *Function, rf *regFile, sigs map[string]Signature, pbqp bool, rep *Report) error {
	fn.regallocDeleted = make([][]int, len(fn.Blocks))
	a := &allocator{fn: fn, rf: rf, sigs: sigs}
	a.collectNodes()
	if a.n == 0 {
		return nil
	}
	if rf.fpAvail != 0 {
		a.assignClasses()
	}
	c := &raTerminalCFG
	if len(fn.Blocks) != 1 || fn.Blocks[0].Term.Kind == TermBranch || fn.Blocks[0].Term.Kind == TermIf {
		c = analyzeCFG(fn)
	}
	a.build(c)
	if pbqp {
		a.assignPBQP()
		return a.rewrite(rep)
	}
	a.makeWorklists()
	for {
		switch {
		case len(a.simplifyWL) > 0:
			a.simplify()
		case len(a.moveWL) > 0:
			a.coalesce()
		case len(a.freezeWL) > 0:
			a.freeze()
		case len(a.spillWL) > 0:
			a.selectSpill()
		default:
			a.assignColors()
			return a.rewrite(rep)
		}
	}
}

func (a *allocator) collectNodes() {
	// Instruction count is a cheap bound for the common compact ID
	// range. Handles left sparse by optimization need no extra array.
	length := 0
	for i := range a.fn.Blocks {
		length += len(a.fn.Blocks[i].Insts)
	}
	a.denseNode = make([]int, length)
	add := func(v *Value) {
		if v.Kind != VReg {
			return
		}
		id := v.ID
		if uint(id) < uint(len(a.denseNode)) {
			if a.denseNode[id] == 0 {
				a.n++
				a.denseNode[id] = a.n
			}
		} else if a.sparseNode[id] == 0 {
			if a.sparseNode == nil {
				a.sparseNode = make(map[int]int)
			}
			a.n++
			a.sparseNode[id] = a.n
		}
	}
	for bi := range a.fn.Blocks {
		b := &a.fn.Blocks[bi]
		for ii := range b.Insts {
			add(&b.Insts[ii].Dst)
			forEachUse(&b.Insts[ii], add)
		}
		forEachTermUse(&b.Term, add)
	}
	n := a.n
	if n <= 1024 {
		a.adj = newBitset(n * (n - 1) / 2)
	} else {
		// Keep direct indexing, but only pay for a tile's bits if there
		// is an edge in it. Most large sparse graphs touch few tiles.
		side := (n + raAdjTileSize - 1) >> raAdjTileShift
		a.adjTiles = make([]*[raAdjTileSize]uint32, side*(side+1)/2)
	}
	lists := make([][]int, 4*n)
	a.adjList, a.hints, a.moveList, a.tied = lists[:n:n], lists[n:2*n:2*n], lists[2*n:3*n:3*n], lists[3*n:]
	ints := make([]int, 3*n)
	a.degree, a.alias, a.color = ints[:n:n], ints[n:2*n:2*n], ints[2*n:]
	words := make([]uint64, 2*n)
	a.forbidden, a.remat = words[:n:n], words[n:]
	a.cost = make([]float64, n)
	a.rematOK = make([]bool, n)
	a.state = make([]raNodeState, n)
	// Reserve the usual two tied operands per definition. Small graphs
	// also get inline adjacency; larger graphs pack those rows after scanning.
	stride := 6
	if a.packsEdges() {
		stride = 2
	}
	initial := make([]int, stride*n)
	for i := range n {
		off := i * stride
		a.tied[i] = initial[off : off : off+2]
		if stride > 2 {
			a.adjList[i] = initial[off+2 : off+2 : off+stride]
		}
		a.alias[i] = i
		a.color[i] = -1
	}
}

func (a *allocator) nodeOf(v Value) int {
	if v.Kind != VReg {
		return -1
	}
	if uint(v.ID) < uint(len(a.denseNode)) {
		return a.denseNode[v.ID] - 1
	}
	return a.sparseNode[v.ID] - 1
}

const (
	raAdjTileShift = 5
	raAdjTileSize  = 1 << raAdjTileShift
	raAdjTileMask  = raAdjTileSize - 1
)

// raTileIndex takes ordered endpoints and includes the diagonal tiles.
func raTileIndex(hi, lo int) int {
	row := hi >> raAdjTileShift
	return row*(row+1)/2 + (lo >> raAdjTileShift)
}

func (a *allocator) adjacent(u, v int) bool {
	hi, lo := max(u, v), min(u, v)
	if a.adjTiles == nil {
		return a.adj.has(hi*(hi-1)/2 + lo)
	}
	tile := a.adjTiles[raTileIndex(hi, lo)]
	return tile != nil && tile[hi&raAdjTileMask]&(uint32(1)<<(lo&raAdjTileMask)) != 0
}

const raEdgePageSize = 1024

// raEdgeLog records each new undirected edge once, in insertion order.
// Chunking avoids recopying the log as it grows. Each endpoint fits in 16 bits.
type raEdgeLog struct {
	pages []*[raEdgePageSize]uint32
	count int
}

func (a *allocator) packsEdges() bool {
	return a.n >= 64 && a.n <= 1<<16
}

func (e *raEdgeLog) append(u, v int) {
	page, off := e.count/raEdgePageSize, e.count%raEdgePageSize
	if off == 0 {
		e.pages = append(e.pages, new([raEdgePageSize]uint32))
	}
	e.pages[page][off] = uint32(u)<<16 | uint32(v)
	e.count++
}

func (a *allocator) finishEdges() {
	e := a.edgeLog
	a.edgeLog = nil
	reserveRows(a.adjList, a.degree, make([]int, 2*e.count))
	// Keep the original neighbor order: it determines the order in which
	// simplify and coalesce queue newly eligible nodes.
	for i, page := range e.pages {
		for _, pair := range page[:min(raEdgePageSize, e.count-i*raEdgePageSize)] {
			u, v := int(pair>>16), int(uint16(pair))
			a.adjList[u] = append(a.adjList[u], v)
			a.adjList[v] = append(a.adjList[v], u)
		}
	}
}

func (a *allocator) addEdge(u, v int) {
	if u == v {
		return
	}
	hi, lo := max(u, v), min(u, v)
	if a.adjTiles == nil {
		i := hi*(hi-1)/2 + lo
		word, bit := &a.adj[i>>6], uint64(1)<<(i&63)
		if *word&bit != 0 {
			return
		}
		*word |= bit
	} else {
		i := raTileIndex(hi, lo)
		tile := a.adjTiles[i]
		if tile == nil {
			tile = new([raAdjTileSize]uint32)
			a.adjTiles[i] = tile
		}
		word, bit := &tile[hi&raAdjTileMask], uint32(1)<<(lo&raAdjTileMask)
		if *word&bit != 0 {
			return
		}
		*word |= bit
	}
	if a.edgeLog != nil {
		a.edgeLog.append(u, v)
	} else {
		a.adjList[u] = append(a.adjList[u], v)
		a.adjList[v] = append(a.adjList[v], u)
	}
	a.degree[u]++
	a.degree[v]++
}

func (a *allocator) hint(n, color int) {
	if n >= 0 && color >= 0 {
		a.hints[n] = append(a.hints[n], color)
	}
}

// floatResult reports whether op produces a binary64 value.
func floatResult(op Opcode) bool {
	return op >= OpFAdd && op <= OpFSqrt || op == OpIntToFloat
}

// floatOperand reports whether inst reads operand v as a binary64.
func floatOperand(inst *Inst, v *Value) bool {
	if !isFloatOp(inst.Op) || inst.Op == OpIntToFloat {
		return false
	}
	return v == &inst.A || v == &inst.B && !isUnaryFloatOp(inst.Op)
}

// assignClasses puts in the floating-point class every value that only
// floating-point operations (or moves) define and only floating-point
// operations (or moves) read, so binary64 arithmetic stays in FP
// registers; other values stay in general-purpose registers. A word load
// (OpLoad) and the stored word of an OpStore fit either class (the
// encoders load and store FP registers directly): a value only loads
// define is FP when it is read as a float, and an FP value is stored
// without leaving its register. Parameters,
// call results and call arguments of class ClassFloat, and the returned
// value of a function whose result is, count as floating-point
// definitions and uses: they arrive and leave in FP argument registers.
// A value defined only by moves joins the class of its sources. Each
// class forbids the other's colors, so allocation, coalescing and
// spilling work per class unchanged.
func (a *allocator) assignClasses() {
	a.float = make([]bool, a.n)
	ok := make([]bool, a.n)     // every definition and use fits the FP class
	direct := make([]bool, a.n) // some definition is an FP operation
	movOnly := make([]bool, a.n)
	loadOnly := make([]bool, a.n) // every definition is a word load
	fpUse := make([]bool, a.n)    // some use reads it as a float
	for i := range ok {
		ok[i], movOnly[i], loadOnly[i] = true, true, true
	}
	var movSrc [][2]int // (dst, src) node pairs of register moves
	for bi := range a.fn.Blocks {
		b := &a.fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			var callee Signature
			if isCall(inst.Op) {
				callee, _ = callSig(a.sigs, inst)
			}
			if d := a.nodeOf(inst.Dst); d >= 0 {
				if inst.Op != OpLoad {
					loadOnly[d] = false
				}
				switch {
				case inst.Op == OpLoad:
					movOnly[d] = false
				case floatResult(inst.Op),
					inst.Op == OpLoadParam && a.fn.paramClass(inst.B.Imm) == ClassFloat,
					isCall(inst.Op) && callee.Result == ClassFloat:
					direct[d], movOnly[d] = true, false
				case inst.Op == OpMov:
					if s := a.nodeOf(inst.A); s >= 0 {
						movSrc = append(movSrc, [2]int{d, s})
					}
				default:
					ok[d], movOnly[d] = false, false
				}
			}
			if isCall(inst.Op) {
				if n := a.nodeOf(inst.A); n >= 0 {
					ok[n] = false // an indirect call's code address
				}
				for i := range inst.Args {
					n := a.nodeOf(inst.Args[i])
					switch {
					case n < 0:
					case i < len(callee.Params) && callee.Params[i] == ClassFloat:
						fpUse[n] = true
					default:
						ok[n] = false
					}
				}
				continue
			}
			forEachUse(inst, func(v *Value) {
				n := a.nodeOf(*v)
				switch {
				case n < 0, inst.Op == OpMov, inst.Op == OpStore && v == &inst.C:
				case floatOperand(inst, v):
					fpUse[n] = true
				default:
					ok[n] = false
				}
			})
		}
		returnsFloat := b.Term.Kind == TermReturn && a.fn.Result == ClassFloat
		forEachTermUse(&b.Term, func(v *Value) {
			n := a.nodeOf(*v)
			switch {
			case n < 0:
			case returnsFloat && v == &b.Term.Value:
				fpUse[n] = true
			default:
				ok[n] = false
			}
		})
	}
	for n := range a.float {
		a.float[n] = ok[n] && (direct[n] || loadOnly[n] && fpUse[n])
	}
	// A move-only value is FP when all its register sources are (a
	// constant source fits either class) and one is.
	for changed := true; changed; {
		changed = false
		fromFP := make([]int, a.n)
		fromInt := make([]bool, a.n)
		for _, m := range movSrc {
			if a.float[m[1]] {
				fromFP[m[0]]++
			} else {
				fromInt[m[0]] = true
			}
		}
		for n := range a.float {
			if !a.float[n] && ok[n] && movOnly[n] && fromFP[n] > 0 && !fromInt[n] {
				a.float[n], changed = true, true
			}
		}
	}
	gpr := a.rf.avail &^ a.rf.fpAvail
	for n, f := range a.float {
		if f {
			a.forbidden[n] |= gpr
		} else {
			a.forbidden[n] |= a.rf.fpAvail
		}
	}
}

// clobberOf returns the colors an instruction destroys.
func (a *allocator) clobberOf(inst *Inst) uint64 { return clobberMask(a.rf, inst) }

// clobberMask returns the colors of rf that inst destroys.
func clobberMask(rf *regFile, inst *Inst) uint64 {
	switch inst.Op {
	case OpCall, OpCallIndirect:
		return rf.callerSaved
	case OpDiv, OpMod, OpMulHi, OpUMulHi:
		return rf.divClobber
	case OpShl, OpSar:
		if inst.B.Kind != Immediate {
			return rf.shiftClobber
		}
	case OpSys, OpSpawn, OpJoin:
		return rf.callerSaved // system calls destroy the argument registers
	case OpAtomic:
		return rf.atomicClobber
	case OpVector:
		return rf.vectorClobber
	}
	if isSetOp(inst.Op) {
		return rf.setClobber
	}
	return 0
}

// liveIn starts each reachable block with its upward-exposed uses and
// propagates additional live registers from successors until stable.
// The rows are packed in reverse postorder.
func (a *allocator) liveIn(c *cfgInfo, words int) bitset {
	if len(c.rpo) == 0 || len(c.rpo) == 1 && len(c.succ[0]) == 0 {
		return nil
	}
	n := len(c.rpo) * words
	data := make(bitset, 2*n)
	in, defs := data[:n], data[n:]
	for i, bi := range c.rpo {
		use, def := in[i*words:(i+1)*words], defs[i*words:(i+1)*words]
		b := &a.fn.Blocks[bi]
		read := func(v *Value) {
			if n := a.nodeOf(*v); n >= 0 && !def.has(n) {
				use.set(n)
			}
		}
		for ii := range b.Insts {
			forEachUse(&b.Insts[ii], read)
			if n := a.nodeOf(b.Insts[ii].Dst); n >= 0 {
				def.set(n)
			}
		}
		forEachTermUse(&b.Term, read)
	}
	// Visit blocks in postorder. If a live-in row changes, only its
	// already-visited predecessors can require another sweep.
	for end := len(c.rpo); end > 0; {
		next := 0
		for i := end - 1; i >= 0; i-- {
			b := c.rpo[i]
			succ := c.succ[b]
			if len(succ) == 0 {
				continue
			}
			row, def := in[i*words:(i+1)*words], defs[i*words:(i+1)*words]
			j := c.order[succ[0]]
			x := in[j*words : (j+1)*words]
			changed := false
			// Rows only grow, so there is no need to keep a separate use
			// set after initialization or to materialize live-out here.
			if len(succ) == 1 || succ[0] == succ[1] {
				for w, old := range row {
					if v := old | x[w]&^def[w]; v != old {
						row[w] = v
						changed = true
					}
				}
			} else {
				k := c.order[succ[1]]
				y := in[k*words : (k+1)*words]
				for w, old := range row {
					if v := old | (x[w]|y[w])&^def[w]; v != old {
						row[w] = v
						changed = true
					}
				}
			}
			if changed {
				for _, pred := range c.pred[b] {
					if j := c.order[pred]; j > i {
						next = max(next, j+1)
					}
				}
			}
		}
		end = next
	}
	return in
}

// raLive is the backwards-scan scratch set. For wide functions, one bit
// per word records where there are live registers, preserving scan order.
type raLive struct {
	words    bitset
	nonempty bitset
}

func (s *raLive) set(n int) {
	word := &s.words[n>>6]
	if *word == 0 && s.nonempty != nil {
		s.nonempty.set(n >> 6)
	}
	*word |= uint64(1) << (n & 63)
}

func (s *raLive) clear(n int) {
	word := &s.words[n>>6]
	*word &^= uint64(1) << (n & 63)
	if *word == 0 && s.nonempty != nil {
		s.nonempty.clear(n >> 6)
	}
}

func (s *raLive) indexWords() {
	if s.nonempty == nil {
		return
	}
	clear(s.nonempty)
	for i, w := range s.words {
		if w != 0 {
			s.nonempty.set(i)
		}
	}
}

// interfere adds edges from d to the live set and applies any clobber mask.
// Visit the set just once, in increasing node order.
func (a *allocator) interfere(live *raLive, d int, clobber uint64) {
	visit := func(i int, w uint64) {
		switch {
		case d < 0:
			for ; w != 0; w &= w - 1 {
				a.forbidden[i<<6|bits.TrailingZeros64(w)] |= clobber
			}
		case clobber != 0:
			for ; w != 0; w &= w - 1 {
				n := i<<6 | bits.TrailingZeros64(w)
				a.forbidden[n] |= clobber
				a.addEdge(d, n)
			}
		default:
			for ; w != 0; w &= w - 1 {
				a.addEdge(d, i<<6|bits.TrailingZeros64(w))
			}
		}
	}
	if live.nonempty == nil {
		for i, w := range live.words {
			if w != 0 {
				visit(i, w)
			}
		}
		return
	}
	for i, group := range live.nonempty {
		for ; group != 0; group &= group - 1 {
			j := i<<6 | bits.TrailingZeros64(group)
			visit(j, live.words[j])
		}
	}
}

func (a *allocator) build(c *cfgInfo) {
	if a.packsEdges() {
		a.edgeLog = new(raEdgeLog)
	}
	live := raLive{words: newBitset(a.n)}
	words := len(live.words)
	if words > 4 {
		live.nonempty = newBitset(words)
	}
	in := a.liveIn(c, words)

	// Constants defined only by `mov reg, imm` can be rematerialized.
	// Borrow the degree counters until the first interference edge is added.
	defs := a.degree
	for bi := range a.fn.Blocks {
		for i := range a.fn.Blocks[bi].Insts {
			inst := &a.fn.Blocks[bi].Insts[i]
			n := a.nodeOf(inst.Dst)
			if n < 0 {
				continue
			}
			defs[n]++
			if inst.Op == OpMov && inst.A.Kind == Immediate && (defs[n] == 1 || a.rematOK[n] && a.remat[n] == inst.A.Imm) {
				a.remat[n], a.rematOK[n] = inst.A.Imm, true
			} else {
				a.rematOK[n] = false
			}
		}
	}
	clear(defs)

	for _, bi := range c.rpo {
		b := &a.fn.Blocks[bi]
		freq := c.frequency(a.fn, bi)
		// The interference scan consumes live-out once, so compute it
		// from the final live-in rows in the existing scratch bitset.
		succ := c.succ[bi]
		if len(succ) == 0 {
			clear(live.words)
		} else {
			j := c.order[succ[0]]
			live.words.copyFrom(in[j*words : (j+1)*words])
			if len(succ) == 2 && succ[0] != succ[1] {
				k := c.order[succ[1]]
				live.words.unionWith(in[k*words : (k+1)*words])
			}
		}
		live.indexWords()
		touch := func(v *Value) {
			if n := a.nodeOf(*v); n >= 0 {
				a.cost[n] += freq
				live.set(n)
			}
		}
		switch b.Term.Kind {
		case TermReturn:
			a.hint(a.nodeOf(b.Term.Value), a.rf.resultColor(a.fn.Signature()))
		case TermExit:
			a.hint(a.nodeOf(b.Term.Value), a.rf.retColor)
		}
		forEachTermUse(&b.Term, touch)
		for ii := len(b.Insts) - 1; ii >= 0; ii-- {
			inst := &b.Insts[ii]
			d := a.nodeOf(inst.Dst)
			if inst.Op == OpMov && inst.A.Kind == VReg && d >= 0 {
				s := a.nodeOf(inst.A)
				live.clear(s)
				if a.float != nil && a.float[d] != a.float[s] {
					// A move between the classes is an fmov: never
					// coalesced.
					a.addEdge(d, s)
				}
				mi := len(a.moves)
				a.moves = append(a.moves, raMove{dst: d, src: s, freq: freq})
				a.moveList[d] = append(a.moveList[d], mi)
				a.moveList[s] = append(a.moveList[s], mi)
				a.moveWL = append(a.moveWL, mi)
			}
			clobber := a.clobberOf(inst)
			if d >= 0 {
				live.clear(d)
				a.cost[d] += freq
			}
			if d >= 0 || clobber != 0 {
				a.interfere(&live, d, clobber)
			}
			a.hintInst(inst, d)
			forEachUse(inst, touch)
			if inst.Op == OpCallIndirect {
				// The code address must survive the argument moves the
				// call makes: never in one of its argument registers.
				if n := a.nodeOf(inst.A); n >= 0 {
					sig, _ := callSig(a.sigs, inst)
					var buf [16]int
					for _, loc := range a.rf.argLocs(buf[:0], sig) {
						if loc >= 0 {
							a.forbidden[n] |= 1 << loc
						}
					}
				}
			}
		}
	}
	if a.edgeLog != nil {
		a.finishEdges()
	}
}

func (a *allocator) hintInst(inst *Inst, d int) {
	rf := a.rf
	// Two-address machines compute `d = a op b` in place: d reusing a's
	// register (or b's, for commutative operations) saves a copy.
	if d >= 0 && isPureOp(inst.Op) && inst.Op != OpMov {
		if s := a.nodeOf(inst.A); s >= 0 {
			a.tied[d] = append(a.tied[d], s)
		}
		if s := a.nodeOf(inst.B); s >= 0 && isCommutative(inst.Op) {
			a.tied[d] = append(a.tied[d], s)
		}
	}
	switch inst.Op {
	case OpLoadParam:
		if i := int(inst.B.Imm); i < len(a.fn.Params) {
			var buf [16]int
			if loc := rf.argLocs(buf[:0], a.fn.Signature())[i]; loc >= 0 {
				a.hint(d, loc)
			}
		}
	case OpCall, OpCallIndirect:
		callee, _ := callSig(a.sigs, inst)
		a.hint(d, rf.resultColor(callee))
		var buf [16]int
		for i, loc := range rf.argLocs(buf[:0], callee) {
			if loc >= 0 && i < len(inst.Args) {
				a.hint(a.nodeOf(inst.Args[i]), loc)
			}
		}
	case OpDiv:
		a.hint(d, rf.quotColor)
		a.hint(a.nodeOf(inst.A), rf.quotColor)
	case OpMod, OpMulHi, OpUMulHi:
		a.hint(d, rf.remColor)
		a.hint(a.nodeOf(inst.A), rf.quotColor)
	case OpShl, OpSar:
		a.hint(a.nodeOf(inst.B), rf.countColor)
	}
}

// k is the number of colors node n may use.
func (a *allocator) k(n int) int { return bits.OnesCount64(a.rf.avail &^ a.forbidden[n]) }

func (a *allocator) makeWorklists() {
	var spills, freezes int
	for n := range a.n {
		switch {
		case a.degree[n] >= a.k(n):
			a.state[n] = raSpill
			spills++
		case a.moveRelated(n):
			a.state[n] = raFreeze
			freezes++
		default:
			a.state[n] = raSimplify
		}
	}
	// A node is selected at most once. Initially each node also belongs
	// to exactly one worklist, in ascending node order.
	stack := make([]int, 2*a.n)
	a.selectStk = stack[:0:a.n]
	work := stack[a.n:]
	a.spillWL = work[:0:spills]
	a.freezeWL = work[spills : spills : spills+freezes]
	a.simplifyWL = work[spills+freezes : spills+freezes]
	for n, state := range a.state {
		switch state {
		case raSpill:
			a.spillWL = append(a.spillWL, n)
		case raFreeze:
			a.freezeWL = append(a.freezeWL, n)
		default:
			a.simplifyWL = append(a.simplifyWL, n)
		}
	}
}

func (a *allocator) adjacentNodes(n int, fn func(int)) {
	for _, m := range a.adjList[n] {
		if a.state[m] != raSelect && a.state[m] != raCoalesced {
			fn(m)
		}
	}
}

func (a *allocator) moveRelated(n int) bool {
	for _, mi := range a.moveList[n] {
		if s := a.moves[mi].state; s == raMoveWorklist || s == raMoveActive {
			return true
		}
	}
	return false
}

func popWorklist(wl *[]int, state []raNodeState, want raNodeState) (int, bool) {
	for len(*wl) > 0 {
		n := (*wl)[len(*wl)-1]
		*wl = (*wl)[:len(*wl)-1]
		if state[n] == want {
			return n, true
		}
	}
	return 0, false
}

func (a *allocator) simplify() {
	n, ok := popWorklist(&a.simplifyWL, a.state, raSimplify)
	if !ok {
		return
	}
	a.state[n] = raSelect
	a.selectStk = append(a.selectStk, n)
	degree, state := a.degree, a.state
	for _, m := range a.adjList[n] {
		st := state[m]
		if st == raSelect || st == raCoalesced {
			continue
		}
		d := degree[m]
		degree[m]--
		if st == raSpill && d == a.k(m) {
			a.requeue(m)
		}
	}
}

func (a *allocator) decrementDegree(m int) {
	d := a.degree[m]
	a.degree[m]--
	if a.state[m] == raSpill && d == a.k(m) {
		a.requeue(m)
	}
}

func (a *allocator) requeue(m int) {
	if len(a.moves) != 0 {
		a.enableMoves(m)
		a.adjacentNodes(m, a.enableMoves)
	}
	if a.moveRelated(m) {
		a.state[m] = raFreeze
		a.freezeWL = append(a.freezeWL, m)
	} else {
		a.state[m] = raSimplify
		a.simplifyWL = append(a.simplifyWL, m)
	}
}

func (a *allocator) enableMoves(n int) {
	for _, mi := range a.moveList[n] {
		if a.moves[mi].state == raMoveActive {
			a.moves[mi].state = raMoveWorklist
			a.moveWL = append(a.moveWL, mi)
		}
	}
}

func (a *allocator) getAlias(n int) int {
	for a.state[n] == raCoalesced {
		n = a.alias[n]
	}
	return n
}

func (a *allocator) addWorklist(u int) {
	if a.state[u] == raFreeze && !a.moveRelated(u) && a.degree[u] < a.k(u) {
		a.state[u] = raSimplify
		a.simplifyWL = append(a.simplifyWL, u)
	}
}

func (a *allocator) coalesce() {
	var mi int
	for {
		if len(a.moveWL) == 0 {
			return
		}
		mi = a.moveWL[len(a.moveWL)-1]
		a.moveWL = a.moveWL[:len(a.moveWL)-1]
		if a.moves[mi].state == raMoveWorklist {
			break
		}
	}
	m := &a.moves[mi]
	u, v := a.getAlias(m.dst), a.getAlias(m.src)
	switch {
	case u == v:
		m.state = raMoveCoalesced
		a.addWorklist(u)
	case a.adjacent(u, v):
		m.state = raMoveConstrained
		a.addWorklist(u)
		a.addWorklist(v)
	case a.conservative(u, v):
		m.state = raMoveCoalesced
		a.combine(u, v)
		a.addWorklist(u)
	default:
		m.state = raMoveActive
	}
}

// conservative applies the George test (every significant neighbor of v
// already interferes with u) or else the Briggs test (fewer than K(u+v)
// significant neighbors after merging).
func (a *allocator) conservative(u, v int) bool {
	merged := bits.OnesCount64(a.rf.avail &^ (a.forbidden[u] | a.forbidden[v]))
	// Only neighbors exclusive to v can defeat George's test or add to
	// u's significant-neighbor count. Deduplicate with the existing
	// interference bits instead of rebuilding a set.
	significant := 0
	for _, t := range a.adjList[v] {
		if a.state[t] != raSelect && a.state[t] != raCoalesced &&
			a.degree[t] >= a.k(t) && !a.adjacent(t, u) {
			significant++
			if significant >= merged {
				return false
			}
		}
	}
	if significant == 0 && merged == a.k(u) {
		return true
	}
	if merged == 0 {
		return false
	}
	for _, t := range a.adjList[u] {
		if a.state[t] != raSelect && a.state[t] != raCoalesced && a.degree[t] >= a.k(t) {
			significant++
			if significant >= merged {
				return false
			}
		}
	}
	return true
}

func (a *allocator) combine(u, v int) {
	a.state[v] = raCoalesced
	a.alias[v] = u
	a.moveList[u] = append(a.moveList[u], a.moveList[v]...)
	a.forbidden[u] |= a.forbidden[v]
	a.hints[u] = append(a.hints[u], a.hints[v]...)
	a.tied[u] = append(a.tied[u], a.tied[v]...)
	a.cost[u] += a.cost[v]
	a.rematOK[u] = a.rematOK[u] && a.rematOK[v] && a.remat[u] == a.remat[v]
	a.enableMoves(v)
	a.adjacentNodes(v, func(t int) {
		a.addEdge(t, u)
		a.decrementDegree(t)
	})
	if a.degree[u] >= a.k(u) && a.state[u] == raFreeze {
		a.state[u] = raSpill
		a.spillWL = append(a.spillWL, u)
	}
}

func (a *allocator) freeze() {
	u, ok := popWorklist(&a.freezeWL, a.state, raFreeze)
	if !ok {
		return
	}
	a.state[u] = raSimplify
	a.simplifyWL = append(a.simplifyWL, u)
	a.freezeMoves(u)
}

func (a *allocator) freezeMoves(u int) {
	for _, mi := range a.moveList[u] {
		m := &a.moves[mi]
		if m.state != raMoveActive && m.state != raMoveWorklist {
			continue
		}
		x, y := a.getAlias(m.dst), a.getAlias(m.src)
		v := x
		if x == a.getAlias(u) {
			v = y
		}
		m.state = raMoveFrozen
		if a.state[v] == raFreeze && !a.moveRelated(v) && a.degree[v] < a.k(v) {
			a.state[v] = raSimplify
			a.simplifyWL = append(a.simplifyWL, v)
		}
	}
}

func (a *allocator) selectSpill() {
	best, bestScore := -1, 0.0
	kept := a.spillWL[:0]
	for _, n := range a.spillWL {
		if a.state[n] != raSpill {
			continue
		}
		kept = append(kept, n)
		score := a.cost[n] / float64(a.degree[n]+1)
		if a.rematOK[n] {
			score /= 8
		}
		if best < 0 || score < bestScore {
			best, bestScore = n, score
		}
	}
	a.spillWL = kept
	if best < 0 {
		return
	}
	a.state[best] = raSimplify
	a.simplifyWL = append(a.simplifyWL, best)
	a.freezeMoves(best)
}

func (a *allocator) assignColors() {
	used := uint64(0)
	calleeSaved := a.rf.avail &^ a.rf.callerSaved
	for len(a.selectStk) > 0 {
		n := a.selectStk[len(a.selectStk)-1]
		a.selectStk = a.selectStk[:len(a.selectStk)-1]
		ok := a.rf.avail &^ a.forbidden[n]
		for _, w := range a.adjList[n] {
			if r := a.getAlias(w); a.state[r] == raColored {
				ok &^= 1 << uint(a.color[r])
			}
		}
		if ok == 0 {
			a.state[n] = raSpilled
			continue
		}
		a.state[n] = raColored
		a.color[n] = a.chooseColor(n, ok, used&calleeSaved)
		used |= 1 << uint(a.color[n])
	}
	for n := range a.n {
		if a.state[n] == raCoalesced {
			r := a.getAlias(n)
			a.color[n] = a.color[r]
		}
	}
}

// chooseColor biases selection: first the color of an already colored move
// partner (removing the copy), then a constraint hint, then a callee-saved
// register this function already pays for, then the target's order.
func (a *allocator) chooseColor(n int, ok, usedCallee uint64) int {
	has := func(c int) bool { return c >= 0 && ok&(1<<uint(c)) != 0 }
	for _, mi := range a.moveList[n] {
		m := a.moves[mi]
		partner := a.getAlias(m.src)
		if partner == n {
			partner = a.getAlias(m.dst)
		}
		if a.state[partner] == raColored && has(a.color[partner]) {
			return a.color[partner]
		}
	}
	for _, h := range a.hints[n] {
		if has(h) {
			return h
		}
	}
	for _, t := range a.tied[n] {
		if p := a.getAlias(t); a.state[p] == raColored && has(a.color[p]) {
			return a.color[p]
		}
	}
	if callee := ok & usedCallee; callee != 0 && ok&a.rf.callerSaved == 0 {
		return bits.TrailingZeros64(callee)
	}
	for _, c := range a.rf.order {
		if has(c) {
			return c
		}
	}
	return bits.TrailingZeros64(ok)
}

// rewrite applies the coloring: registers become colors, spilled values
// become immediates (rematerialized constants) or stack slots, and copies
// between equal locations disappear.
func (a *allocator) rewrite(rep *Report) error {
	slot, spills := a.spillSlots()
	rematerialized := 0
	location := func(v Value) Value {
		n := a.nodeOf(v)
		if n < 0 {
			return v
		}
		r := a.getAlias(n)
		switch {
		case a.state[r] == raColored:
			return Value{Kind: VReg, ID: a.color[r]}
		case a.rematOK[r]:
			return immediate(a.remat[r])
		default:
			if slot == nil {
				return Value{Kind: StackSlot} // the only spill uses offset zero
			}
			return Value{Kind: StackSlot, ID: (slot[r] - 1) * 8}
		}
	}
	locateBindings(a.fn, location)
	for bi := range a.fn.Blocks {
		b := &a.fn.Blocks[bi]
		kept := 0
		var deleted []int
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if n := a.nodeOf(inst.Dst); n >= 0 {
				r := a.getAlias(n)
				if a.state[r] != raColored && a.rematOK[r] && inst.Op == OpMov {
					rematerialized++
					deleted = append(deleted, ii)
					continue
				}
			}
			inst.Dst = location(inst.Dst)
			inst.Args = slices.Clone(inst.Args)
			forEachUse(inst, func(v *Value) { *v = location(*v) })
			if inst.Op == OpMov && inst.Dst == inst.A {
				rep.MovesCoalesced++
				deleted = append(deleted, ii)
				continue
			}
			if inst.Dst.Kind == Immediate {
				return fmt.Errorf("backend: %s: rematerialized value defined by %v", a.fn.Name, inst.Op)
			}
			if kept != ii {
				b.Insts[kept] = *inst
			}
			kept++
		}
		b.Insts = b.Insts[:kept]
		a.fn.regallocDeleted[bi] = deleted
		forEachTermUse(&b.Term, func(v *Value) { *v = location(*v) })
	}
	compactBindings(a.fn)
	rep.Spills += spills
	rep.Rematerialized += rematerialized
	colors := uint64(0)
	for n := range a.n {
		if a.state[n] == raColored {
			colors |= 1 << uint(a.color[n])
		}
	}
	if c := bits.OnesCount64(colors); c > rep.RegistersUsed {
		rep.RegistersUsed = c
	}
	return nil
}

// spillSlots assigns one-based slot IDs in node order, reusing the lowest
// slot not used by an interfering group. Zero means no slot.
// No table is needed for zero or one spill.
func (a *allocator) spillSlots() ([]int, int) {
	var small [8]int
	spilled := small[:0]
	for n, state := range a.state {
		if state == raSpilled && !a.rematOK[n] {
			spilled = append(spilled, n)
		}
	}
	if len(spilled) <= 1 {
		return nil, len(spilled)
	}
	slot := make([]int, a.n)

	// Roots store the heads of their member lists; coalesced nodes store
	// the next links. Node indices in the links are one-based.
	var members []int
	for w, state := range a.state {
		if state != raCoalesced {
			continue
		}
		r := a.getAlias(w)
		if a.state[r] != raSpilled || a.rematOK[r] {
			continue
		}
		if members == nil {
			members = make([]int, a.n)
		}
		members[w], members[r] = members[r], w+1
	}

	var local [16]int
	taken := local[:0]
	for i, n := range spilled {
		mark := i + 1
		for _, w := range a.adjList[n] {
			if s := slot[a.getAlias(w)]; s != 0 {
				taken[s-1] = mark
			}
		}
		// Also account for earlier roots adjacent to a member of n:
		// coalescing need not have added those edges to n's own list.
		if members != nil {
			for w := members[n]; w != 0; w = members[w-1] {
				for _, r := range a.adjList[w-1] {
					if s := slot[r]; s != 0 {
						taken[s-1] = mark
					}
				}
			}
		}
		s := 0
		for s < len(taken) && taken[s] == mark {
			s++
		}
		if s == len(taken) {
			taken = append(taken, 0)
		}
		slot[n] = s + 1
	}
	return slot, len(spilled)
}
