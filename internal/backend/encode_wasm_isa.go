package backend

// This file implements a purpose-built Wasm encoder for the backend IR. The
// backend's reducible block CFG is lowered to structured Wasm control flow
// with Ramsey's "Beyond Relooper" algorithm (JFP 2022): blocks are visited
// along the dominator tree, every loop header is wrapped in `loop`, every
// merge node (more than one forward predecessor) follows a `block`, and all
// other successors are emitted inline. Calls remain direct Wasm calls. All HILANG values are represented as i64, which
// preserves the backend's unsigned 64-bit arithmetic semantics.

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"strings"
)

func appendWasmSLEB(out []byte, v int64) []byte {
	for {
		b := byte(v & 0x7f)
		v >>= 7
		if (v == 0 && b&0x40 == 0) || (v == -1 && b&0x40 != 0) {
			return append(out, b)
		}
		out = append(out, b|0x80)
	}
}

func appendWasmName(out []byte, s string) []byte {
	return append(binary.AppendUvarint(out, uint64(len(s))), s...)
}

func appendWasmSection(out []byte, id byte, payload []byte) []byte {
	out = binary.AppendUvarint(append(out, id), uint64(len(payload)))
	return append(out, payload...)
}

func wasmUlebLen(n int) int { return max(1, (bits.Len(uint(n))+6)/7) }

func wasmSectionSize(payload int) int { return 1 + wasmUlebLen(payload) + payload }

type wasmEncoder struct {
	funcIndices map[string]uint32
	blocks      []Block
	cfg         *wasmCFG
	frames      []wasmFrame
	slotBase    int
	paramOffset int
	body        []byte
	memory64    bool
	sysImports  map[string]uint32 // function index of each WASI import by OpSys kind
	scratch     uint32            // i64 local reserved for OpVector's offset
	accumulator uint32            // v128 local of OpVector reductions, after the i64 locals
	i32Locals   uint32            // the first i32 local of OpArgv (three) and wasm64 OpSys (two)
	// heap: the module has the arena, whose pointer (global 0) is the
	// wasm32 system calls' scratch space; scratchBase is that space in a
	// module without it.
	heap        bool
	scratchBase int64
	// flush: the function's arena exhaustion writes the pending output
	// first (io.go).
	flush bool
	// types: wasmSysEnv's.
	types map[int]uint32
	// threads: a wasi-threads module (FeatureThreads): the arena is a
	// chunk of the shared memory, global baseGlobal its start; grow is
	// the first of the two i64 locals of its growth path (concurrency.go).
	threads    bool
	baseGlobal uint32
	grow       uint32
	// spawnTargets: wasmSysEnv's.
	spawnTargets []string
}

// wasmFrameKind classifies an enclosing structured-control construct.
type wasmFrameKind uint8

const (
	wasmFrameIf    wasmFrameKind = iota // if/else arm; never a branch target
	wasmFrameLoop                       // loop headed by node; target of back edges
	wasmFrameBlock                      // block followed by node; target of forward edges
)

type wasmFrame struct {
	kind wasmFrameKind
	node int
}

// wasmCFG adds the merge and loop markers needed by structured emission
// to the shared CFG analysis, using only the edges emitted by Wasm.
type wasmCFG struct {
	cfgInfo
	merge []bool // more than one forward in-edge
	loop  []bool // target of a back edge
}

func wasmStaticIf(t *Term) (string, bool) {
	if t.A.Kind != Immediate || (t.Cmp != CondNZ && t.B.Kind != Immediate) {
		return "", false
	}
	if t.Cmp.Holds(t.A.Imm, t.B.Imm) {
		return t.Then, true
	}
	return t.Else, true
}

func buildWasmCFG(blocks []Block) (*wasmCFG, error) {
	n := len(blocks)
	index := make(map[string]int, n)
	for i := range blocks {
		index[blocks[i].Label] = i
	}
	rows := make([][]int, 2*n)
	flags := make([]bool, 2*n)
	g := &wasmCFG{
		cfgInfo: cfgInfo{succ: rows[:n:n], pred: rows[n:]},
		merge:   flags[:n:n],
		loop:    flags[n:],
	}
	var small [32]int
	counts := small[:min(n, len(small))]
	if n > len(small) {
		counts = make([]int, n)
	}
	edges := make([]int, 0, 2*n)
	for i := range blocks {
		t := &blocks[i].Term
		var labels [2]string
		count := 0
		switch t.Kind {
		case TermBranch:
			labels[0], count = t.Then, 1
		case TermIf:
			// A statically known condition has only its taken edge.
			if taken, ok := wasmStaticIf(t); ok {
				labels[0], count = taken, 1
			} else {
				labels, count = [2]string{t.Then, t.Else}, 2
			}
		}
		if count == 0 {
			continue
		}
		start := len(edges)
		for _, label := range labels[:count] {
			j, ok := index[label]
			if !ok {
				return nil, fmt.Errorf("unresolved Wasm branch target %q", label)
			}
			edges = append(edges, j)
			counts[j]++
		}
		g.succ[i] = edges[start:len(edges):len(edges)]
	}
	g.linkPredecessors(counts, len(edges))
	g.computeRPO()
	g.computeDominators()
	clear(counts) // count only the reachable forward edges below
	for _, u := range g.rpo {
		for _, v := range g.succ[u] {
			if g.order[v] > g.order[u] {
				g.merge[v] = counts[v] != 0
				counts[v]++
				continue
			}
			if !g.dominates(v, u) {
				return nil, fmt.Errorf("irreducible control flow: edge %q -> %q enters a loop at a non-header", blocks[u].Label, blocks[v].Label)
			}
			g.loop[v] = true
		}
	}
	return g, nil
}

func (e *wasmEncoder) emit(bytes ...byte) { e.body = append(e.body, bytes...) }

func (e *wasmEncoder) uleb(v uint64) { e.body = binary.AppendUvarint(e.body, v) }

func (e *wasmEncoder) local(v Value) (uint32, error) {
	switch v.Kind {
	case VReg:
		return uint32(v.ID + e.paramOffset), nil
	case StackSlot:
		if v.ID < 0 || v.ID%8 != 0 {
			return 0, fmt.Errorf("invalid stack slot %d", v.ID)
		}
		return uint32(e.slotBase + v.ID/8), nil
	default:
		return 0, fmt.Errorf("unsupported WASM value kind %d", v.Kind)
	}
}

func (e *wasmEncoder) localGet(v Value) error {
	index, err := e.local(v)
	if err != nil {
		return err
	}
	e.emit(0x20)
	e.uleb(uint64(index))
	return nil
}

func (e *wasmEncoder) localSet(v Value) error {
	index, err := e.local(v)
	if err != nil {
		return err
	}
	e.emit(0x21)
	e.uleb(uint64(index))
	return nil
}

func (e *wasmEncoder) iconst(value uint64) {
	e.emit(0x42)
	e.body = appendWasmSLEB(e.body, int64(value))
}

func (e *wasmEncoder) push(v Value) error {
	if v.Kind == Immediate {
		e.iconst(v.Imm)
		return nil
	}
	return e.localGet(v)
}

// doTree emits node x together with the dominator subtree it heads.
func (e *wasmEncoder) doTree(x int) error {
	children := e.cfg.children[x]
	if !e.cfg.loop[x] {
		return e.nodeWithin(x, children)
	}
	e.emit(0x03, 0x40) // loop (void)
	e.frames = append(e.frames, wasmFrame{wasmFrameLoop, x})
	if err := e.nodeWithin(x, children); err != nil {
		return err
	}
	e.frames = e.frames[:len(e.frames)-1]
	e.emit(0x0b)
	return nil
}

// nodeWithin emits x inside one `block` per merge child (highest reverse
// postorder outermost), each followed by that child's subtree.
func (e *wasmEncoder) nodeWithin(x int, children []int) error {
	for len(children) > 0 && !e.cfg.merge[children[len(children)-1]] {
		children = children[:len(children)-1]
	}
	if len(children) == 0 {
		return e.emitBlock(x)
	}
	last := len(children) - 1
	merge := children[last]
	e.emit(0x02, 0x40) // block (void)
	e.frames = append(e.frames, wasmFrame{wasmFrameBlock, merge})
	if err := e.nodeWithin(x, children[:last]); err != nil {
		return err
	}
	e.frames = e.frames[:len(e.frames)-1]
	e.emit(0x0b)
	return e.doTree(merge)
}

func (e *wasmEncoder) emitBlock(x int) error {
	block := &e.blocks[x]
	insts := block.Insts
	tail := TailCall(block)
	if tail != nil {
		insts = insts[:len(insts)-1]
	}
	for _, inst := range insts {
		if err := e.instr(inst); err != nil {
			return fmt.Errorf("%s: %w", block.Label, err)
		}
	}
	if tail != nil {
		if err := e.tailCall(*tail); err != nil {
			return fmt.Errorf("%s: %w", block.Label, err)
		}
		return nil
	}
	if err := e.term(x, block.Term); err != nil {
		return fmt.Errorf("%s: %w", block.Label, err)
	}
	return nil
}

// tailCall emits the call ending a block that returns its result
// (TailCall) as return_call or return_call_indirect: the callee's
// activation replaces this function's. Every HILANG function has the
// type (i64 …) -> i64, so the callee's result is this function's.
func (e *wasmEncoder) tailCall(inst Inst) error {
	for _, arg := range inst.Args {
		if err := e.push(arg); err != nil {
			return err
		}
	}
	if inst.Op == OpCallIndirect {
		typ, err := e.indirectType(inst)
		if err != nil {
			return err
		}
		if err := e.push(inst.A); err != nil {
			return err
		}
		e.emit(0xa7, 0x13) // i32.wrap_i64; return_call_indirect
		e.uleb(uint64(typ))
		e.emit(0x00) // table 0
		return nil
	}
	index, ok := e.funcIndices[inst.Target]
	if !ok {
		return fmt.Errorf("unresolved Wasm call %q", inst.Target)
	}
	e.emit(0x12) // return_call
	e.uleb(uint64(index))
	return nil
}

// needsBr reports whether the edge src->dst is a Wasm branch (a back edge or
// an edge into a merge node) rather than inline code.
func (e *wasmEncoder) needsBr(src, dst int) bool {
	return e.cfg.order[dst] <= e.cfg.order[src] || e.cfg.merge[dst]
}

// depth returns the label index of the frame the edge src->dst branches to
// and whether the branch is redundant because control falls through to it.
func (e *wasmEncoder) depth(src, dst int) (uint32, bool, error) {
	kind := wasmFrameBlock
	if e.cfg.order[dst] <= e.cfg.order[src] {
		kind = wasmFrameLoop
	}
	falls := kind == wasmFrameBlock
	for i := len(e.frames) - 1; i >= 0; i-- {
		f := e.frames[i]
		if f.kind == kind && f.node == dst {
			return uint32(len(e.frames) - 1 - i), falls, nil
		}
		if f.kind != wasmFrameIf {
			falls = false
		}
	}
	return 0, false, fmt.Errorf("no enclosing Wasm label for %q", e.blocks[dst].Label)
}

// branch emits the edge src->dst in tail position.
func (e *wasmEncoder) branch(src, dst int) error {
	if !e.needsBr(src, dst) {
		return e.doTree(dst)
	}
	d, falls, err := e.depth(src, dst)
	if err != nil {
		return err
	}
	if !falls {
		e.emit(0x0c) // br
		e.uleb(uint64(d))
	}
	return nil
}

func (e *wasmEncoder) brIf(src, dst int) error {
	d, _, err := e.depth(src, dst)
	if err != nil {
		return err
	}
	e.emit(0x0d) // br_if
	e.uleb(uint64(d))
	return nil
}

func wasmBinOp(op Opcode) (byte, bool) {
	switch op {
	case OpAdd:
		return 0x7c, true // i64.add
	case OpSub:
		return 0x7d, true
	case OpMul:
		return 0x7e, true
	case OpDiv:
		return 0x7f, true // i64.div_s
	case OpMod:
		return 0x81, true // i64.rem_s
	case OpAnd:
		return 0x83, true
	case OpOr:
		return 0x84, true
	case OpXor:
		return 0x85, true
	case OpShl:
		return 0x86, true // i64.shl (count mod 64)
	case OpSar:
		return 0x87, true // i64.shr_s (count mod 64)
	}
	return 0, false
}

// wasmCondOp maps a two-operand predicate to its i64 comparison, which
// leaves an i32 0/1 on the stack.
func wasmCondOp(c Cond) (byte, bool) {
	switch c {
	case CondEq:
		return 0x51, true // i64.eq
	case CondNe:
		return 0x52, true // i64.ne
	case CondLt:
		return 0x53, true // i64.lt_s
	case CondGt:
		return 0x55, true // i64.gt_s
	case CondLe:
		return 0x57, true // i64.le_s
	case CondGe:
		return 0x59, true // i64.ge_s
	}
	return 0, false
}

// pushCond leaves the i32 truth value of (a c b) on the stack.
func (e *wasmEncoder) pushCond(c Cond, a, b Value) error {
	if err := e.push(a); err != nil {
		return err
	}
	if c == CondNZ {
		e.emit(0x50, 0x45) // i64.eqz; i32.eqz
		return nil
	}
	op, ok := wasmCondOp(c)
	if !ok {
		return fmt.Errorf("unsupported Wasm condition %d", c)
	}
	if err := e.push(b); err != nil {
		return err
	}
	e.emit(op)
	return nil
}

// pushNotCond leaves the i32 truth value of !(a c b) on the stack.
func (e *wasmEncoder) pushNotCond(c Cond, a, b Value) error {
	if c == CondNZ {
		if err := e.push(a); err != nil {
			return err
		}
		e.emit(0x50) // i64.eqz
		return nil
	}
	inv, ok := c.Inverse()
	if !ok {
		return fmt.Errorf("unsupported Wasm condition %d", c)
	}
	return e.pushCond(inv, a, b)
}

func (e *wasmEncoder) instr(inst Inst) error {
	switch inst.Op {
	case OpFAdd, OpFSub, OpFMul, OpFDiv, OpFSqrt, OpFEq, OpFNe, OpFLt, OpFLe, OpIntToFloat, OpFloatToInt:
		return e.float(inst)
	case OpMov:
		if err := e.push(inst.A); err != nil {
			return err
		}
		return e.localSet(inst.Dst)
	case OpPopcnt, OpClz, OpCtz:
		if err := e.push(inst.A); err != nil {
			return err
		}
		e.emit(map[Opcode]byte{OpClz: 0x79, OpCtz: 0x7a, OpPopcnt: 0x7b}[inst.Op]) // i64.clz, i64.ctz, i64.popcnt
		return e.localSet(inst.Dst)
	case OpAdd, OpSub, OpMul, OpDiv, OpMod, OpAnd, OpOr, OpXor, OpShl, OpSar:
		op, _ := wasmBinOp(inst.Op)
		if err := e.push(inst.A); err != nil {
			return err
		}
		if err := e.push(inst.B); err != nil {
			return err
		}
		e.emit(op)
		return e.localSet(inst.Dst)
	case OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
		c, _ := CondOf(inst.Op)
		if err := e.pushCond(c, inst.A, inst.B); err != nil {
			return err
		}
		e.emit(0xad) // i64.extend_i32_u
		return e.localSet(inst.Dst)
	case OpSelect:
		// All operands are read onto the stack before local.set, so Dst may
		// alias any of them.
		if err := e.push(inst.C); err != nil {
			return err
		}
		if err := e.push(inst.D); err != nil {
			return err
		}
		if err := e.pushCond(inst.Cmp, inst.A, inst.B); err != nil {
			return err
		}
		e.emit(0x1b) // select
		return e.localSet(inst.Dst)
	case OpCall:
		index, ok := e.funcIndices[inst.Target]
		if !ok {
			return fmt.Errorf("unresolved Wasm call %q", inst.Target)
		}
		for _, arg := range inst.Args {
			if err := e.push(arg); err != nil {
				return err
			}
		}
		e.emit(0x10)
		e.uleb(uint64(index))
		return e.localSet(inst.Dst)
	case OpArgv:
		return e.argvBlock(inst)
	case OpLoadParam:
		index := uint32(0)
		if inst.B.Kind == Immediate {
			index = uint32(inst.B.Imm)
		}
		e.emit(0x20)
		e.uleb(uint64(index))
		return e.localSet(inst.Dst)
	case OpAlloc:
		if e.threads {
			return e.allocShared(inst)
		}
		// Global 0 is the arena pointer, global 1 its limit (the memory's
		// size less the WASI scratch space). When words > (limit −
		// pointer)/8 the memory grows by the
		// missing pages or by its current size, whichever is larger
		// (doubling keeps growth amortized), and the limit follows;
		// proc_exit(71) when the engine refuses.
		e.emit(0x23, 0x01, 0x23, 0x00, 0x7d) // limit − pointer
		e.iconst(3)
		e.emit(0x88) // i64.shr_u
		if err := e.push(inst.A); err != nil {
			return err
		}
		e.emit(0x54)       // i64.lt_u: remaining < words
		e.emit(0x04, 0x40) // if
		missing := func() error {
			// ⌈(8·words − (limit − pointer)) / 65536⌉
			if err := e.push(inst.A); err != nil {
				return err
			}
			e.iconst(3)
			e.emit(0x86)                         // i64.shl
			e.emit(0x23, 0x01, 0x23, 0x00, 0x7d) // limit − pointer
			e.emit(0x7d)                         // i64.sub
			e.iconst(65535)
			e.emit(0x7c) // i64.add
			e.iconst(16)
			e.emit(0x88) // i64.shr_u
			return nil
		}
		size := func() {
			e.emit(0x3f, 0x00) // memory.size
			if !e.memory64 {
				e.emit(0xad) // i64.extend_i32_u
			}
		}
		if err := missing(); err != nil {
			return err
		}
		size()
		if err := missing(); err != nil {
			return err
		}
		size()
		e.emit(0x56) // i64.gt_u
		e.emit(0x1b) // select: max(missing, size)
		if !e.memory64 {
			e.emit(0xa7) // i32.wrap_i64
		}
		e.emit(0x40, 0x00) // memory.grow
		if e.memory64 {
			e.iconst(^uint64(0))
			e.emit(0x51) // i64.eq
		} else {
			e.emit(0x41, 0x7f, 0x46) // i32.const -1; i32.eq
		}
		e.emit(0x04, 0x40) // if
		if flush, ok := e.funcIndices[rtFlush]; ok && e.flush {
			e.emit(0x10) // call hi%flush: the pending output first
			e.uleb(uint64(flush))
			e.emit(0x1a) // drop
		}
		e.emit(0x41)
		e.body = appendWasmSLEB(e.body, allocTrapCode)
		e.emit(0x10, 0x00, 0x00, 0x0b) // call proc_exit; unreachable; end
		size()
		e.iconst(16)
		e.emit(0x86) // i64.shl
		e.iconst(wasiScratch)
		e.emit(0x7d, 0x24, 0x01)       // i64.sub; global.set limit
		e.emit(0x0b)                   // end
		e.emit(0x23, 0x00, 0x23, 0x00) // old pointer, twice
		if err := e.push(inst.A); err != nil {
			return err
		}
		e.iconst(3)
		e.emit(0x86, 0x7c)          // i64.shl; i64.add
		e.emit(0x24, 0x00)          // global.set pointer
		return e.localSet(inst.Dst) // dst = old pointer
	case OpLoad:
		if err := e.address(inst.A, inst.B); err != nil {
			return err
		}
		e.emit(0x29, 0x03, 0x00) // i64.load align=8
		return e.localSet(inst.Dst)
	case OpStore:
		if err := e.address(inst.A, inst.B); err != nil {
			return err
		}
		if err := e.push(inst.C); err != nil {
			return err
		}
		e.emit(0x37, 0x03, 0x00) // i64.store align=8
		return nil
	case OpStoreByte:
		if err := e.push(inst.A); err != nil {
			return err
		}
		if err := e.push(inst.B); err != nil {
			return err
		}
		e.emit(0x7c) // i64.add
		if !e.memory64 {
			e.emit(0xa7)
		}
		if err := e.push(inst.C); err != nil {
			return err
		}
		e.emit(0x3c, 0x00, 0x00) // i64.store8
		return nil
	case OpSys:
		return e.sys(inst)
	case OpAtomic:
		return e.atomic(inst)
	case OpSpawn:
		return e.spawn(inst)
	case OpJoin:
		return e.join(inst)
	case OpProfileBase:
		e.emit(0x23, 0x02) // global.get 2
		return e.localSet(inst.Dst)
	case OpLoadByte:
		if err := e.push(inst.A); err != nil {
			return err
		}
		if err := e.push(inst.B); err != nil {
			return err
		}
		e.emit(0x7c) // i64.add
		if !e.memory64 {
			e.emit(0xa7)
		}
		e.emit(0x31, 0x00, 0x00) // i64.load8_u
		return e.localSet(inst.Dst)
	case OpFence:
		e.emit(0xfe, 0x03, 0x00) // atomic.fence
		return nil
	case OpCallIndirect:
		return e.callIndirect(inst)
	case OpPrefetch:
		return nil // Wasm has no prefetch
	case OpVector:
		return e.vector(inst)
	case OpHeapMark:
		e.emit(0x23, 0x00)
		return e.localSet(inst.Dst)
	case OpHeapReset:
		if e.threads {
			return e.resetShared(inst)
		}
		if err := e.push(inst.A); err != nil {
			return err
		}
		e.emit(0x24, 0x00)
		return nil
	case OpPhi:
		return fmt.Errorf("phi reached the Wasm encoder")
	}
	return fmt.Errorf("unsupported Wasm opcode %d", inst.Op)
}

// address pushes base + index*8 as a memory address.
func (e *wasmEncoder) address(base, index Value) error {
	if err := e.push(base); err != nil {
		return err
	}
	if err := e.push(index); err != nil {
		return err
	}
	e.iconst(3)
	e.emit(0x86, 0x7c) // i64.shl; i64.add
	if !e.memory64 {
		e.emit(0xa7) // i32.wrap_i64
	}
	return nil
}

func (e *wasmEncoder) term(x int, t Term) error {
	switch t.Kind {
	case TermBranch:
		return e.branch(x, e.cfg.succ[x][0])
	case TermIf:
		succs := e.cfg.succ[x]
		if len(succs) == 1 {
			return e.branch(x, succs[0])
		}
		then, els := succs[0], succs[1]
		switch {
		case e.needsBr(x, then):
			if err := e.pushCond(t.Cmp, t.A, t.B); err != nil {
				return err
			}
			if err := e.brIf(x, then); err != nil {
				return err
			}
			return e.branch(x, els)
		case e.needsBr(x, els):
			if err := e.pushNotCond(t.Cmp, t.A, t.B); err != nil {
				return err
			}
			if err := e.brIf(x, els); err != nil {
				return err
			}
			return e.branch(x, then)
		}
		if err := e.pushCond(t.Cmp, t.A, t.B); err != nil {
			return err
		}
		e.emit(0x04, 0x40) // if (void)
		e.frames = append(e.frames, wasmFrame{wasmFrameIf, -1})
		if err := e.branch(x, then); err != nil {
			return err
		}
		e.emit(0x05) // else
		if err := e.branch(x, els); err != nil {
			return err
		}
		e.frames = e.frames[:len(e.frames)-1]
		e.emit(0x0b)
		return nil
	case TermReturn:
		if err := e.push(t.Value); err != nil {
			return err
		}
		e.emit(0x0f) // return
		return nil
	case TermExit:
		if err := e.push(t.Value); err != nil {
			return err
		}
		e.emit(0xa7, 0x10, 0x00, 0x00) // i32.wrap_i64; call proc_exit; unreachable
		return nil
	}
	return fmt.Errorf("unsupported Wasm terminator %d", t.Kind)
}

// wasmLocalLayout counts the locals fn's blocks need: register colors,
// spill slots, vector instructions (which share an i64 offset local) and
// v128 locals: a reduction's accumulator, and for an ordered fold the
// accumulator and the lanes of an iteration.
func wasmLocalLayout(blocks []Block) (registers, slots, vectors, v128s int) {
	maxReg, maxSlot := -1, -1
	visit := func(v Value) {
		switch v.Kind {
		case VReg:
			maxReg = max(maxReg, v.ID)
		case StackSlot:
			maxSlot = max(maxSlot, v.ID/8)
		}
	}
	for bi := range blocks {
		b := &blocks[bi]
		visit(b.Term.A)
		visit(b.Term.B)
		visit(b.Term.Value)
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			visit(inst.Dst)
			visit(inst.A)
			visit(inst.B)
			visit(inst.C)
			visit(inst.D)
			if inst.Op == OpVector {
				vectors++
				switch {
				case strings.HasPrefix(inst.Target, "fold-") || strings.Contains(inst.Target, ";"):
					v128s = 2 // the fold's lanes or a step's t0 in the second
				case !vectorStores(inst):
					v128s = max(v128s, 1)
				}
			}
		}
	}
	return maxReg + 1, maxSlot + 1, vectors, v128s
}

// wasmSysEnv is what a function's system calls need of its module: the
// WASI imports and where their scratch space is (see wasmEncoder.sys).
type wasmSysEnv struct {
	imports     map[string]uint32 // function index of each WASI import by OpSys kind
	heap        bool
	scratchBase int64
	// types is the type index of each arity's (n i64) -> i64 signature
	// (OpCallIndirect's call_indirect).
	types map[int]uint32
	// threads and baseGlobal: the encoder's (wasmThreadGlobals).
	threads    bool
	baseGlobal uint32
	// spawnTargets are the module's spawned functions (wasmSpawnTargets).
	spawnTargets []string
	// dataInit is the size of the passive constant segment the entry of
	// a wasi-threads module initializes first (wasmDataInit), 0 otherwise.
	dataInit int
}

func encodeWasmFunction(fn Function, indices map[string]uint32, memory64 bool, sys wasmSysEnv) ([]byte, error) {
	if len(fn.Blocks) == 0 {
		return nil, fmt.Errorf("backend: wasm: %s: function has no blocks", fn.Name)
	}
	var cfg *wasmCFG
	var err error
	if term := fn.Blocks[0].Term.Kind; len(fn.Blocks) > 1 || term == TermBranch || term == TermIf {
		cfg, err = buildWasmCFG(fn.Blocks)
		if err != nil {
			return nil, fmt.Errorf("backend: wasm: %s: %w", fn.Name, err)
		}
	}
	e := newWasmFunctionEncoder(&fn, indices, memory64, sys)
	e.cfg = cfg
	if sys.dataInit > 0 {
		e.body = append(e.body, wasmDataInit(sys.dataInit)...)
	}
	if cfg == nil {
		err = e.emitBlock(0)
	} else {
		err = e.doTree(0)
	}
	if err != nil {
		return nil, fmt.Errorf("backend: wasm: %s/%w", fn.Name, err)
	}
	e.emit(0x00, 0x0b) // unreachable; end of function
	return e.body, nil
}

// newWasmFunctionEncoder lays out fn's locals (its parameters, a local
// per register color, one per spill slot, then OpVector's scratch and
// accumulator and the i32 locals of OpArgv and wasm64 OpSys) and returns
// the encoder of its body, which starts with their declaration.
func newWasmFunctionEncoder(fn *Function, indices map[string]uint32, memory64 bool, sys wasmSysEnv) *wasmEncoder {
	e := &wasmEncoder{funcIndices: indices, blocks: fn.Blocks, memory64: memory64, sysImports: sys.imports,
		heap: sys.heap, scratchBase: sys.scratchBase, flush: !isRuntimeFunction(fn.Name), types: sys.types,
		threads: sys.threads, baseGlobal: sys.baseGlobal, spawnTargets: sys.spawnTargets}
	e.paramOffset = len(fn.Params)
	regs, slots, vectors, v128s := wasmLocalLayout(fn.Blocks)
	e.slotBase = e.paramOffset + regs
	locals := regs + slots
	if vectors > 0 {
		e.scratch = uint32(len(fn.Params) + locals)
		locals++
		// The historical scratch selection retries a zero index at
		// the next vector instruction.
		if e.scratch == 0 && vectors > 1 {
			e.scratch = uint32(len(fn.Params) + locals)
			locals++
		}
	}
	next := uint32(len(fn.Params) + locals)
	if v128s > 0 {
		e.accumulator = next
		next += uint32(v128s)
	}
	locals32 := byte(0)
	if usesOp(fn, OpArgv) {
		locals32 = 3
	}
	if memory64 && usesOp(fn, OpSys) {
		locals32 = max(locals32, wasiCallLocals)
	}
	e.i32Locals = next
	// A threaded arena's growth path keeps the pages it asks for and
	// the memory's old size in two i64 locals after the i32 ones.
	growLocals := byte(0)
	if sys.threads && (usesOp(fn, OpAlloc) || usesOp(fn, OpArgv)) {
		growLocals = 2
	}
	e.grow = next + uint32(locals32)
	groups := byte(0)
	if locals > 0 {
		groups++
	}
	if v128s > 0 {
		groups++
	}
	if locals32 > 0 {
		groups++
	}
	if growLocals > 0 {
		groups++
	}
	e.emit(groups)
	if locals > 0 {
		e.uleb(uint64(locals))
		e.emit(0x7e) // i64 locals
	}
	if v128s > 0 {
		e.emit(byte(v128s), 0x7b) // v128 accumulator (and a fold's lanes)
	}
	if locals32 > 0 {
		e.emit(locals32, 0x7f) // i32 locals of OpArgv and wasm64 OpSys
	}
	if growLocals > 0 {
		e.emit(growLocals, 0x7e) // i64 locals of the threaded growth path
	}
	return e
}

func encodeWasmModule(m *Module, memory64 bool) ([]byte, error) {
	if m == nil || len(m.Functions) == 0 {
		return nil, fmt.Errorf("backend: wasm: empty module")
	}
	funcs, err := wasmResolveData(m, m.Functions)
	if err != nil {
		return nil, err
	}
	for i := 1; i < len(funcs); i++ {
		if funcs[i].Name == m.Entry {
			funcs = append([]Function(nil), funcs...)
			funcs[0], funcs[i] = funcs[i], funcs[0]
			break
		}
	}
	// Imports: proc_exit is function 0, then the WASI functions behind the
	// system calls the program makes, in wasiImports order.
	used := map[string]bool{}
	for _, fn := range funcs {
		for _, b := range fn.Blocks {
			for _, inst := range b.Insts {
				switch inst.Op {
				case OpSys:
					used[wasiImportFor(inst.Target)] = true
				case OpArgv:
					used[wasiArgsSizes], used[wasiArgs] = true, true
				}
			}
		}
	}
	sysImports := map[string]uint32{}
	var importList []wasiImport
	for _, imp := range wasiImports {
		if used[imp.kind] {
			sysImports[imp.kind] = uint32(len(importList)) + 1
			importList = append(importList, imp)
		}
	}
	// A wasi-threads module that spawns imports wasi's thread-spawn after
	// them and defines wasi_thread_start after the program's functions.
	threads, baseGlobal := wasmThreadGlobals(m)
	var spawnTargets []string
	if threads {
		spawnTargets = wasmSpawnTargets(funcs)
	}
	spawns := len(spawnTargets) > 0
	if spawns {
		if !m.Heap {
			return nil, fmt.Errorf("backend: wasm: a module that spawns has no arena")
		}
		sysImports[wasiThreadSpawn] = uint32(len(importList)) + 1
		importList = append(importList, wasiThreadSpawnImport)
	}
	imported := uint32(len(importList)) + 1
	indices := map[string]uint32{}
	for i := range funcs {
		indices[funcs[i].Name] = uint32(i) + imported
	}
	defined := uint32(len(funcs))
	if spawns {
		indices[wasmThreadStart] = imported + defined
		defined++
	}
	// Type 0 is proc_exit's (i32) -> (), type 1 the entry's () -> () (a
	// WASI command's _start, which leaves through proc_exit); every
	// distinct HILANG signature (n i64 parameters) -> i64, a function's
	// or an indirect call's, gets one further type, then each WASI import
	// its own.
	typeOf := map[int]uint32{}
	var sigs []int
	typeFor := func(params int) uint32 {
		index, ok := typeOf[params]
		if !ok {
			index = uint32(len(sigs) + 2)
			typeOf[params] = index
			sigs = append(sigs, params)
		}
		return index
	}
	fnTypes := make([]uint32, len(funcs))
	for i, fn := range funcs {
		if i == 0 {
			fnTypes[i] = 1
			continue
		}
		fnTypes[i] = typeFor(len(fn.Params))
	}
	elems, arities, err := wasmTable(m.Functions, indices)
	if err != nil {
		return nil, err
	}
	for _, n := range arities {
		typeFor(n)
	}
	importTypes := uint64(len(importList))
	if spawns {
		importTypes++ // and wasi_thread_start's (i32, i32) -> ()
	}
	types := binary.AppendUvarint(nil, uint64(len(sigs)+2)+importTypes)
	types = append(types, 0x60, 0x01, 0x7f, 0x00)
	types = append(types, 0x60, 0x00, 0x00)
	for _, params := range sigs {
		types = append(types, 0x60)
		types = binary.AppendUvarint(types, uint64(params))
		for range params {
			types = append(types, 0x7e)
		}
		types = append(types, 0x01, 0x7e)
	}
	for _, imp := range importList {
		types = append(types, 0x60)
		types = binary.AppendUvarint(types, uint64(len(imp.params)))
		types = append(types, imp.params...)
		types = append(types, 0x01, 0x7f) // errno
	}
	if spawns {
		types = append(types, 0x60, 0x02, 0x7f, 0x7f, 0x00)
	}
	importCount := uint64(imported)
	if threads {
		importCount++ // the shared memory
	}
	imports := binary.AppendUvarint(nil, importCount)
	imports = appendWasmName(imports, "wasi_snapshot_preview1")
	imports = appendWasmName(imports, "proc_exit")
	imports = append(imports, 0x00, 0x00) // function; type 0
	for i, imp := range importList {
		module := "wasi_snapshot_preview1"
		if imp.kind == wasiThreadSpawn {
			module = "wasi"
		}
		imports = appendWasmName(imports, module)
		imports = appendWasmName(imports, imp.name)
		imports = append(imports, 0x00)
		imports = binary.AppendUvarint(imports, uint64(len(sigs)+2+i))
	}

	fns := binary.AppendUvarint(nil, uint64(defined))
	for _, index := range fnTypes {
		fns = binary.AppendUvarint(fns, uint64(index))
	}
	if spawns {
		fns = binary.AppendUvarint(fns, uint64(len(sigs)+2+len(importList)))
	}

	// An allocating module's memory holds the arena (64 KiB pages), above
	// the constant pool at address 0.
	rodataEnd := wasmRodataEnd(m)
	pages := uint64(1)
	if m.Heap {
		pages = arenaBytes >> 16
	}
	pages = max(pages, uint64(rodataEnd+wasiScratch+0xffff)>>16)
	if threads {
		// wasi-threads: the host creates the shared memory the module
		// imports (as env.memory) with at least pages and at most 4 GiB,
		// so every thread's instance shares it.
		imports = appendWasmName(imports, "env")
		imports = appendWasmName(imports, "memory")
		imports = append(imports, 0x02, 0x03) // memory; shared, with a maximum
		imports = binary.AppendUvarint(imports, pages)
		imports = binary.AppendUvarint(imports, wasmMaxPages)
	}
	// A wasm64 module that calls WASI gets a second, 32-bit memory
	// (multi-memory): WASI preview1 passes 32-bit pointers into the
	// memory exported as "memory", so that one is the WASI window and the
	// 64-bit program memory is exported as "heap".
	window := memory64 && len(importList) > 0
	memory := []byte{1}
	if window {
		memory[0] = 2
	}
	if memory64 {
		memory = append(memory, 0x04)
	} else {
		memory = append(memory, 0x00)
	}
	memory = binary.AppendUvarint(memory, pages)
	if window {
		memory = append(memory, 0x00, 0x01) // i32 memory of one page
	}
	// Globals 0 and 1: the arena pointer and limit (mutable i64); an
	// instrumented module's profile counters take the arena's first bytes,
	// whose address (0) global 2 holds. A wasi-threads module's next
	// global is the start of the arena's chunk (concurrency.go).
	globalCount := uint64(2)
	if m.profileBytes > 0 {
		globalCount = 3
	}
	if threads {
		globalCount++
	}
	globals := binary.AppendUvarint(nil, globalCount)
	globals = append(globals, 0x7e, 0x01, 0x42)
	globals = appendWasmSLEB(globals, rodataEnd+int64(m.profileBytes))
	globals = append(globals, 0x0b)
	globals = append(globals, 0x7e, 0x01, 0x42)
	globals = appendWasmSLEB(globals, int64(pages<<16)-wasiScratch)
	globals = append(globals, 0x0b)
	if m.profileBytes > 0 {
		globals = append(globals, 0x7e, 0x00, 0x42) // immutable: the counters' address
		globals = appendWasmSLEB(globals, rodataEnd)
		globals = append(globals, 0x0b)
	}
	if threads {
		globals = append(globals, 0x7e, 0x01, 0x42) // the main thread's chunk: the arena's start
		globals = appendWasmSLEB(globals, rodataEnd+int64(m.profileBytes))
		globals = append(globals, 0x0b)
	}

	exports := appendWasmName([]byte{2}, "_start")
	exports = append(exports, 0x00)
	exports = binary.AppendUvarint(exports, uint64(indices[m.Entry]))
	exports = appendWasmName(exports, "memory")
	if window {
		exports[0] = 3
		exports = append(exports, 0x02, 0x01)
		exports = appendWasmName(exports, "heap")
	}
	exports = append(exports, 0x02, 0x00)
	if spawns {
		exports[0]++
		exports = appendWasmName(exports, wasmThreadStart)
		exports = append(exports, 0x00)
		exports = binary.AppendUvarint(exports, uint64(indices[wasmThreadStart]))
	}

	codeSize := wasmUlebLen(int(defined))
	bodies := make([][]byte, len(funcs), defined)
	env := wasmSysEnv{imports: sysImports, heap: m.Heap, scratchBase: rodataEnd, types: typeOf, threads: threads, baseGlobal: baseGlobal, spawnTargets: spawnTargets}
	for i := range funcs {
		fenv := env
		if i == 0 && threads && m.rodata != nil {
			fenv.dataInit = len(m.rodata.bytes)
		}
		body, err := encodeWasmFunction(funcs[i], indices, memory64, fenv)
		if err != nil {
			return nil, err
		}
		bodies[i] = body
		codeSize += wasmUlebLen(len(body)) + len(body)
	}
	if spawns {
		body, err := wasmThreadStartBody(spawnTargets, indices, baseGlobal)
		if err != nil {
			return nil, err
		}
		bodies = append(bodies, body)
		codeSize += wasmUlebLen(len(body)) + len(body)
	}
	names := appendWasmName(nil, "name")
	funcNames := binary.AppendUvarint(nil, uint64(defined))
	for _, fn := range funcs {
		funcNames = binary.AppendUvarint(funcNames, uint64(indices[fn.Name]))
		funcNames = appendWasmName(funcNames, fn.Name)
	}
	if spawns {
		funcNames = binary.AppendUvarint(funcNames, uint64(indices[wasmThreadStart]))
		funcNames = appendWasmName(funcNames, wasmThreadStart)
	}
	names = appendWasmSection(names, 0x01, funcNames)

	size := 8 + wasmSectionSize(len(types)) + wasmSectionSize(len(imports)) +
		wasmSectionSize(len(fns)) + wasmSectionSize(len(exports)) +
		wasmSectionSize(codeSize) + wasmSectionSize(len(names))
	if !threads {
		size += wasmSectionSize(len(memory))
	}
	if m.Heap {
		size += wasmSectionSize(len(globals))
	}
	tableSec, elemSec := wasmTableSections(elems, len(arities) > 0)
	if elemSec != nil {
		size += wasmSectionSize(len(tableSec)) + wasmSectionSize(len(elemSec))
	}
	data := wasmDataSection(m, memory64, threads)
	if data != nil {
		size += wasmSectionSize(len(data))
		if threads {
			size += wasmSectionSize(1)
		}
	}
	out := make([]byte, 0, size)
	out = append(out, 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00)
	out = appendWasmSection(out, 1, types)
	out = appendWasmSection(out, 2, imports)
	out = appendWasmSection(out, 3, fns)
	if elemSec != nil {
		out = appendWasmSection(out, 4, tableSec)
	}
	if !threads {
		out = appendWasmSection(out, 5, memory)
	}
	if m.Heap {
		out = appendWasmSection(out, 6, globals)
	}
	out = appendWasmSection(out, 7, exports)
	if elemSec != nil {
		out = appendWasmSection(out, 9, elemSec)
	}
	if data != nil && threads {
		// memory.init and data.drop need the data count section.
		out = appendWasmSection(out, 12, []byte{1})
	}

	// Write each body directly into the final code section.
	out = binary.AppendUvarint(append(out, 10), uint64(codeSize))
	out = binary.AppendUvarint(out, uint64(defined))
	for _, body := range bodies {
		out = binary.AppendUvarint(out, uint64(len(body)))
		out = append(out, body...)
	}
	if data != nil {
		out = appendWasmSection(out, 11, data)
	}
	out = appendWasmSection(out, 0, names)
	return out, nil
}

// vector encodes OpVector with SIMD128: the scratch local counts the byte
// offset down from 8·count; each iteration loads, combines and stores one
// v128 (two i64 lanes). A lane program computes step by step on the
// operand stack, each intermediate parked in the v128 temporary local
// (the accumulator's successor) for the next step's t0. An ordered fold
// counts the offset up instead and folds lane 0, then lane 1, into lane 0
// of the accumulator with f64.add, f64.sub or f64.mul.
func (e *wasmEncoder) vector(inst Inst) error {
	kind, steps, err := decodeProgram(inst.Target)
	if err != nil {
		return err
	}
	simd := func(op uint32) {
		e.emit(0xfd)
		e.uleb(uint64(op))
	}
	local := func(op byte, n uint32) {
		e.emit(op)
		e.uleb(uint64(n))
	}
	acc, tmp := e.accumulator, e.accumulator+1
	addr := func(base Value) error {
		if err := e.push(base); err != nil {
			return err
		}
		local(0x20, e.scratch)
		e.emit(0x7c) // i64.add
		if !e.memory64 {
			e.emit(0xa7)
		}
		return nil
	}
	operand := func(name string) error {
		switch name {
		case "x", "y":
			base := inst.B
			if name == "y" {
				base = inst.C
			}
			if err := addr(base); err != nil {
				return err
			}
			simd(0x00)
			e.emit(0x00, 0x00) // v128.load
		case "c":
			if err := e.push(inst.C); err != nil {
				return err
			}
			simd(0x12) // i64x2.splat
		case "t0":
			local(0x20, tmp)
		default: // an invariant c1 …, broadcast like c
			if err := e.push(inst.Args[vectorArg(name)]); err != nil {
				return err
			}
			simd(0x12) // i64x2.splat
		}
		return nil
	}
	// program leaves the lanes of the lane program (x without steps) on
	// the stack.
	program := func() error {
		if len(steps) == 0 {
			return operand("x")
		}
		for i, st := range steps {
			if i > 0 {
				local(0x21, tmp) // t0
			}
			if err := operand(st.a); err != nil {
				return err
			}
			switch st.op.name {
			case "shl", "sar":
				e.emit(0x41)
				e.body = appendWasmSLEB(e.body, int64(st.op.shift))
				if st.op.name == "shl" {
					simd(0xcb)
				} else {
					simd(0xcc)
				}
				continue
			case "fsqrt":
				simd(0xef) // f64x2.sqrt
				continue
			}
			if err := operand(st.b); err != nil {
				return err
			}
			code := map[string]uint32{"add": 0xce, "sub": 0xd1, "mul": 0xd5, "and": 0x4e, "or": 0x50, "xor": 0x51,
				"fadd": 0xf0, "fsub": 0xf1, "fmul": 0xf2, "fdiv": 0xf3}[st.op.name]
			if code == 0 {
				return fmt.Errorf("no SIMD128 lane operation %s", st.op.name)
			}
			simd(code)
		}
		return nil
	}
	if fd := fold(kind); fd != "" {
		combine, ok := map[string]byte{"fadd": 0xa0, "fsub": 0xa1, "fmul": 0xa2}[fd]
		if !ok {
			return fmt.Errorf("no SIMD128 fold %s", fd)
		}
		if err := e.push(inst.A); err != nil {
			return err
		}
		simd(0x12) // i64x2.splat: lane 0 holds the accumulator
		local(0x21, acc)
		e.iconst(0)
		local(0x21, e.scratch)
		e.emit(0x02, 0x40, 0x03, 0x40) // block; loop
		local(0x20, e.scratch)
		if err := e.push(inst.D); err != nil {
			return err
		}
		e.iconst(3)
		e.emit(0x86, 0x5a, 0x0d, 0x01) // i64.shl; i64.ge_u; br_if 1 (done)
		if err := program(); err != nil {
			return err
		}
		local(0x21, tmp)
		local(0x20, acc)
		local(0x20, acc)
		simd(0x21) // f64x2.extract_lane 0
		e.emit(0)
		for lane := range byte(2) {
			local(0x20, tmp)
			simd(0x21) // f64x2.extract_lane
			e.emit(lane, combine)
		}
		simd(0x22) // f64x2.replace_lane 0
		e.emit(0)
		local(0x21, acc)
		local(0x20, e.scratch)
		e.iconst(16)
		e.emit(0x7c) // i64.add
		local(0x21, e.scratch)
		e.emit(0x0c, 0x00, 0x0b, 0x0b) // br 0 (loop); end loop; end block
		local(0x20, acc)
		simd(0x1d) // i64x2.extract_lane 0
		e.emit(0)
		return e.localSet(inst.Dst)
	}
	red := reduction(kind)
	if red != "" {
		// The accumulator starts at the combining operation's identity.
		simd(0x0c) // v128.const
		lane := reduceIdentity(red)
		for range 2 {
			for i := range 8 {
				e.emit(byte(lane >> (8 * i)))
			}
		}
		local(0x21, acc)
	}
	if err := e.push(inst.D); err != nil {
		return err
	}
	e.iconst(3)
	e.emit(0x86) // i64.shl
	local(0x21, e.scratch)
	e.emit(0x02, 0x40) // block
	local(0x20, e.scratch)
	e.emit(0x50, 0x0d, 0x00, 0x03, 0x40) // i64.eqz; br_if 0; loop
	local(0x20, e.scratch)
	e.iconst(16)
	e.emit(0x7d) // i64.sub
	local(0x21, e.scratch)
	if red != "" {
		local(0x20, acc)
	} else if err := addr(inst.A); err != nil {
		return err
	}
	switch kind {
	case "fill":
		err = operand("c")
	case "copy":
		err = operand("x")
	default:
		err = program()
	}
	if err != nil {
		return err
	}
	wasmVecOp := map[string]uint32{"add": 0xce, "and": 0x4e, "or": 0x50, "xor": 0x51}
	if red != "" {
		simd(wasmVecOp[red])
		local(0x21, acc)
	} else {
		simd(0x0b)
		e.emit(0x00, 0x00) // v128.store
	}
	local(0x20, e.scratch)
	e.emit(0x42, 0x00, 0x52, 0x0d, 0x00) // i64.const 0; i64.ne; br_if 0 (loop)
	e.emit(0x0b, 0x0b)                   // end loop; end block
	if red == "" {
		return nil
	}
	// Combine the two lanes into the result.
	for lane := range byte(2) {
		local(0x20, acc)
		simd(0x1d) // i64x2.extract_lane
		e.emit(lane)
	}
	e.emit(map[string]byte{"add": 0x7c, "and": 0x83, "or": 0x84, "xor": 0x85}[red])
	return e.localSet(inst.Dst)
}

// usesOp reports whether fn contains an op instruction.
func usesOp(fn *Function, op Opcode) bool {
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			if fn.Blocks[bi].Insts[ii].Op == op {
				return true
			}
		}
	}
	return false
}

// argvBlock materializes the argument block of OpArgv in memory 0 through
// WASI (args_sizes_get, args_get): an i64 argc at Dst, then argc i64
// addresses of the NUL-terminated strings, which follow. In an allocating
// module the block is allocated from the arena (it grows the memory as
// OpAlloc does); otherwise it takes fresh pages at the top of the memory.
// wasm32 has args_get write 32-bit pointers behind the block and widens
// them; wasm64 reads the arguments in its WASI window (memory 1) and
// copies the strings into memory 0, rebasing the pointers.
// proc_exit(71) when the engine refuses to grow a memory.
func (e *wasmEncoder) argvBlock(inst Inst) error {
	argc, size, i := e.i32Locals, e.i32Locals+1, e.i32Locals+2
	local := func(op byte, n uint32) {
		e.emit(op)
		e.uleb(uint64(n))
	}
	i32 := func(v int64) {
		e.emit(0x41)
		e.body = appendWasmSLEB(e.body, v)
	}
	ext := func(n uint32) {
		local(0x20, n)
		e.emit(0xad) // i64.extend_i32_u
	}
	call := func(kind string) {
		e.emit(0x10)
		e.uleb(uint64(e.sysImports[kind]))
	}
	base := func() error { return e.localGet(inst.Dst) }
	// addr0 turns the i64 address on the stack into memory 0's address.
	addr0 := func() {
		if !e.memory64 {
			e.emit(0xa7) // i32.wrap_i64
		}
	}
	// wasiArg is the memarg of an access to the memory WASI writes.
	wasiArg := func(align, offset uint64) {
		if e.memory64 {
			e.uleb(align | 0x40)
			e.uleb(wasiWindow)
		} else {
			e.uleb(align)
		}
		e.uleb(offset)
	}
	exitUnlessGrown := func(memory64 bool) {
		if memory64 {
			e.iconst(^uint64(0))
			e.emit(0x51) // i64.eq
		} else {
			e.emit(0x41, 0x7f, 0x46) // i32.const -1; i32.eq
		}
		e.emit(0x04, 0x40) // if
		i32(allocTrapCode)
		e.emit(0x10, 0x00, 0x00, 0x0b) // call proc_exit; unreachable; end
	}
	// The sizes go to the WASI scratch space.
	scratch := func() {
		switch {
		case e.memory64:
			i32(0)
		case e.heap:
			e.emit(0x23, 0x00, 0xa7) // arena pointer as i32
		default:
			i32(e.scratchBase)
		}
	}
	scratch()
	scratch()
	i32(4)
	e.emit(0x6a) // i32.add
	call(wasiArgsSizes)
	e.emit(0x1a) // drop the errno: argc reads 0
	scratch()
	e.emit(0x28) // i32.load
	wasiArg(2, 0)
	local(0x21, argc)
	scratch()
	e.emit(0x28)
	wasiArg(2, 4)
	local(0x21, size)
	// total pushes the block's size in bytes, rounded to a word: argc
	// words and the strings after the argc word (wasm32: and the 32-bit
	// pointers args_get writes).
	perArg := uint64(8)
	if !e.memory64 {
		perArg = 12
	}
	total := func() {
		ext(argc)
		e.iconst(perArg)
		e.emit(0x7e) // i64.mul
		ext(size)
		e.emit(0x7c) // i64.add
		e.iconst(15)
		e.emit(0x7c)
		e.iconst(^uint64(7))
		e.emit(0x83) // i64.and
	}
	memSize := func() {
		e.emit(0x3f, 0x00) // memory.size
		if !e.memory64 {
			e.emit(0xad)
		}
		e.iconst(16)
		e.emit(0x86) // i64.shl: bytes
	}
	if e.threads && e.heap {
		// A chunk of the shared memory: the arena takes the block,
		// moving to a fresh chunk when its own has no room.
		e.emit(0x23, 0x01, 0x23, 0x00, 0x7d) // limit − pointer
		total()
		e.emit(0x54, 0x04, 0x40) // i64.lt_u; if
		total()
		e.iconst(wasiScratch + 0xffff)
		e.emit(0x7c) // i64.add
		e.iconst(16)
		e.emit(0x88) // i64.shr_u: the pages the block and the scratch space need
		e.growShared()
		e.emit(0x0b)       // end
		e.emit(0x23, 0x00) // the block's base: the arena pointer
		if err := e.localSet(inst.Dst); err != nil {
			return err
		}
		e.emit(0x23, 0x00)
		total()
		e.emit(0x7c, 0x24, 0x00) // i64.add; global.set pointer
	} else {
		// The block's base: the arena pointer, or the memory's end.
		if e.heap {
			e.emit(0x23, 0x00)
		} else {
			memSize()
		}
		if err := e.localSet(inst.Dst); err != nil {
			return err
		}
		// missing pushes the bytes memory 0 lacks for the block (and,
		// with the arena, the scratch space above its limit).
		missing := func() error {
			if err := base(); err != nil {
				return err
			}
			total()
			e.emit(0x7c)
			if e.heap {
				e.iconst(wasiScratch)
				e.emit(0x7c)
			}
			memSize()
			e.emit(0x7d) // i64.sub
			return nil
		}
		if err := missing(); err != nil {
			return err
		}
		e.iconst(0)
		e.emit(0x55, 0x04, 0x40) // i64.gt_s; if
		if err := missing(); err != nil {
			return err
		}
		e.iconst(65535)
		e.emit(0x7c)
		e.iconst(16)
		e.emit(0x88) // i64.shr_u: pages
		if !e.memory64 {
			e.emit(0xa7)
		}
		e.emit(0x40, 0x00) // memory.grow
		exitUnlessGrown(e.memory64)
		if e.heap {
			memSize()
			e.iconst(wasiScratch)
			e.emit(0x7d, 0x24, 0x01) // i64.sub; global.set limit
		}
		e.emit(0x0b) // end
		if e.heap {
			if err := base(); err != nil {
				return err
			}
			total()
			e.emit(0x7c, 0x24, 0x00) // i64.add; global.set pointer
		}
	}
	if e.memory64 {
		// The window holds the 32-bit pointers at wasiScratch and the
		// strings after them.
		windowNeed := func() {
			local(0x20, argc)
			i32(2)
			e.emit(0x74) // i32.shl
			local(0x20, size)
			e.emit(0x6a)
			i32(wasiScratch)
			e.emit(0x6a)
			e.emit(0x3f, wasiWindow) // memory.size
			i32(16)
			e.emit(0x74, 0x6b) // i32.shl; i32.sub: missing bytes
		}
		windowNeed()
		i32(0)
		e.emit(0x4a, 0x04, 0x40) // i32.gt_s; if
		windowNeed()
		i32(0xffff)
		e.emit(0x6a)
		i32(16)
		e.emit(0x76)             // i32.shr_u: pages
		e.emit(0x40, wasiWindow) // memory.grow
		exitUnlessGrown(false)
		e.emit(0x0b) // end
		i32(wasiScratch)
		i32(wasiScratch)
		local(0x20, argc)
		i32(2)
		e.emit(0x74, 0x6a) // i32.shl; i32.add
		call(wasiArgs)
		e.emit(0x1a)
		// memory.copy heap[base+8+8·argc] ← window[wasiScratch+4·argc]
		if err := base(); err != nil {
			return err
		}
		ext(argc)
		e.iconst(3)
		e.emit(0x86, 0x7c) // i64.shl; i64.add
		e.iconst(8)
		e.emit(0x7c)
		i32(wasiScratch)
		local(0x20, argc)
		i32(2)
		e.emit(0x74, 0x6a)
		local(0x20, size)
		e.emit(0xfc, 0x0a, 0x00, wasiWindow) // memory.copy heap ← window
	} else {
		// args_get(base+8+8·argc, base+8+12·argc)
		for _, scale := range []uint64{3, 0} {
			if err := base(); err != nil {
				return err
			}
			ext(argc)
			if scale == 3 {
				e.iconst(3)
				e.emit(0x86) // i64.shl
			} else {
				e.iconst(12)
				e.emit(0x7e) // i64.mul
			}
			e.emit(0x7c)
			e.iconst(8)
			e.emit(0x7c, 0xa7) // i64.add; i32.wrap_i64
		}
		call(wasiArgs)
		e.emit(0x1a)
	}
	// Each 32-bit pointer becomes the i64 address in memory 0.
	i32(0)
	local(0x21, i)
	e.emit(0x02, 0x40, 0x03, 0x40) // block; loop
	local(0x20, i)
	local(0x20, argc)
	e.emit(0x4f, 0x0d, 0x01) // i32.ge_u; br_if 1
	if err := base(); err != nil {
		return err
	}
	ext(i)
	e.iconst(3)
	e.emit(0x86, 0x7c) // i64.shl; i64.add: the slot, at offset 8
	addr0()
	if e.memory64 {
		// base + pointer − (wasiScratch + 4·argc) + 8 + 8·argc
		local(0x20, i)
		i32(2)
		e.emit(0x74) // i32.shl
		e.emit(0x28) // i32.load window[wasiScratch + 4·i]
		wasiArg(2, wasiScratch)
		e.emit(0xad)
		if err := base(); err != nil {
			return err
		}
		e.emit(0x7c)
		ext(argc)
		e.iconst(2)
		e.emit(0x86, 0x7c) // i64.shl; i64.add
		rebase := int64(8 - wasiScratch)
		e.iconst(uint64(rebase))
		e.emit(0x7c)
	} else {
		if err := base(); err != nil {
			return err
		}
		ext(argc)
		e.iconst(3)
		e.emit(0x86, 0x7c)
		ext(i)
		e.iconst(2)
		e.emit(0x86, 0x7c)
		e.emit(0xa7)
		e.emit(0x28, 0x02, 0x08) // i32.load offset=8: the 32-bit pointer
		e.emit(0xad)
	}
	e.emit(0x37, 0x03, 0x08) // i64.store offset=8
	local(0x20, i)
	i32(1)
	e.emit(0x6a)
	local(0x21, i)
	e.emit(0x0c, 0x00) // br 0
	e.emit(0x0b, 0x0b) // end loop; end block
	if err := base(); err != nil {
		return err
	}
	addr0()
	ext(argc)
	e.emit(0x37, 0x03, 0x00) // i64.store: argc
	return nil
}
