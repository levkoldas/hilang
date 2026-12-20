package backend

import (
	"errors"
	"fmt"
	"math/bits"
)

// icode is a function compiled for the interpreter: its registers and
// stack slots numbered densely into a frame, its operands, branch targets
// and phi arguments resolved, its callees and constant addresses looked
// up, and each instruction classified once. It is compiled on a
// function's first call in a run and lives for that run (functions do not
// change while an interpreter runs); its meaning is exactly the
// function's.
type icode struct {
	fn     *Function
	blocks []iblock
	// entry is the edge into the first block, whose predecessor label is
	// empty.
	entry iedge
	// nregs and nslots size the frame, maxPhi its phi buffer.
	nregs, nslots, maxPhi int
	// frameWords sizes the activation's frame blocks (OpFrameLoad,
	// OpFrameStore, OpFrameAddr): word i is the one 8·(i+1) bytes below
	// the frame pointer.
	frameWords int
	// low is the register index of each VReg ID below 64 (-1 when the
	// function has none): the registers an instruction's clobbers
	// destroy once registers are allocated.
	low [64]int32
	// bad are the operands of a kind the interpreter does not read.
	bad []Value
}

type iblock struct {
	label string
	// phiDst are the registers the block's leading phis write.
	phiDst []int32
	insts  []iinst
	term   iterm
}

// iedge is a control transfer into block target from a predecessor
// labeled pred; args are the values of target's phis along it.
type iedge struct {
	target int
	pred   string
	args   []ioperand
}

type iterm struct {
	kind  TermKind
	cmp   Cond
	a, b  ioperand
	value ioperand
	// edges are the transfers of a branch (its target) and of an if (then
	// and else).
	edges [2]iedge
}

// Operand kinds.
const (
	ioImm     uint8 = iota // the immediate imm
	ioReg                  // register idx; imm is its VReg ID
	ioSlot                 // stack slot idx; imm is its ID
	ioNone                 // no operand: 0
	ioBad                  // bad[idx], an operand kind the interpreter does not read
	ioMissing              // a phi without an argument for the edge's predecessor
)

type ioperand struct {
	kind uint8
	idx  int32
	imm  uint64
}

// Instruction classes.
const (
	icArith        uint8 = iota // evalOp on A and B
	icFloat                     // evalFloatInterp on A and B
	icParam                     // parameter imm
	icArgv                      // the argument block
	icCall                      // callee on args
	icEffect                    // a system call, atomic or task operation on args
	icProfileBase               // the profile counters' address
	icDataAddr                  // the constant address imm
	icNoData                    // the address of a constant the module lacks
	icLatePhi                   // a phi after a non-phi
	icMemory                    // an arena operation on A, B, C, D
	icPrefetch                  // a hint
	icSelect                    // C when A cmp B holds, else D
	icFuncAddr                  // the code address imm
	icCallIndirect              // the function at code address A on args
	icFrame                     // a frame access on A, B, C, D
)

type iinst struct {
	class   uint8
	op      Opcode
	cmp     Cond
	checked bool
	// tail marks a call in tail position (tailReturns): only copies of
	// its result run before the function returns it.
	tail    bool
	dstKind ValueKind
	dst     int32
	ops     [4]ioperand
	args    []ioperand
	imm     uint64
	src     *Inst
	callee  *Function
	code    *icode // callee's code, resolved on the first call
}

// iframe is the storage of one activation: registers and slots with
// whether each holds a value, the phi buffer, call arguments, the
// arguments of the function a tail call made this activation's, and the
// frame pointer, below which memory holds the frame blocks' words.
type iframe struct {
	regs   []ireg
	slots  []ireg
	phis   []uint64
	args   []uint64
	params []uint64
	fp     uint64
}

type ireg struct {
	v  uint64
	ok bool
}

// numbering assigns dense indices to the IDs of one kind of storage.
type numbering struct {
	table []int32 // ID → index+1, for 0 ≤ ID < len(table)
	other map[int]int32
	n     int32
}

func (r *numbering) index(id int) int32 {
	if uint(id) < uint(len(r.table)) {
		if i := r.table[id]; i > 0 {
			return i - 1
		}
		r.table[id] = r.n + 1
	} else {
		if i, ok := r.other[id]; ok {
			return i
		}
		if r.other == nil {
			r.other = make(map[int]int32)
		}
		r.other[id] = r.n
	}
	r.n++
	return r.n - 1
}

// numberingFor sizes the direct table of IDs up to maxID; IDs beyond a
// table that would be sparse are mapped.
func numberingFor(maxID, count int) numbering {
	if maxID < 0 || maxID > 4*count+64 {
		return numbering{}
	}
	return numbering{table: make([]int32, maxID+1)}
}

type icompiler struct {
	in          *irInterpreter
	c           *icode
	regs, slots numbering
}

func (k *icompiler) operand(v Value) ioperand {
	switch v.Kind {
	case Immediate:
		return ioperand{kind: ioImm, imm: v.Imm}
	case VReg:
		return ioperand{kind: ioReg, idx: k.regs.index(v.ID), imm: uint64(int64(v.ID))}
	case StackSlot:
		return ioperand{kind: ioSlot, idx: k.slots.index(v.ID), imm: uint64(int64(v.ID))}
	case NoValue:
		return ioperand{kind: ioNone}
	}
	k.c.bad = append(k.c.bad, v)
	return ioperand{kind: ioBad, idx: int32(len(k.c.bad) - 1)}
}

// edge resolves the transfer into block target from the block labeled
// pred: target's leading phis read their arguments for pred.
func (k *icompiler) edge(fn *Function, target int, pred string) iedge {
	e := iedge{target: target, pred: pred}
	b := &fn.Blocks[target]
	if n := phiCount(b); n > 0 {
		e.args = make([]ioperand, n)
		for i := range n {
			v, ok := phiArgFor(&b.Insts[i], pred)
			if !ok {
				e.args[i] = ioperand{kind: ioMissing}
				continue
			}
			e.args[i] = k.operand(v)
		}
	}
	return e
}

// compile translates fn for this interpreter (its callees and constants).
func (in *irInterpreter) compile(fn *Function) *icode {
	c := &icode{fn: fn, blocks: make([]iblock, len(fn.Blocks))}
	maxReg, maxSlot, count := -1, -1, 0
	note := func(v Value) {
		switch v.Kind {
		case VReg:
			maxReg = max(maxReg, v.ID)
			if v.ID < 0 {
				maxReg = 1 << 62
			}
		case StackSlot:
			maxSlot = max(maxSlot, v.ID)
			if v.ID < 0 {
				maxSlot = 1 << 62
			}
		}
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			count++
			if inst.Op == OpPhi {
				note(Value{Kind: VReg, ID: inst.Dst.ID})
			}
			note(inst.Dst)
			note(inst.A)
			note(inst.B)
			note(inst.C)
			note(inst.D)
			for _, v := range inst.Args {
				note(v)
			}
			for _, p := range inst.Phi {
				note(p.Value)
			}
		}
		note(b.Term.A)
		note(b.Term.B)
		note(b.Term.Value)
	}
	k := &icompiler{in: in, c: c, regs: numberingFor(maxReg, count), slots: numberingFor(maxSlot, count)}
	index := blockIndex(fn)
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		cb := &c.blocks[bi]
		cb.label = b.Label
		n := phiCount(b)
		c.maxPhi = max(c.maxPhi, n)
		cb.phiDst = make([]int32, n)
		for i := range n {
			// A phi writes the register its destination's ID names.
			cb.phiDst[i] = k.regs.index(b.Insts[i].Dst.ID)
		}
		cb.insts = make([]iinst, len(b.Insts)-n)
		for ii := n; ii < len(b.Insts); ii++ {
			ci := &cb.insts[ii-n]
			k.inst(ci, &b.Insts[ii])
			if isCall(b.Insts[ii].Op) && b.Insts[ii].Dst.Kind != NoValue {
				_, ci.tail = tailReturns(fn, index, bi, ii)
			}
		}
		t := &b.Term
		ct := &cb.term
		ct.kind, ct.cmp = t.Kind, t.Cmp
		ct.a, ct.b, ct.value = k.operand(t.A), k.operand(t.B), k.operand(t.Value)
		switch t.Kind {
		case TermBranch:
			ct.edges[0] = k.edge(fn, index[t.Then], b.Label)
		case TermIf:
			ct.edges[0] = k.edge(fn, index[t.Then], b.Label)
			ct.edges[1] = k.edge(fn, index[t.Else], b.Label)
		}
	}
	if len(fn.Blocks) > 0 {
		c.entry = k.edge(fn, 0, "")
	}
	c.nregs, c.nslots = int(k.regs.n), int(k.slots.n)
	for id := range c.low {
		c.low[id] = -1
		if id < len(k.regs.table) {
			c.low[id] = k.regs.table[id] - 1
		} else if i, ok := k.regs.other[id]; ok {
			c.low[id] = i
		}
	}
	return c
}

func (k *icompiler) inst(ci *iinst, inst *Inst) {
	ci.src, ci.op, ci.cmp = inst, inst.Op, inst.Cmp
	ci.dstKind = inst.Dst.Kind
	switch inst.Dst.Kind {
	case VReg:
		ci.dst = k.regs.index(inst.Dst.ID)
	case StackSlot:
		ci.dst = k.slots.index(inst.Dst.ID)
	}
	all := func() {
		for i, v := range [4]Value{inst.A, inst.B, inst.C, inst.D} {
			ci.ops[i] = k.operand(v)
		}
	}
	args := func() {
		ci.args = make([]ioperand, len(inst.Args))
		for i, v := range inst.Args {
			ci.args[i] = k.operand(v)
		}
	}
	switch inst.Op {
	case OpLoadParam:
		ci.class, ci.imm = icParam, inst.B.Imm
	case OpArgv:
		ci.class = icArgv
	case OpCall:
		ci.class, ci.callee = icCall, k.in.callee(inst.Target)
		args()
	case OpSys, OpAtomic, OpSpawn, OpJoin:
		ci.class = icEffect
		args()
	case OpProfileBase:
		ci.class = icProfileBase
	case OpDataAddr:
		ci.class = icNoData
		if sym, ok := k.in.m.rodata.symbol(inst.Target); ok {
			ci.class, ci.imm = icDataAddr, interpreterRodataBase+uint64(sym.Offset)
		}
	case OpPhi:
		ci.class = icLatePhi
	case OpAlloc, OpLoad, OpStore, OpLoadByte, OpStoreByte, OpHeapMark, OpHeapReset, OpFence, OpVector,
		OpRegionEnter, OpRegionExit, OpFreeTop:
		ci.class = icMemory
		all()
		args()
	case OpPrefetch:
		ci.class = icPrefetch
	case OpFuncAddr:
		ci.class = icNoData
		for i := range k.in.m.Functions {
			if k.in.m.Functions[i].Name == inst.Target {
				ci.class, ci.imm = icFuncAddr, interpreterCodeBase+16*uint64(i)
			}
		}
	case OpCallIndirect:
		ci.class = icCallIndirect
		all()
		args()
	case OpFrameLoad, OpFrameStore, OpFrameAddr, OpBlockLoad, OpBlockStore:
		ci.class = icFrame
		all()
		if inst.Op != OpBlockLoad && inst.Op != OpBlockStore && inst.B.Kind == Immediate {
			k.c.frameWords = max(k.c.frameWords, int(min(inst.B.Imm, bpfCombinedStack)/8))
		}
	case OpMMIORead, OpMMIOWrite:
		ci.class = icMemory
		all()
	case OpSelect:
		ci.class = icSelect
		all()
	default:
		ci.class, ci.checked = icArith, isCheckedOp(inst.Op)
		if isFloatOp(inst.Op) {
			ci.class = icFloat
		}
		ci.ops[0], ci.ops[1] = k.operand(inst.A), k.operand(inst.B)
	}
}

// codeOf is fn's code for this run.
func (in *irInterpreter) codeOf(fn *Function) *icode {
	if c, ok := in.code[fn]; ok {
		return c
	}
	if in.code == nil {
		in.code = make(map[*Function]*icode)
	}
	c := in.compile(fn)
	in.code[fn] = c
	return c
}

// frame is the activation storage at depth, sized and emptied for c.
// Calls at one depth run one after another, so each depth's storage is
// reused. The frame of depth d ends at interpreterFrameBase +
// bpfCombinedStack·(d+1), so no two live frames overlap and an address
// into one (OpFrameAddr) stays valid while its activation runs.
func (in *irInterpreter) frame(depth int, c *icode) *iframe {
	for len(in.frames) <= depth {
		in.frames = append(in.frames, &iframe{})
	}
	f := in.frames[depth]
	f.regs = resized(f.regs, c.nregs)
	f.slots = resized(f.slots, c.nslots)
	if cap(f.phis) < c.maxPhi {
		f.phis = make([]uint64, c.maxPhi)
	}
	f.fp = interpreterFrameBase + bpfCombinedStack*uint64(depth+1)
	for i := range uint64(c.frameWords) {
		in.store(f.fp-8*(i+1), 0)
	}
	return f
}

// frameOp performs a frame or block operation on its operand values ops
// (A to D) in activation f of c, in block label: a frame access reads or
// writes word A of the block B bytes below the frame pointer, a block
// access word A of the block at address B, either exiting with
// trapExitCode outside the block's C (store: D) words; OpFrameAddr is
// the address B bytes below the frame pointer.
func (in *irInterpreter) frameOp(c *icode, label string, f *iframe, op Opcode, ops [4]uint64) (uint64, error) {
	if op == OpFrameAddr {
		if ops[1]%8 != 0 || ops[1]/8 > uint64(c.frameWords) {
			return 0, fmt.Errorf("%s/%s: frame address %d bytes below the frame pointer", c.fn.Name, label, ops[1])
		}
		return f.fp - ops[1], nil
	}
	store := op == OpFrameStore || op == OpBlockStore
	words := ops[2]
	if store {
		words = ops[3]
	}
	if ops[0] >= words {
		return 0, exitSignal{code: trapExitCode}
	}
	addr := ops[1] + 8*ops[0]
	if op == OpFrameLoad || op == OpFrameStore {
		at := ops[1]/8 - ops[0] - 1
		if ops[1]%8 != 0 || at >= uint64(c.frameWords) {
			return 0, fmt.Errorf("%s/%s: frame access %d bytes below the frame pointer", c.fn.Name, label, ops[1]-8*ops[0])
		}
		addr = f.fp - ops[1] + 8*ops[0]
	}
	if store {
		in.store(addr, ops[2])
		return 0, nil
	}
	return in.load(addr), nil
}

// resized is s with n empty entries.
func resized(s []ireg, n int) []ireg {
	if cap(s) < n {
		return make([]ireg, n)
	}
	s = s[:n]
	clear(s)
	return s
}

// read is the value of operand o in f, or the error of reading what
// holds none.
func (f *iframe) read(c *icode, o *ioperand) (uint64, error) {
	if v, err := f.get(o); err == nil {
		return v, nil
	}
	return f.readSlow(c, o)
}

// errSlowRead is get's report of an operand only readSlow reads.
var errSlowRead = errors.New("operand needs readSlow")

// get is read's common cases, inlined: a defined register or an
// immediate; any other operand is errSlowRead.
func (f *iframe) get(o *ioperand) (uint64, error) {
	if o.kind == ioReg {
		if r := f.regs[o.idx]; r.ok {
			return r.v, nil
		}
	} else if o.kind == ioImm {
		return o.imm, nil
	}
	return 0, errSlowRead
}

// readSlow is read of any operand.
func (f *iframe) readSlow(c *icode, o *ioperand) (uint64, error) {
	switch o.kind {
	case ioReg:
		if r := f.regs[o.idx]; r.ok {
			return r.v, nil
		}
		return 0, fmt.Errorf("%s: read of undefined v%d", c.fn.Name, int64(o.imm))
	case ioImm:
		return o.imm, nil
	case ioSlot:
		if r := f.slots[o.idx]; r.ok {
			return r.v, nil
		}
		return 0, fmt.Errorf("%s: read of undefined slot %d", c.fn.Name, int64(o.imm))
	case ioNone:
		return 0, nil
	}
	return 0, fmt.Errorf("%s: unsupported operand %v", c.fn.Name, c.bad[o.idx])
}

// clobber empties the registers among IDs 0..63 that mask destroys.
func (f *iframe) clobber(c *icode, mask uint64) {
	for ; mask != 0; mask &= mask - 1 {
		if i := c.low[bits.TrailingZeros64(mask)]; i >= 0 {
			f.regs[i].ok = false
		}
	}
}

func (in *irInterpreter) call(fn *Function, args []uint64, depth int) (uint64, error) {
	if depth > 10_000 {
		return 0, errFuel
	}
	if in.onCall != nil {
		if err := in.onCall(fn.Name, depth, args); err != nil {
			return 0, err
		}
	}
	if depth == 0 {
		// A new run: the functions may have changed since the last. Its
		// threads end with it.
		clear(in.code)
		r, err := in.exec(in.codeOf(fn), args, depth)
		in.stopThreads()
		return r, err
	}
	return in.exec(in.codeOf(fn), args, depth)
}

// exec runs c's function on args at depth. A call in tail position
// replaces the activation (choices.md C23), as on every target, so a
// chain of tail calls of any length runs at one depth; an activation
// with frame blocks keeps its frame, which the callee may address.
func (in *irInterpreter) exec(c *icode, args []uint64, depth int) (uint64, error) {
	f := in.frame(depth, c)
	edge := &c.entry
	bi := 0
run:
	for {
		in.fuel--
		if in.fuel < 0 {
			return 0, errFuel
		}
		b := &c.blocks[bi]
		// Phis read their arguments simultaneously.
		if n := len(edge.args); n > 0 {
			phis := f.phis[:n]
			for i := range edge.args {
				o := &edge.args[i]
				if o.kind == ioMissing {
					return 0, fmt.Errorf("%s/%s: phi without argument for %q", c.fn.Name, b.label, edge.pred)
				}
				x, err := f.get(o)
				if err != nil {
					x, err = f.readSlow(c, o)
				}
				if err != nil {
					return 0, err
				}
				phis[i] = x
			}
			for i, d := range b.phiDst {
				f.regs[d] = ireg{v: phis[i], ok: true}
			}
		}
		for ii := range b.insts {
			inst := &b.insts[ii]
			var result uint64
			switch inst.class {
			case icArith, icFloat:
				a, err := f.get(&inst.ops[0])
				if err != nil {
					a, err = f.readSlow(c, &inst.ops[0])
				}
				if err != nil {
					return 0, err
				}
				x, err := f.get(&inst.ops[1])
				if err != nil {
					x, err = f.readSlow(c, &inst.ops[1])
				}
				if err != nil {
					return 0, err
				}
				var ok bool
				if inst.class == icFloat {
					result, ok = evalFloatInterp(inst.op, a, x)
				} else {
					result, ok = evalOp(inst.op, a, x)
				}
				if !ok {
					if inst.checked {
						return 0, exitSignal{code: overflowExitCode}
					}
					return 0, errTrap
				}
			case icParam:
				if int(inst.imm) < len(args) {
					result = args[inst.imm]
				}
			case icArgv:
				result = in.argvBlock()
			case icCall:
				if inst.callee == nil {
					return 0, fmt.Errorf("%s: unknown callee %q", c.fn.Name, inst.src.Target)
				}
				var callArgs []uint64
				if in.onCall != nil {
					// An observer may keep the arguments it is shown.
					callArgs = make([]uint64, len(inst.args))
				} else {
					// The callee's arguments live in this frame until
					// it returns.
					if cap(f.args) < len(inst.args) {
						f.args = make([]uint64, len(inst.args))
					}
					callArgs = f.args[:len(inst.args)]
				}
				for k := range inst.args {
					x, err := f.get(&inst.args[k])
					if err != nil {
						x, err = f.readSlow(c, &inst.args[k])
					}
					if err != nil {
						return 0, err
					}
					callArgs[k] = x
				}
				if inst.tail && c.frameWords == 0 {
					var err error
					if args, err = in.tailArgs(f, inst.callee.Name, callArgs, depth); err != nil {
						return 0, err
					}
					if inst.code == nil {
						inst.code = in.codeOf(inst.callee)
					}
					c = inst.code
					f, edge, bi = in.frame(depth, c), &c.entry, 0
					continue run
				}
				r, err := in.callCompiled(inst, callArgs, depth+1)
				if err != nil {
					return 0, err
				}
				result = r
			case icEffect:
				vals := make([]uint64, len(inst.args))
				for k := range inst.args {
					x, err := f.get(&inst.args[k])
					if err != nil {
						x, err = f.readSlow(c, &inst.args[k])
					}
					if err != nil {
						return 0, err
					}
					vals[k] = x
				}
				r, err := in.effect(inst.src, vals, depth)
				if err != nil {
					return 0, err
				}
				result = r
			case icProfileBase:
				result = profileBaseAddr
			case icDataAddr, icFuncAddr:
				result = inst.imm
			case icCallIndirect:
				code, err := f.get(&inst.ops[0])
				if err != nil {
					code, err = f.readSlow(c, &inst.ops[0])
				}
				if err != nil {
					return 0, err
				}
				callee, err := in.codeAt(code)
				if err != nil {
					return 0, fmt.Errorf("%s/%s: %w", c.fn.Name, b.label, err)
				}
				callArgs := make([]uint64, len(inst.args))
				for k := range inst.args {
					x, err := f.get(&inst.args[k])
					if err != nil {
						x, err = f.readSlow(c, &inst.args[k])
					}
					if err != nil {
						return 0, err
					}
					callArgs[k] = x
				}
				if inst.tail && c.frameWords == 0 {
					if args, err = in.tailArgs(f, callee.Name, callArgs, depth); err != nil {
						return 0, err
					}
					c = in.codeOf(callee)
					f, edge, bi = in.frame(depth, c), &c.entry, 0
					continue run
				}
				r, err := in.call(callee, callArgs, depth+1)
				if err != nil {
					return 0, err
				}
				result = r
			case icNoData:
				return 0, fmt.Errorf("%s/%s: unknown constant %q", c.fn.Name, b.label, inst.src.Target)
			case icLatePhi:
				return 0, fmt.Errorf("%s/%s: phi after non-phi", c.fn.Name, b.label)
			case icMemory, icSelect, icFrame:
				var ops [4]uint64
				for k := range inst.ops {
					x, err := f.get(&inst.ops[k])
					if err != nil {
						x, err = f.readSlow(c, &inst.ops[k])
					}
					if err != nil {
						return 0, err
					}
					ops[k] = x
				}
				if inst.class == icSelect {
					result = ops[3]
					if inst.cmp.Holds(ops[0], ops[1]) {
						result = ops[2]
					}
					break
				}
				if inst.class == icFrame {
					r, err := in.frameOp(c, b.label, f, inst.op, ops)
					if err != nil {
						return 0, err
					}
					result = r
					break
				}
				var args []uint64
				if len(inst.args) > 0 {
					args = make([]uint64, len(inst.args))
					for k := range inst.args {
						x, err := f.get(&inst.args[k])
						if err != nil {
							x, err = f.readSlow(c, &inst.args[k])
						}
						if err != nil {
							return 0, err
						}
						args[k] = x
					}
				}
				r, err := in.memory(inst.src, ops, args)
				if err != nil {
					return 0, err
				}
				result = r
			case icPrefetch:
				// A hint: nothing to compute.
			}
			if in.rf != nil {
				if mask := clobberMask(in.rf, inst.src); mask != 0 {
					f.clobber(c, mask)
				}
			}
			switch inst.dstKind {
			case VReg:
				f.regs[inst.dst] = ireg{v: result, ok: true}
			case StackSlot:
				f.slots[inst.dst] = ireg{v: result, ok: true}
			}
		}
		t := &b.term
		switch t.kind {
		case TermReturn:
			return f.read(c, &t.value)
		case TermExit:
			x, err := f.get(&t.value)
			if err != nil {
				x, err = f.readSlow(c, &t.value)
			}
			if err != nil {
				return 0, err
			}
			return 0, exitSignal{code: x}
		case TermBranch:
			edge = &t.edges[0]
			bi = edge.target
		case TermIf:
			a, err := f.get(&t.a)
			if err != nil {
				a, err = f.readSlow(c, &t.a)
			}
			if err != nil {
				return 0, err
			}
			x, err := f.get(&t.b)
			if err != nil {
				x, err = f.readSlow(c, &t.b)
			}
			if err != nil {
				return 0, err
			}
			edge = &t.edges[1]
			if t.cmp.Holds(a, x) {
				edge = &t.edges[0]
			}
			bi = edge.target
		}
	}
}

// tailArgs are the arguments of a tail call of fn from activation f at
// depth, after onCall observes it (at the caller's depth: the callee
// replaces the caller). Without an observer callArgs is f's call buffer,
// which the callee's own calls reuse, so they move to f.params.
func (in *irInterpreter) tailArgs(f *iframe, fn string, callArgs []uint64, depth int) ([]uint64, error) {
	if in.onCall != nil {
		// callArgs is the observer's to keep, and the callee's.
		return callArgs, in.onCall(fn, depth, callArgs)
	}
	f.params = append(f.params[:0], callArgs...)
	return f.params, nil
}

// callCompiled calls inst's callee on args at depth, its code resolved
// once per run.
func (in *irInterpreter) callCompiled(inst *iinst, args []uint64, depth int) (uint64, error) {
	if depth > 10_000 {
		return 0, errFuel
	}
	if in.onCall != nil {
		if err := in.onCall(inst.callee.Name, depth, args); err != nil {
			return 0, err
		}
	}
	if inst.code == nil {
		inst.code = in.codeOf(inst.callee)
	}
	return in.exec(inst.code, args, depth)
}
