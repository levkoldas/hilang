package backend

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strconv"

	"hilang/internal/bv"
)

// irInterpreter executes backend IR in SSA form (phis) or after SSA
// destruction (copies). It is the semantic oracle for optimizer tests.
type irInterpreter struct {
	m           *Module
	replacement *Function // optional snapshot for calls back into the function being validated
	args        []uint64
	fuel        int
	funcs       map[string]*Function
	firstPage   *[memPage]byte // most runs touch at most one arena page
	firstPageID uint64
	mem         map[uint64]*[memPage]byte // additional pages; unwritten bytes read as zero
	heap        uint64
	// rf, once registers are allocated, is the register file whose
	// clobbers each instruction applies: a value read after an
	// instruction destroyed its register is an error.
	rf *regFile
	// trace is the system calls made, in order; tasks the result of each
	// spawned task by the address of its task block.
	trace []sysEvent
	tasks map[uint64]uint64
	// onCall, when set, observes every function call before its body
	// runs; an error it returns aborts the run (Interpret).
	onCall func(fn string, depth int, args []uint64) error
	// stdout, when non-nil, collects the bytes written to file
	// descriptor 1 (Interpret).
	stdout *[]byte
	// host, when non-nil, performs system calls on the host's files
	// (Interpret); otherwise they are modeled deterministically.
	host *hostFiles
	// successors caches each function's branch targets, resolved on its
	// first call (functions do not change while an interpreter runs).
	successors map[*Function]blockSuccessors
}

// blockSuccessors is the index of each block's then and else targets
// (a branch's target is its then), and the block storage they were
// resolved in.
type blockSuccessors struct {
	first *Block
	succ  [][2]int
}

// successorsOf returns fn's block successors, resolved once per block
// storage.
func (in *irInterpreter) successorsOf(fn *Function) [][2]int {
	var first *Block
	if len(fn.Blocks) > 0 {
		first = &fn.Blocks[0]
	}
	if s, ok := in.successors[fn]; ok && s.first == first && len(s.succ) == len(fn.Blocks) {
		return s.succ
	}
	if in.successors == nil {
		in.successors = make(map[*Function]blockSuccessors)
	}
	index := blockIndex(fn)
	succ := make([][2]int, len(fn.Blocks))
	for i := range fn.Blocks {
		t := &fn.Blocks[i].Term
		succ[i] = [2]int{index[t.Then], index[t.Else]}
	}
	in.successors[fn] = blockSuccessors{first: first, succ: succ}
	return succ
}

// sysEvent is one system call the interpreter performed.
type sysEvent struct {
	name string
	args []uint64
}

// memPage is the size of the interpreter's memory pages.
const memPage = 4096

func (in *irInterpreter) page(id uint64) *[memPage]byte {
	if id == in.firstPageID && in.firstPage != nil {
		return in.firstPage
	}
	return in.mem[id]
}

func (in *irInterpreter) writePage(id uint64) *[memPage]byte {
	if p := in.page(id); p != nil {
		return p
	}
	p := new([memPage]byte)
	if in.firstPage == nil {
		in.firstPage, in.firstPageID = p, id
	} else {
		if in.mem == nil {
			in.mem = make(map[uint64]*[memPage]byte)
		}
		in.mem[id] = p
	}
	return p
}

func (in *irInterpreter) loadByte(addr uint64) byte {
	if p := in.page(addr / memPage); p != nil {
		return p[addr%memPage]
	}
	return 0
}

func (in *irInterpreter) storeByte(addr uint64, v byte) {
	in.writePage(addr / memPage)[addr%memPage] = v
}

// profileBaseAddr is where the interpreter places the profile counters.
const profileBaseAddr = 1 << 19

// canonicalNaN is the NaN the interpreter produces for every NaN result.
const canonicalNaN = 0x7FF8000000000000

var errTrap = errors.New("trap")
var errFuel = errors.New("out of fuel")

type exitSignal struct{ code uint64 }

func (e exitSignal) Error() string { return fmt.Sprintf("exit %d", e.code) }

const interpreterHeapBase = 1 << 20

// interpreterRodataBase is where the interpreter places the module's
// constant pool (and the writable data after it), far from the arena so
// no allocation reaches it; interpreterArgvBase is its argument block.
const (
	interpreterRodataBase = 1 << 40
	interpreterArgvBase   = 1 << 39
)

// argvBlock lays out the argument block OpArgv addresses: argc, the
// string addresses, then the strings: the program name "hilang" and the
// decimal renderings of the run's argument values, the command line a
// native run with those values gets.
func (in *irInterpreter) argvBlock() uint64 {
	argv := []string{"hilang"}
	for _, a := range in.args {
		argv = append(argv, strconv.FormatInt(int64(a), 10))
	}
	in.store(interpreterArgvBase, uint64(len(argv)))
	at := uint64(interpreterArgvBase + 8*(len(argv)+1))
	for i, arg := range argv {
		in.store(interpreterArgvBase+8*uint64(i+1), at)
		for k := range len(arg) {
			in.storeByte(at+uint64(k), arg[k])
		}
		in.storeByte(at+uint64(len(arg)), 0)
		at += uint64(len(arg)) + 1
	}
	return interpreterArgvBase
}

func newInterpreter(m *Module, args []uint64) *irInterpreter {
	in := &irInterpreter{m: m, args: args, fuel: 2_000_000, heap: interpreterHeapBase}
	in.indexFunctions()
	if m.rodata != nil {
		for i, c := range m.rodata.bytes {
			if c != 0 {
				in.storeByte(interpreterRodataBase+uint64(i), c)
			}
		}
	}
	return in
}

// indexFunctions mirrors replacing the first matching function in the
// module, or appending the replacement if no original exists. The index
// remains last-wins for duplicate names, just like an ordinary module.
func (in *irInterpreter) indexFunctions() {
	replacement := in.replacement
	in.funcs = make(map[string]*Function, len(in.m.Functions))
	for i := range in.m.Functions {
		fn := &in.m.Functions[i]
		if replacement != nil && fn.Name == replacement.Name {
			fn, replacement = replacement, nil
		}
		in.funcs[fn.Name] = fn
	}
	if replacement != nil {
		in.funcs[replacement.Name] = replacement
	}
}

func (in *irInterpreter) callee(name string) *Function {
	if in.funcs == nil {
		in.indexFunctions()
	}
	return in.funcs[name]
}

// resetRun starts an independent differential run. Keep hot pages for
// reuse, but bound how much previously touched memory stays resident.
func (in *irInterpreter) resetRun(fuel int) {
	in.heap, in.fuel = interpreterHeapBase, fuel
	if in.firstPage != nil {
		clear(in.firstPage[:])
	}
	if len(in.mem) >= 32 {
		in.mem = nil
	} else {
		for _, p := range in.mem {
			clear(p[:])
		}
	}
	clear(in.tasks)
	clear(in.trace)
	in.trace = in.trace[:0]
}

// run executes the entry function and returns the exit status.
func (in *irInterpreter) run() (uint64, error) {
	entry := in.funcs[in.m.Entry]
	if entry == nil {
		return 0, fmt.Errorf("no entry")
	}
	_, err := in.call(entry, nil, 0)
	if exit, ok := err.(exitSignal); ok {
		return exit.code, nil
	}
	if err == nil {
		return 0, fmt.Errorf("entry returned without exiting")
	}
	return 0, err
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
	// Keep the physical register bank separate from the upper bank of
	// dense SSA IDs: allocated instructions clobber only the low bank.
	var regs, high [64]uint64
	var assigned, assignedHigh uint64
	var sparse map[int]uint64
	write := func(id int, x uint64) {
		if uint(id) < uint(len(regs)) {
			regs[id] = x
			assigned |= 1 << uint(id)
			return
		}
		if j := uint(id - len(regs)); j < uint(len(high)) {
			high[j] = x
			assignedHigh |= 1 << j
			return
		}
		if sparse == nil {
			sparse = make(map[int]uint64)
		}
		sparse[id] = x
	}
	var slots map[int]uint64
	succ := in.successorsOf(fn)
	var inlinePhis [8]uint64
	phis := inlinePhis[:]
	get := func(v Value) (uint64, error) {
		switch v.Kind {
		case Immediate:
			return v.Imm, nil
		case VReg:
			if uint(v.ID) < uint(len(regs)) {
				if assigned&(1<<uint(v.ID)) != 0 {
					return regs[v.ID], nil
				}
			} else if j := uint(v.ID - len(regs)); j < uint(len(high)) {
				if assignedHigh&(1<<j) != 0 {
					return high[j], nil
				}
			} else if x, ok := sparse[v.ID]; ok {
				return x, nil
			}
			return 0, fmt.Errorf("%s: read of undefined v%d", fn.Name, v.ID)
		case StackSlot:
			x, ok := slots[v.ID]
			if !ok {
				return 0, fmt.Errorf("%s: read of undefined slot %d", fn.Name, v.ID)
			}
			return x, nil
		case NoValue:
			return 0, nil
		}
		return 0, fmt.Errorf("%s: unsupported operand %v", fn.Name, v)
	}
	bi, pred := 0, ""
	for {
		in.fuel--
		if in.fuel < 0 {
			return 0, errFuel
		}
		b := &fn.Blocks[bi]
		// Phis read their arguments simultaneously.
		n := phiCount(b)
		if n > len(phis) {
			phis = make([]uint64, n)
		}
		for ii := range n {
			v, ok := phiArgFor(&b.Insts[ii], pred)
			if !ok {
				return 0, fmt.Errorf("%s/%s: phi without argument for %q", fn.Name, b.Label, pred)
			}
			x, err := get(v)
			if err != nil {
				return 0, err
			}
			phis[ii] = x
		}
		for ii := range n {
			write(b.Insts[ii].Dst.ID, phis[ii])
		}
		for ii := n; ii < len(b.Insts); ii++ {
			inst := &b.Insts[ii]
			var result uint64
			switch inst.Op {
			case OpLoadParam:
				if int(inst.B.Imm) < len(args) {
					result = args[inst.B.Imm]
				}
			case OpArgv:
				result = in.argvBlock()
			case OpCall:
				callee := in.callee(inst.Target)
				if callee == nil {
					return 0, fmt.Errorf("%s: unknown callee %q", fn.Name, inst.Target)
				}
				callArgs := make([]uint64, len(inst.Args))
				for k, v := range inst.Args {
					x, err := get(v)
					if err != nil {
						return 0, err
					}
					callArgs[k] = x
				}
				r, err := in.call(callee, callArgs, depth+1)
				if err != nil {
					return 0, err
				}
				result = r
			case OpSys, OpAtomic, OpSpawn, OpJoin:
				vals := make([]uint64, len(inst.Args))
				for k, v := range inst.Args {
					x, err := get(v)
					if err != nil {
						return 0, err
					}
					vals[k] = x
				}
				r, err := in.effect(inst, vals, depth)
				if err != nil {
					return 0, err
				}
				result = r
			case OpProfileBase:
				result = profileBaseAddr
			case OpDataAddr:
				sym, ok := in.m.rodata.symbol(inst.Target)
				if !ok {
					return 0, fmt.Errorf("%s/%s: unknown constant %q", fn.Name, b.Label, inst.Target)
				}
				result = interpreterRodataBase + uint64(sym.Offset)
			case OpPhi:
				return 0, fmt.Errorf("%s/%s: phi after non-phi", fn.Name, b.Label)
			case OpAlloc, OpLoad, OpStore, OpLoadByte, OpStoreByte, OpHeapMark, OpHeapReset, OpFence, OpVector,
				OpRegionEnter, OpRegionExit, OpFreeTop:
				var ops [4]uint64
				for k, v := range []Value{inst.A, inst.B, inst.C, inst.D} {
					x, err := get(v)
					if err != nil {
						return 0, err
					}
					ops[k] = x
				}
				r, err := in.memory(inst, ops)
				if err != nil {
					return 0, err
				}
				result = r
			case OpPrefetch:
				// A hint: nothing to compute.
			case OpSelect:
				var ops [4]uint64
				for k, v := range []Value{inst.A, inst.B, inst.C, inst.D} {
					x, err := get(v)
					if err != nil {
						return 0, err
					}
					ops[k] = x
				}
				result = ops[3]
				if inst.Cmp.Holds(ops[0], ops[1]) {
					result = ops[2]
				}
			default:
				a, err := get(inst.A)
				if err != nil {
					return 0, err
				}
				c, err := get(inst.B)
				if err != nil {
					return 0, err
				}
				r, ok := evalOp(inst.Op, a, c)
				if isFloatOp(inst.Op) {
					r, ok = evalFloatInterp(inst.Op, a, c)
				}
				if !ok {
					if isCheckedOp(inst.Op) {
						return 0, exitSignal{code: overflowExitCode}
					}
					return 0, errTrap
				}
				result = r
			}
			if in.rf != nil {
				assigned &^= clobberMask(in.rf, inst)
			}
			switch inst.Dst.Kind {
			case VReg:
				write(inst.Dst.ID, result)
			case StackSlot:
				if slots == nil {
					slots = make(map[int]uint64)
				}
				slots[inst.Dst.ID] = result
			}
		}
		t := &b.Term
		switch t.Kind {
		case TermReturn:
			return get(t.Value)
		case TermExit:
			x, err := get(t.Value)
			if err != nil {
				return 0, err
			}
			return 0, exitSignal{code: x}
		case TermBranch:
			pred, bi = b.Label, succ[bi][0]
		case TermIf:
			a, err := get(t.A)
			if err != nil {
				return 0, err
			}
			c, err := get(t.B)
			if err != nil {
				return 0, err
			}
			next := succ[bi][1]
			if t.Cmp.Holds(a, c) {
				next = succ[bi][0]
			}
			pred, bi = b.Label, next
		}
	}
}

func (in *irInterpreter) load(addr uint64) uint64 {
	off := int(addr % memPage)
	p := in.page(addr / memPage)
	if off <= memPage-8 {
		if p == nil {
			return 0
		}
		return binary.LittleEndian.Uint64(p[off:])
	}
	// Split an unaligned word at the page boundary. Adding to addr
	// also preserves the interpreter's wrap at the end of the address space.
	var word [8]byte
	n := memPage - off
	if p != nil {
		copy(word[:n], p[off:])
	}
	if q := in.page((addr + uint64(n)) / memPage); q != nil {
		copy(word[n:], q[:])
	}
	return binary.LittleEndian.Uint64(word[:])
}

func (in *irInterpreter) store(addr, v uint64) {
	off := int(addr % memPage)
	p := in.writePage(addr / memPage)
	if off <= memPage-8 {
		binary.LittleEndian.PutUint64(p[off:], v)
		return
	}
	var word [8]byte
	binary.LittleEndian.PutUint64(word[:], v)
	n := copy(p[off:], word[:])
	q := in.writePage((addr + uint64(n)) / memPage)
	copy(q[:], word[n:])
}

// memory executes an arena operation on operands A, B, C, D.
func (in *irInterpreter) memory(inst *Inst, ops [4]uint64) (uint64, error) {
	a, b, c, d := ops[0], ops[1], ops[2], ops[3]
	switch inst.Op {
	case OpAlloc:
		p := in.heap
		in.heap += 8 * a
		return p, nil
	case OpLoad:
		return in.load(a + 8*b), nil
	case OpStore:
		in.store(a+8*b, c)
	case OpLoadByte:
		return uint64(in.loadByte(a + b)), nil
	case OpStoreByte:
		in.storeByte(a+b, byte(c))
	case OpHeapMark, OpRegionEnter:
		return in.heap, nil
	case OpHeapReset, OpRegionExit:
		in.heap = a
	case OpFreeTop:
		if a+8*in.load(a-8) == in.heap {
			in.heap = a - 8
		}
	case OpVector:
		// Every element costs a unit of fuel.
		if d > uint64(max(in.fuel, 0)) {
			return 0, errFuel
		}
		in.fuel -= int(d)
		kind, steps, err := decodeProgram(inst.Target)
		if err != nil {
			return 0, err
		}
		usesY := false
		for _, s := range steps {
			usesY = usesY || s.a == "y" || s.b == "y"
		}
		expr := laneExpr(steps)
		lane := func(k uint64) uint64 {
			if expr == nil {
				return in.load(b + 8*k)
			}
			y := c
			if usesY {
				y = in.load(c + 8*k)
			}
			return bv.Eval(expr, []uint64{in.load(b + 8*k), y, c})
		}
		if name := reduction(kind); name != "" {
			acc := reduceIdentity(name)
			for k := range d {
				acc, _ = evalOp(map[string]Opcode{"add": OpAdd, "xor": OpXor, "or": OpOr, "and": OpAnd}[name], acc, lane(k))
			}
			return acc, nil
		}
		for k := range d {
			var v uint64
			switch kind {
			case "fill":
				v = c
			case "copy":
				v = in.load(b + 8*k)
			default:
				y := c
				if usesY {
					y = in.load(c + 8*k)
				}
				v = bv.Eval(expr, []uint64{in.load(b + 8*k), y, c})
			}
			in.store(a+8*k, v)
		}
	}
	return 0, nil
}

// effect executes a system call, atomic or task operation with argument
// values args. System calls are recorded in the trace and, unless the
// run uses the host's files, modeled deterministically: write reports all
// its bytes written, every other call returns 0. Atomics are sequential. A spawned task runs to completion at
// the spawn and join yields its stored result: a sequential schedule.
func (in *irInterpreter) effect(inst *Inst, args []uint64, depth int) (uint64, error) {
	switch inst.Op {
	case OpSys:
		in.trace = append(in.trace, sysEvent{name: inst.Target, args: args})
		if in.host != nil {
			return in.host.call(in, inst.Target, args), nil
		}
		if inst.Target == sysWrite {
			if in.stdout != nil && args[0] == 1 {
				for i := range args[2] {
					*in.stdout = append(*in.stdout, in.loadByte(args[1]+i))
				}
			}
			return args[2], nil
		}
		return 0, nil
	case OpAtomic:
		addr := args[0] + 8*args[1]
		old := in.load(addr)
		switch inst.Target {
		case atomicSet:
			in.store(addr, args[2])
		case atomicAdd:
			in.store(addr, old+args[2])
		case atomicCAS:
			if old == args[2] {
				in.store(addr, args[3])
			}
		}
		return old, nil
	case OpSpawn:
		callee := in.callee(inst.Target)
		if callee == nil {
			return 0, fmt.Errorf("unknown spawn target %q", inst.Target)
		}
		task := args[0]
		r, err := in.call(callee, []uint64{in.load(task + 16), in.load(task + 24)}, depth+1)
		if err != nil {
			return 0, err
		}
		in.store(task+8, r)
		if in.tasks == nil {
			in.tasks = make(map[uint64]uint64)
		}
		in.tasks[task] = r
		return 0, nil
	case OpJoin:
		r, ok := in.tasks[args[0]]
		if !ok {
			return 0, fmt.Errorf("join of a task never spawned")
		}
		return r, nil
	}
	return 0, fmt.Errorf("%s is not an effect", inst.Op)
}

// evalFloatInterp is evalFloat with NaN results computed, as the canonical
// quiet NaN, instead of refused.
func evalFloatInterp(op Opcode, a, b uint64) (uint64, bool) {
	if r, ok := evalFloat(op, a, b); ok {
		return r, true
	}
	if !isFloatOp(op) {
		return 0, false
	}
	return canonicalNaN, true
}

// Outcome kinds.
const (
	outReturned uint8 = iota
	outExited
	outTrapped
	outFuel
)

// outcome is the observable result of running a function: how it ended,
// the value it returned or exited with, and its system calls.
type outcome struct {
	kind  uint8
	value uint64
	trace []sysEvent
}

func (o outcome) equal(p outcome) bool {
	if o.kind != p.kind || o.value != p.value || len(o.trace) != len(p.trace) {
		return false
	}
	for i := range o.trace {
		a, b := o.trace[i], p.trace[i]
		if a.name != b.name || len(a.args) != len(b.args) {
			return false
		}
		for k := range a.args {
			if a.args[k] != b.args[k] {
				return false
			}
		}
	}
	return true
}

// callOutcome runs fn on args. Traps and running out of fuel are outcomes;
// an error means the code itself is malformed.
func (in *irInterpreter) callOutcome(fn *Function, args []uint64) (outcome, error) {
	r, err := in.call(fn, args, 0)
	o := outcome{value: r, trace: in.trace}
	// Calls propagate control signals unchanged, including through callees.
	switch err {
	case nil:
		o.kind = outReturned
	case errTrap:
		o.kind, o.value = outTrapped, 0
	case errFuel:
		o.kind, o.value = outFuel, 0
	default:
		exit, ok := err.(exitSignal)
		if !ok {
			return o, err
		}
		o.kind, o.value = outExited, exit.code
	}
	return o, nil
}
