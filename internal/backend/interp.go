package backend

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"strconv"
)

// irInterpreter executes backend IR in SSA form (phis) or after SSA
// destruction (copies). It is the semantic oracle for optimizer tests.
type irInterpreter struct {
	m           *Module
	replacement *Function // optional snapshot for calls back into the function being validated
	argv        []string  // the command line after the program name (argvBlock)
	fuel        int
	funcs       map[string]*Function
	firstPage   *[memPage]byte // most runs touch at most one arena page
	firstPageID uint64
	mem         map[uint64]*[memPage]byte // additional pages; unwritten bytes read as zero
	// lastPage is the page of mem last looked up (nil when none).
	lastPage   *[memPage]byte
	lastPageID uint64
	heap       uint64
	// rf, once registers are allocated, is the register file whose
	// clobbers each instruction applies: a value read after an
	// instruction destroyed its register is an error.
	rf *regFile
	// trace is the system calls made, in order; sched the schedule of
	// the run's threads once it spawned one (interp_threads.go), and
	// spawned the number of tasks it spawned (each one's arena).
	trace   []sysEvent
	sched   *ischeduler
	spawned int
	// arenas lists the live allocations of each arena in address order:
	// the main thread's, then each spawned task's (arenaIndex); allocs
	// counts the run's allocations, numbering them.
	arenas [][]ialloc
	allocs int
	// mmio is the device model OpMMIORead and OpMMIOWrite access: each
	// register by address.
	mmio map[uint64]uint64
	// onCall, when set, observes every function call before its body
	// runs; an error it returns aborts the run (Interpret).
	onCall func(fn string, depth int, args []uint64) error
	// stdout, when non-nil, collects the bytes written to file
	// descriptor 1 (Interpret).
	stdout *[]byte
	// host, when non-nil, performs system calls on the host's files
	// (Interpret); otherwise they are modeled deterministically.
	host *hostFiles
	// code is each function's compiled code for the current run
	// (interp_code.go), frames the activation storage at each call depth.
	code   map[*Function]*icode
	frames []*iframe
}

// sysEvent is one system call (or device access) the interpreter
// performed: its arguments, the allocation each addressed when the call
// ran (none for a device access), and the bytes of the memory the call
// reads (sysBuffers), in order.
type sysEvent struct {
	name string
	args []uint64
	at   []blockRef
	data []byte
}

// ialloc is an allocation of a run: its address, its size in words and
// its number in the run's allocation order.
type ialloc struct {
	start, words uint64
	seq          int
}

// blockRef is the allocation an address is in (seq) and its offset
// there; seq is -1 for an address of no allocation.
type blockRef struct {
	seq int
	off uint64
}

var noBlock = blockRef{seq: -1}

// arenaIndex is the index in arenas of the arena x lies in, or -1: the
// main thread's from interpreterHeapBase up to the argument block, a
// spawned task's in its interpreterThreadArenaBytes.
func (in *irInterpreter) arenaIndex(x uint64) int {
	switch {
	case x >= interpreterThreadArenaBase && x < interpreterThreadArenaBase+uint64(in.spawned)*interpreterThreadArenaBytes:
		return 1 + int((x-interpreterThreadArenaBase)/interpreterThreadArenaBytes)
	case x >= interpreterHeapBase && x < interpreterArgvBase:
		return 0
	}
	return -1
}

// allocated records the allocation of words words at p, in the running
// thread's arena.
func (in *irInterpreter) allocated(p, words uint64) {
	k := in.arenaIndex(p)
	if k < 0 {
		return
	}
	for len(in.arenas) <= k {
		in.arenas = append(in.arenas, nil)
	}
	in.arenas[k] = append(in.arenas[k], ialloc{start: p, words: words, seq: in.allocs})
	in.allocs++
}

// released ends the running thread's allocations at or above to, as
// its arena pointer moves down to to, and shortens the one to cuts
// through to its whole words below to (a buffer shrunk to what it holds):
// the memory above is free, and the allocations after reuse it.
func (in *irInterpreter) released(to uint64) {
	k := in.arenaIndex(in.heap)
	if k < 0 || k >= len(in.arenas) {
		return
	}
	blocks := in.arenas[k]
	for len(blocks) > 0 && blocks[len(blocks)-1].start >= to {
		blocks = blocks[:len(blocks)-1]
	}
	if n := len(blocks); n > 0 && blocks[n-1].start+8*blocks[n-1].words > to {
		blocks[n-1].words = (to - blocks[n-1].start) / 8
	}
	in.arenas[k] = blocks
}

// blockAt is the live allocation x addresses: the last one starting at
// or below x, when x is in it or just past its end.
func (in *irInterpreter) blockAt(x uint64) (ialloc, bool) {
	k := in.arenaIndex(x)
	if k < 0 || k >= len(in.arenas) {
		return ialloc{}, false
	}
	blocks := in.arenas[k]
	i, _ := slices.BinarySearchFunc(blocks, x, func(b ialloc, x uint64) int {
		if b.start <= x {
			return -1
		}
		return 1
	})
	if i == 0 {
		return ialloc{}, false
	}
	b := blocks[i-1]
	if x-b.start > 8*b.words {
		return ialloc{}, false
	}
	return b, true
}

// refAt is the allocation x addresses now and its offset there.
func (in *irInterpreter) refAt(x uint64) blockRef {
	if b, ok := in.blockAt(x); ok {
		return blockRef{seq: b.seq, off: x - b.start}
	}
	return noBlock
}

// memPage is the size of the interpreter's memory pages.
const memPage = 4096

func (in *irInterpreter) page(id uint64) *[memPage]byte {
	if id == in.firstPageID && in.firstPage != nil {
		return in.firstPage
	}
	if id == in.lastPageID && in.lastPage != nil {
		return in.lastPage
	}
	p := in.mem[id]
	if p != nil {
		in.lastPage, in.lastPageID = p, id
	}
	return p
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
		in.lastPage, in.lastPageID = p, id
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

// interpreterHeapBase is where the main thread's arena starts: an
// address no program is likely to compute as an integer, so a word equal
// to an allocation's address is that allocation's (outcome.equal).
const interpreterHeapBase = 0x13_5a3c_9000

// interpreterRodataBase is where the interpreter places the module's
// constant pool (and the writable data after it), far from the arena so
// no allocation reaches it; interpreterArgvBase is its argument block.
const (
	interpreterRodataBase = 1 << 40
	interpreterArgvBase   = 1 << 39
	// interpreterCodeBase is where OpFuncAddr places function i of the
	// module: interpreterCodeBase + 16·i, no address memory holds.
	interpreterCodeBase = 1 << 41
	// interpreterFrameBase is where the frames of eBPF functions' stack
	// blocks lie (irInterpreter.frame), above every other region.
	interpreterFrameBase = 1 << 42
)

// argvBlock lays out the argument block OpArgv addresses as Linux's
// initial stack: argc, the string addresses and a NULL, an empty
// environment (its NULL), then the strings: the program name "hilang"
// and the run's command-line arguments.
func (in *irInterpreter) argvBlock() uint64 {
	argv := append([]string{"hilang"}, in.argv...)
	in.store(interpreterArgvBase, uint64(len(argv)))
	in.store(interpreterArgvBase+8*uint64(len(argv)+1), 0)
	in.store(interpreterArgvBase+8*uint64(len(argv)+2), 0)
	at := uint64(interpreterArgvBase + 8*(len(argv)+3))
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

// decimalArgv is the command line a native run with the argument values
// args gets: their decimal renderings.
func decimalArgv(args []uint64) []string {
	argv := make([]string, len(args))
	for i, a := range args {
		argv[i] = strconv.FormatInt(int64(a), 10)
	}
	return argv
}

// newInterpreter runs m with the command-line arguments args (in
// decimal); a run on another command line sets argv.
func newInterpreter(m *Module, args []uint64) *irInterpreter {
	in := &irInterpreter{m: m, argv: decimalArgv(args), fuel: 2_000_000, heap: interpreterHeapBase}
	in.indexFunctions()
	in.loadRodata()
	return in
}

// loadRodata places the module's constant pool at interpreterRodataBase
// (the writable data after it starts zero).
func (in *irInterpreter) loadRodata() {
	if in.m.rodata == nil {
		return
	}
	for i, c := range in.m.rodata.bytes {
		if c != 0 {
			in.storeByte(interpreterRodataBase+uint64(i), c)
		}
	}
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

// resetRun starts an independent differential run on fresh memory
// holding only the constant pool. Keep hot pages for reuse, but bound
// how much previously touched memory stays resident.
func (in *irInterpreter) resetRun(fuel int) {
	in.heap, in.fuel = interpreterHeapBase, fuel
	if in.firstPage != nil {
		clear(in.firstPage[:])
	}
	if len(in.mem) >= 32 {
		in.mem, in.lastPage = nil, nil
	} else {
		for _, p := range in.mem {
			clear(p[:])
		}
	}
	in.stopThreads()
	in.spawned = 0
	for k := range in.arenas {
		in.arenas[k] = in.arenas[k][:0]
	}
	in.allocs = 0
	clear(in.mmio)
	clear(in.trace)
	in.trace = in.trace[:0]
	in.loadRodata()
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

// memory executes an arena operation over its operand values ops (A to
// D) and, for a vector instruction, its invariants' values args.
func (in *irInterpreter) memory(inst *Inst, ops [4]uint64, args []uint64) (uint64, error) {
	a, b, c, d := ops[0], ops[1], ops[2], ops[3]
	switch inst.Op {
	case OpAlloc:
		p := in.heap
		in.heap += 8 * a
		in.allocated(p, a)
		return p, nil
	case OpLoad:
		return in.load(a + 8*b), nil
	case OpStore:
		in.store(a+8*b, c)
	case OpLoadByte:
		return uint64(in.loadByte(a + b)), nil
	case OpStoreByte:
		in.storeByte(a+b, byte(c))
	case OpMMIORead:
		// The device model: a register reads back the last value
		// written to it (0 before), and every access is an observable
		// event in program order.
		w := int(b)
		in.trace = append(in.trace, sysEvent{name: inst.Op.String(), args: []uint64{a, b}})
		return in.mmio[a] & mmioMask(w), nil
	case OpMMIOWrite:
		if in.mmio == nil {
			in.mmio = map[uint64]uint64{}
		}
		in.mmio[a] = c & mmioMask(int(b))
		in.trace = append(in.trace, sysEvent{name: inst.Op.String(), args: []uint64{a, b, in.mmio[a]}})
	case OpHeapMark, OpRegionEnter:
		return in.heap, nil
	case OpHeapReset, OpRegionExit:
		in.released(a)
		in.heap = a
	case OpFreeTop:
		if a+8*in.load(a-8) == in.heap {
			in.released(a - 8)
			in.heap = a - 8
		}
	case OpVector:
		// Every element costs a unit of fuel.
		if d > uint64(max(in.fuel, 0)) {
			return 0, errFuel
		}
		in.fuel -= int(d)
		kind, steps, strides, err := decodeStridedProgram(inst.Target)
		if err != nil {
			return 0, err
		}
		usesY := false
		for _, s := range steps {
			usesY = usesY || s.a == "y" || s.b == "y"
		}
		lane := func(k uint64) uint64 {
			y := c
			if usesY {
				y = in.load(c + 8*strides[1]*k)
			}
			return laneEval(steps, in.load(b+8*strides[0]*k), y, c, args)
		}
		if name := reduction(kind); name != "" {
			acc := reduceIdentity(name)
			for k := range d {
				acc, _ = evalOp(reductionOpcode(name), acc, lane(k))
			}
			return acc, nil
		}
		if name := fold(kind); name != "" {
			// In element order from the initial accumulator A.
			acc := a
			for k := range d {
				acc, _ = evalFloatInterp(foldOpcode(name), acc, lane(k))
			}
			return acc, nil
		}
		for k := range d {
			v := c
			if kind != "fill" {
				v = lane(k)
			}
			in.store(a+8*k, v)
		}
	}
	return 0, nil
}

// effect executes a system call, atomic or task operation with argument
// values args. System calls are recorded in the trace and, unless the
// run uses the host's files, modeled deterministically: write reports all
// its bytes written, every other call returns 0. Threads run on the
// deterministic schedule of interp_threads.go: an atomic operation is
// performed at once and then gives way, a spawned task starts at the
// spawn, and a join waits for its task's result.
func (in *irInterpreter) effect(inst *Inst, args []uint64, depth int) (uint64, error) {
	switch inst.Op {
	case OpSys:
		in.trace = append(in.trace, in.sysEvent(inst.Target, args))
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
		return old, in.yield()
	case OpSpawn:
		callee := in.callee(inst.Target)
		if callee == nil {
			return 0, fmt.Errorf("unknown spawn target %q", inst.Target)
		}
		return 0, in.spawn(callee, args[0], depth+1)
	case OpJoin:
		return in.join(args[0])
	}
	return 0, fmt.Errorf("%s is not an effect", inst.Op)
}

// maxSysBytes bounds the bytes a system call event records of each range
// of memory the call reads.
const maxSysBytes = 1 << 20

// sysEvent is the event of system call name on argument values args: the
// allocation each addresses now and the bytes of the memory it reads. A
// run on the host's files, whose outcome is not compared, records the
// arguments alone.
func (in *irInterpreter) sysEvent(name string, args []uint64) sysEvent {
	e := sysEvent{name: name, args: args}
	if in.host != nil {
		return e
	}
	e.at = make([]blockRef, len(args))
	for k, x := range args {
		e.at[k] = in.refAt(x)
	}
	_, reads := sysBuffers(name, args)
	for _, r := range reads {
		for i := range min(r[1], maxSysBytes) {
			e.data = append(e.data, in.loadByte(r[0]+i))
		}
	}
	return e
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
// the value it returned or exited with, and its system calls. run is the
// interpreter that ran it, whose allocations and memory the outcome reads
// (as its trace) until the interpreter runs again; nil for an outcome
// built by hand, none of whose words address an allocation.
type outcome struct {
	kind  uint8
	value uint64
	trace []sysEvent
	run   *irInterpreter
}

// refAt is the allocation x addresses at the end of o's run.
func (o outcome) refAt(x uint64) blockRef {
	if o.run == nil {
		return noBlock
	}
	return o.run.refAt(x)
}

// liveBlock is allocation seq of o's run, when live at its end.
func (o outcome) liveBlock(seq int) (ialloc, bool) {
	if o.run == nil {
		return ialloc{}, false
	}
	for _, blocks := range o.run.arenas {
		// Each arena's allocations are in allocation order.
		if i, ok := slices.BinarySearchFunc(blocks, seq, func(b ialloc, seq int) int { return b.seq - seq }); ok {
			return blocks[i], true
		}
	}
	return ialloc{}, false
}

// maxComparedWords bounds the words of corresponding allocations one
// comparison of outcomes reads.
const maxComparedWords = 1 << 16

// equal reports whether o and p may be the same observable outcome: how
// the runs ended, the value, and the system calls — each one's name, its
// arguments but the addresses of the memory it reads or writes, and the
// bytes it reads (sysBuffers). An allocation's address is unspecified
// (choices.md C2): a word addressing an allocation of its run matches one
// addressing the corresponding allocation of the other at the same
// offset, the allocations corresponding one to one as the words meet
// them (allocMatch), and corresponding allocations live at the end of
// both runs hold matching words (up to maxComparedWords). A change that
// drops a dead allocation moves every later block of the interpreter's
// bump allocator, and that alone refutes nothing; returning another
// allocation, or one holding other words, does. Two equal words match
// when only one addresses an allocation: an integer that happens to be
// an address of the other run.
func (o outcome) equal(p outcome) bool {
	if o.kind != p.kind || len(o.trace) != len(p.trace) {
		return false
	}
	m := allocMatch{o: o, p: p, budget: maxComparedWords}
	if o.kind == outReturned && !m.same(o.value, o.refAt(o.value), p.value, p.refAt(p.value)) ||
		o.kind != outReturned && o.value != p.value {
		return false
	}
	for i := range o.trace {
		a, b := &o.trace[i], &p.trace[i]
		if a.name != b.name || len(a.args) != len(b.args) || !bytes.Equal(a.data, b.data) {
			return false
		}
		buffers, _ := sysBuffers(a.name, a.args)
		for k := range a.args {
			if !slices.Contains(buffers, k) && !m.same(a.args[k], a.ref(k), b.args[k], b.ref(k)) {
				return false
			}
		}
	}
	return m.contents()
}

// ref is the allocation argument k addressed when the call ran.
func (e *sysEvent) ref(k int) blockRef {
	if e.at == nil {
		return noBlock
	}
	return e.at[k]
}

// allocMatch is the correspondence equal builds between the allocations
// of two runs, by number in each (fwd from o's to p's, back the inverse),
// and the corresponding pairs whose words are still to compare.
type allocMatch struct {
	o, p      outcome
	fwd, back map[int]int
	queue     [][2]int
	budget    int
}

// same reports whether word x of o's run, addressing allocation a, may
// be word y of p's, addressing b: the same offset of corresponding
// allocations, or equal words when either addresses none.
func (m *allocMatch) same(x uint64, a blockRef, y uint64, b blockRef) bool {
	if a.seq < 0 || b.seq < 0 {
		return x == y
	}
	if a.off != b.off {
		return false
	}
	if s, ok := m.fwd[a.seq]; ok {
		return s == b.seq
	}
	if _, ok := m.back[b.seq]; ok {
		return false
	}
	if m.fwd == nil {
		m.fwd, m.back = map[int]int{}, map[int]int{}
	}
	m.fwd[a.seq], m.back[b.seq] = b.seq, a.seq
	m.queue = append(m.queue, [2]int{a.seq, b.seq})
	return true
}

// contents compares the words of the corresponding allocations live at
// the end of both runs, those their words address included, until the
// budget runs out.
func (m *allocMatch) contents() bool {
	for len(m.queue) > 0 {
		q := m.queue[len(m.queue)-1]
		m.queue = m.queue[:len(m.queue)-1]
		a, okA := m.o.liveBlock(q[0])
		b, okB := m.p.liveBlock(q[1])
		if !okA || !okB {
			continue
		}
		for i := range min(a.words, b.words) {
			if m.budget == 0 {
				return true
			}
			m.budget--
			x, y := m.o.run.load(a.start+8*i), m.p.run.load(b.start+8*i)
			if !m.same(x, m.o.refAt(x), y, m.p.refAt(y)) {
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
	o := outcome{value: r, trace: in.trace, run: in}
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

// codeAt is the function at code address a (OpFuncAddr's encoding).
func (in *irInterpreter) codeAt(a uint64) (*Function, error) {
	i := (a - interpreterCodeBase) / 16
	if a < interpreterCodeBase || (a-interpreterCodeBase)%16 != 0 || i >= uint64(len(in.m.Functions)) {
		return nil, fmt.Errorf("indirect call to %#x, no function's address", a)
	}
	fn := in.callee(in.m.Functions[i].Name)
	if fn == nil {
		return nil, fmt.Errorf("indirect call to %s, which the module lacks", in.m.Functions[i].Name)
	}
	return fn, nil
}
