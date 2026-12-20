package backend

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
)

// Standard input and output (std::io's native Io effect, the output
// builtins, the entry's error reports). An Io operation no handler handles
// reaches the backend as a perform; its default handler at the entry is
// the code here: direct system calls, standard output through one static
// buffer.
//
// The buffer is the writable data item stdoutBuffer: a word holding the
// number of pending bytes, then stdoutCapacity bytes. A write that fits is
// a copy into it; one that does not writes the pending bytes with one
// system call and either starts the buffer anew or, when it alone fills
// the buffer, goes out directly. Every program exit (the entry's, an
// uncaught throw, an entry result reporting an error) writes the pending
// bytes first, and so do a trap's cold exit and a read of standard input,
// so output before a trap is not lost and a prompt shows before the
// program waits.
// Standard error and other descriptors are written directly. A failed
// write or read exits with ioErrorExitCode.
//
// Where threads can run (Linux, wasi-threads: outputThreads) one lock,
// the word outputLock, guards the buffer and the static scratch spaces:
// hi%out, hi%flush, hi%writeInt, hi%writeChar and hi%put hold it for the
// whole write, so one write's bytes reach their descriptor together and
// the buffer's pending count matches its bytes. The lock is a futex
// mutex (Drepper, "Futexes Are Tricky", mutex 2, with compare-and-swap
// for the exchange): 0 free, 1 held, 2 held with waiters. Taking a free
// lock is one compare-and-swap; a contended taker marks it 2 and waits
// on the word (futex wait; memory.atomic.wait64); a release that finds 2
// stores 0 and wakes one waiter. The atomics are sequentially
// consistent, so a release happens before the next take. A freestanding
// program has one thread and no lock (makeFreestanding).
//
// The work is done by runtime functions generated once per module when
// used (runtimeFunction); a call of one is all a perform costs.

const (
	// stdoutBuffer is the static standard-output buffer and
	// digitsBuffer the scratch space writeInt formats into.
	stdoutBuffer   = "hi%stdout"
	digitsBuffer   = "hi%digits"
	stdoutCapacity = 1 << 16
	// outputLock is the word of the output lock.
	outputLock = "hi%outlock"
	// readAllChunk is the number of words readAll grows its string by.
	readAllChunk = 1 << 13
	// ioErrorExitCode is the exit status of a failed write or read of a
	// standard stream (EX_IOERR).
	ioErrorExitCode = 77
)

// The runtime functions; % cannot occur in a source name.
const (
	rtOut       = "hi%out"       // (fd, address, bytes): buffered on descriptor 1
	rtWriteAll  = "hi%writeAll"  // (fd, address, bytes): write until done
	rtFlush     = "hi%flush"     // (): write the pending output
	rtWriteInt  = "hi%writeInt"  // (fd, n, newline): decimal digits of n
	rtReadAll   = "hi%readAll"   // (fd) → string: read to end of file
	rtWriteChar = "hi%writeChar" // (fd, c): the UTF-8 encoding of c
	// With threads: hi%out with the output lock held, and the lock's
	// taking and release.
	rtOutLocked = "hi%outLocked" // (fd, address, bytes)
	rtLock      = "hi%lock"      // ()
	rtUnlock    = "hi%unlock"    // ()
)

// ioEffect is the native effect the backend implements: std::io's Io,
// operation by operation (name, type as std/io.hi declares it, and
// arity).
var ioEffect = map[string]struct {
	typ   string
	arity int
}{
	"write":     {"(ω _:Int) -> (ω _:String) -> Unit", 2},
	"writeInt":  {"(ω _:Int) -> (ω _:Int) -> Unit", 2},
	"writeChar": {"(ω _:Int) -> (ω _:Char) -> Unit", 2},
	"read":      {"(ω _:Int) -> (ω _:Int) -> String", 2},
	"readAll":   {"(ω _:Int) -> String", 1},
	"poll":      {"(ω _:Int) -> Unit", 1},
	"open":      {"(ω _:String) -> (ω _:Int) -> Int", 2},
	"close":     {"(ω _:Int) -> Int", 1},
	"put":       {"(ω _:Int) -> (ω _:String) -> Int", 2},
	"stat":      {"(ω _:String) -> (ω _:Int) -> Int", 2},
	"unlink":    {"(ω _:String) -> (ω _:Int) -> Int", 2},
	"rename":    {"(ω _:String) -> (ω _:String) -> Int", 2},
	"mkdir":     {"(ω _:String) -> Int", 1},
	"readDir":   {"(ω _:Int) -> String", 1},
	"args":      {"(ω _:Unit) -> String", 1},
	"environ":   {"(ω _:Unit) -> String", 1},
	"clock":     {"(ω _:Int) -> Int", 1},
	"sleep":     {"(ω _:Int) -> Unit", 1},
	"exit":      {"(ω _:Int) -> Unit", 1},
}

// checkNativeEffects rejects a native effect (`@[native]`, left
// unhandled by core.LowerEffects) other than std::io's Io: the target
// implements no other.
func checkNativeEffects(md core.ModuleData) error {
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "effect" || !d.HasAttr("native") {
			continue
		}
		ok := d.Name == "Io" && len(d.Ops) == len(ioEffect)
		for _, op := range d.Ops {
			ok = ok && op != nil && op.Type != nil && ioEffect[op.Name].typ == op.Type.String()
		}
		if !ok && !bpfEffectDeclared(d) {
			return fmt.Errorf("backend: effect %s is declared native, but the targets implement only std::io's Io and std::bpf's Bpf", d.Name)
		}
	}
	return nil
}

// lowerIo lowers a perform of operation op of std::io's Io with argument
// values args.
func (b *builder) lowerIo(op string, args []Value) (Value, error) {
	sig, ok := ioEffect[op]
	if !ok {
		return Value{}, fmt.Errorf("backend: Io has no operation %s", op)
	}
	if len(args) != sig.arity {
		return Value{}, fmt.Errorf("backend: Io.%s takes %d arguments", op, sig.arity)
	}
	if v, ok, err := b.lowerIoOp(op, args); ok {
		return v, err
	}
	switch op {
	case "write":
		b.emitCall(b.newVReg(), rtOut, []Value{args[0], args[1], b.stringLen(args[1])})
		return immValue(0), nil
	case "writeInt":
		b.emitCall(b.newVReg(), rtWriteInt, []Value{args[0], args[1], immValue(0)})
		return immValue(0), nil
	case "writeChar":
		b.emitCall(b.newVReg(), rtWriteChar, []Value{args[0], args[1]})
		return immValue(0), nil
	case "read":
		return b.readString(args[0], args[1]), nil
	case "poll":
		b.ioPoll(args[0])
		return immValue(0), nil
	}
	s := b.newVReg()
	b.emitCall(s, rtReadAll, []Value{args[0]})
	return s, nil
}

// programExit leaves the program with status after writing the pending
// standard output (the call is removed from a module that buffers none)
// and then the messages to standard error.
func (b *builder) programExit(status Value, messages ...Value) {
	b.emitCall(b.newVReg(), rtFlush, nil)
	for _, m := range messages {
		b.emitCall(b.newVReg(), rtOut, []Value{immValue(2), m, b.stringLen(m)})
	}
	b.current().Term = Term{Kind: TermExit, Value: status}
}

// flushBeforeStdin writes the pending output when fd is standard input.
func (b *builder) flushBeforeStdin(fd Value) {
	flush := b.addBlock("flush_stdin")
	rest := b.addBlock("read")
	b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: fd, B: immValue(0), Then: flush, Else: rest}
	b.curIdx = b.blockIdx[flush]
	b.emitCall(b.newVReg(), rtFlush, nil)
	b.current().Term = Term{Kind: TermBranch, Then: rest}
	b.curIdx = b.blockIdx[rest]
}

// ioErrorUnless exits with ioErrorExitCode unless a cmp x holds.
func (b *builder) ioErrorUnless(cmp Cond, a, x Value) {
	b.trapUnlessCode(cmp, a, x, "io_error", ioErrorExitCode)
}

// readString reads at most n ≥ 0 bytes of fd into a fresh string whose
// unused tail goes back to the arena at once.
func (b *builder) readString(fd, n Value) Value {
	b.flushBeforeStdin(fd)
	b.trapUnless(CondGe, n, immValue(0), "read_length")
	d := b.newString(n)
	got := b.newVReg()
	b.blockSys(got, sysRead, fd, d, n)
	b.ioErrorUnless(CondGe, got, immValue(0))
	b.emit(OpStore, Value{}, d, immValue(^uint64(0))).C = got
	b.emit(OpStoreByte, Value{}, d, got).C = immValue(0)
	b.releaseTail(d, got)
	return d
}

// releaseTail returns the arena beyond string s of n bytes.
func (b *builder) releaseTail(s, n Value) {
	end, top := b.newVReg(), b.newVReg()
	b.emit(OpShl, end, b.stringWords(n), immValue(3))
	b.emit(OpAdd, top, s, end)
	b.emit(OpHeapReset, Value{}, top, Value{})
}

// usesStdout reports whether m writes through the buffer.
func usesStdout(m *Module) bool {
	for fi := range m.Functions {
		for bi := range m.Functions[fi].Blocks {
			for _, inst := range m.Functions[fi].Blocks[bi].Insts {
				if inst.Op == OpCall && (inst.Target == rtOut || inst.Target == rtWriteInt || inst.Target == rtWriteChar) {
					return true
				}
			}
		}
	}
	return false
}

// addRuntime appends the runtime functions m's code calls, transitively,
// as runtime generates them.
// buffered selects the stdout buffer; without it (no buffered write, or
// separately compiled objects, which share no buffer) descriptor 1 is
// written directly and the exits' flushes are removed.
func addRuntime(m *Module, layout *dataLayout, buffered bool, runtime func(string, *dataLayout, bool, Target) (Function, bool)) {
	if !buffered {
		for fi := range m.Functions {
			for bi := range m.Functions[fi].Blocks {
				blk := &m.Functions[fi].Blocks[bi]
				blk.Insts = slices.DeleteFunc(blk.Insts, func(inst Inst) bool {
					return inst.Op == OpCall && inst.Target == rtFlush
				})
			}
		}
	}
	if buffered {
		flushBeforeTraps(m)
	}
	have := map[string]bool{}
	for fi := range m.Functions {
		have[m.Functions[fi].Name] = true
	}
	for fi := 0; fi < len(m.Functions); fi++ {
		for bi := range m.Functions[fi].Blocks {
			for _, inst := range m.Functions[fi].Blocks[bi].Insts {
				if inst.Op != OpCall || have[inst.Target] {
					continue
				}
				if fn, ok := runtime(inst.Target, layout, buffered, m.Target); ok {
					have[inst.Target] = true
					m.Functions = append(m.Functions, fn)
				}
			}
		}
	}
}

// flushesOutput reports whether m buffers standard output: it defines
// the runtime's flush, which every exit calls first.
func (m *Module) flushesOutput() bool {
	return slices.ContainsFunc(m.Functions, func(fn Function) bool { return fn.Name == rtFlush })
}

// isRuntimeFunction reports whether name is a runtime function (io.go),
// whose own exits do not flush.
func isRuntimeFunction(name string) bool { return strings.HasPrefix(name, "hi%") }

// flushBeforeTraps makes every other exit of the program's own code (a
// trap: a failed bounds or argument check, a full channel, …) write the
// pending standard output first. Exits sit in cold blocks, so the call
// costs nothing on the paths that do not exit. The runtime functions'
// own exits (a failed write) do not flush: the output cannot be written.
func flushBeforeTraps(m *Module) {
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		if strings.HasPrefix(fn.Name, "hi%") {
			continue
		}
		next := maxVReg(fn)
		for bi := range fn.Blocks {
			blk := &fn.Blocks[bi]
			if blk.Term.Kind != TermExit {
				continue
			}
			if slices.ContainsFunc(blk.Insts, func(inst Inst) bool { return inst.Op == OpCall && inst.Target == rtFlush }) {
				continue // a program exit (programExit) flushes already
			}
			next++
			blk.Insts = append(blk.Insts, Inst{Op: OpCall, Dst: regValue(next), Target: rtFlush})
		}
	}
}

// runtimeFunction builds the runtime function name; ok is false for
// another name.
func runtimeFunction(name string, layout *dataLayout, buffered bool, target Target) (Function, bool) {
	if fn, ok := evacRuntimeFunction(name, layout); ok {
		return fn, true
	}
	params := map[string][]string{
		rtOut: {"fd", "p", "n"}, rtWriteAll: {"fd", "p", "n"}, rtFlush: nil,
		rtWriteInt: {"fd", "n", "newline"}, rtReadAll: {"fd"}, rtWriteChar: {"fd", "c"},
		rtOutLocked: {"fd", "p", "n"}, rtLock: nil, rtUnlock: nil,
	}
	names, ok := params[name]
	if !ok {
		if names, ok = ioRuntimeParams[name]; !ok {
			return Function{}, false
		}
	}
	bindings := make([]*core.Binding, len(names))
	for i, n := range names {
		bindings[i] = &core.Binding{Name: n}
	}
	b := newBuilder(name, bindings, Facts{})
	b.data = layout
	b.target = target
	arg := func(n string) Value { return b.env[n] }
	switch name {
	case rtOut:
		if b.outputThreads() {
			b.emitCall(b.newVReg(), rtLock, nil)
			b.emitCall(b.newVReg(), rtOutLocked, []Value{arg("fd"), arg("p"), arg("n")})
			b.emitCall(b.newVReg(), rtUnlock, nil)
			b.ret(immValue(0))
			break
		}
		b.out(arg("fd"), arg("p"), arg("n"), buffered)
	case rtOutLocked:
		b.out(arg("fd"), arg("p"), arg("n"), buffered)
	case rtWriteAll:
		b.writeAll(arg("fd"), arg("p"), arg("n"))
	case rtFlush:
		b.locked(b.flushPending)
		b.ret(immValue(0))
	case rtWriteInt:
		b.writeInt(arg("fd"), arg("n"), arg("newline"))
	case rtWriteChar:
		b.writeChar(arg("fd"), arg("c"))
	case rtReadAll:
		b.readAll(arg("fd"), buffered)
	case rtLock:
		b.lockOutput()
	case rtUnlock:
		b.unlockOutput()
	default:
		b.ioRuntimeBody(name, arg, buffered)
	}
	return *b.fn, true
}

func (b *builder) ret(v Value) { b.current().Term = Term{Kind: TermReturn, Value: v} }

// branch ends the current block with if a cmp x then … else …, returning
// the two new blocks' labels.
func (b *builder) branch(cmp Cond, a, x Value, then, els string) (string, string) {
	t, e := b.addBlock(then), b.addBlock(els)
	b.current().Term = Term{Kind: TermIf, Cmp: cmp, A: a, B: x, Then: t, Else: e}
	return t, e
}

func (b *builder) enter(label string) { b.curIdx = b.blockIdx[label] }

func (b *builder) buffer(symbol string, size int) Value {
	v := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpDataAddr, Dst: v, Target: b.data.rodata.bssSymbol(symbol, size)})
	return v
}

// out writes n bytes at p to fd, through the buffer for descriptor 1.
func (b *builder) out(fd, p, n Value, buffered bool) {
	if !buffered {
		b.emitCall(b.newVReg(), rtWriteAll, []Value{fd, p, n})
		b.ret(immValue(0))
		return
	}
	direct, stdout := b.branch(CondNe, fd, immValue(1), "direct", "stdout")
	b.enter(direct)
	b.emitCall(b.newVReg(), rtWriteAll, []Value{fd, p, n})
	b.ret(immValue(0))

	b.enter(stdout)
	buf := b.buffer(stdoutBuffer, 8+stdoutCapacity)
	fill, end := b.newVReg(), b.newVReg()
	b.emit(OpLoad, fill, buf, immValue(0))
	b.emit(OpAdd, end, fill, n)
	fits, spill := b.branch(CondLe, end, immValue(stdoutCapacity), "fits", "spill")
	b.enter(fits)
	at := b.newVReg()
	b.emit(OpAdd, at, fill, immValue(8))
	b.copyBytes(buf, at, p, immValue(0), n)
	b.emit(OpStore, Value{}, buf, immValue(0)).C = end
	b.ret(immValue(0))

	b.enter(spill)
	data := b.newVReg()
	b.emit(OpAdd, data, buf, immValue(8))
	b.emitCall(b.newVReg(), rtWriteAll, []Value{immValue(1), data, fill})
	small, large := b.branch(CondLt, n, immValue(stdoutCapacity), "restart", "large")
	b.enter(small)
	b.copyBytes(buf, immValue(8), p, immValue(0), n)
	b.emit(OpStore, Value{}, buf, immValue(0)).C = n
	b.ret(immValue(0))
	b.enter(large)
	b.emit(OpStore, Value{}, buf, immValue(0)).C = immValue(0)
	b.emitCall(b.newVReg(), rtWriteAll, []Value{immValue(1), p, n})
	b.ret(immValue(0))
}

// writeAll writes n bytes at p to fd, again after a short write.
func (b *builder) writeAll(fd, p, n Value) {
	pre := b.current().Label
	head := b.addBlock("write_head")
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.enter(head)
	at, left := b.newVReg(), b.newVReg()
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: at, Phi: []PhiArg{{Pred: pre, Value: p}}},
		Inst{Op: OpPhi, Dst: left, Phi: []PhiArg{{Pred: pre, Value: n}}})
	body, done := b.branch(CondGt, left, immValue(0), "write", "written")
	b.enter(body)
	r := b.newVReg()
	b.blockSys(r, sysWrite, fd, at, left)
	b.ioErrorUnless(CondGt, r, immValue(0))
	nextAt, nextLeft := b.newVReg(), b.newVReg()
	b.emit(OpAdd, nextAt, at, r)
	b.emit(OpSub, nextLeft, left, r)
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}
	h := b.fn.Blocks[b.blockIdx[head]].Insts
	h[0].Phi = append(h[0].Phi, PhiArg{Pred: latch, Value: nextAt})
	h[1].Phi = append(h[1].Phi, PhiArg{Pred: latch, Value: nextLeft})
	b.enter(done)
	b.ret(immValue(0))
}

// flushPending writes the pending bytes of the buffer, leaving the
// builder in the block after.
func (b *builder) flushPending() {
	buf := b.buffer(stdoutBuffer, 8+stdoutCapacity)
	fill := b.newVReg()
	b.emit(OpLoad, fill, buf, immValue(0))
	pending, done := b.branch(CondNe, fill, immValue(0), "pending", "flushed")
	b.enter(pending)
	data := b.newVReg()
	b.emit(OpAdd, data, buf, immValue(8))
	b.emitCall(b.newVReg(), rtWriteAll, []Value{immValue(1), data, fill})
	b.emit(OpStore, Value{}, buf, immValue(0)).C = immValue(0)
	b.current().Term = Term{Kind: TermBranch, Then: done}
	b.enter(done)
}

// outputThreads reports whether threads of b's program can write output
// at the same time: on Linux and on wasi-threads.
func (b *builder) outputThreads() bool {
	return linuxTarget(b.target) || b.data.cpu.Has(FeatureThreads)
}

// locked emits body, which falls through, holding the output lock when
// threads share the output.
func (b *builder) locked(body func()) {
	threads := b.outputThreads()
	if threads {
		b.emitCall(b.newVReg(), rtLock, nil)
	}
	body()
	if threads {
		b.emitCall(b.newVReg(), rtUnlock, nil)
	}
}

// lockedOut is the runtime function a writer holding the output lock
// (locked) writes through.
func (b *builder) lockedOut() string {
	if b.outputThreads() {
		return rtOutLocked
	}
	return rtOut
}

// lockWord is the address of the output lock's word, at whose low 32
// bits (little-endian on every target) a futex waits.
func (b *builder) lockWord() Value { return b.buffer(outputLock, 8) }

// lockAtomic emits an atomic of kind on the lock word w with operands.
func (b *builder) lockAtomic(kind string, w Value, operands ...Value) Value {
	dst := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpAtomic, Dst: dst, Target: kind, Args: append([]Value{w, immValue(0)}, operands...)})
	return dst
}

// lockOutput takes the output lock: free (0) → held (1) by one
// compare-and-swap; otherwise, until a compare-and-swap of free → held
// with waiters (2) succeeds, the lock is marked 2 (held → held with
// waiters, unless it just became free) and the thread waits while the
// word is 2.
func (b *builder) lockOutput() {
	w := b.lockWord()
	c := b.lockAtomic(atomicCAS, w, immValue(0), immValue(1))
	done, wait := b.addBlock("locked"), b.addBlock("lock_wait")
	sleep, retry := b.addBlock("lock_sleep"), b.addBlock("lock_retry")
	b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: c, B: immValue(0), Then: done, Else: wait}
	b.enter(wait)
	t := b.lockAtomic(atomicCAS, w, immValue(1), immValue(2))
	b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: t, B: immValue(0), Then: retry, Else: sleep}
	b.enter(sleep)
	b.blockSys(b.newVReg(), sysFutexWait, w, immValue(2))
	b.current().Term = Term{Kind: TermBranch, Then: retry}
	b.enter(retry)
	c2 := b.lockAtomic(atomicCAS, w, immValue(0), immValue(2))
	b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: c2, B: immValue(0), Then: done, Else: wait}
	b.enter(done)
	b.ret(immValue(0))
}

// unlockOutput releases the output lock: a decrement that finds it held
// without waiters (1) frees it; one that finds waiters (2) stores 0 and
// wakes one.
func (b *builder) unlockOutput() {
	w := b.lockWord()
	old := b.lockAtomic(atomicAdd, w, immValue(^uint64(0)))
	done, wake := b.branch(CondEq, old, immValue(1), "unlocked", "lock_wake")
	b.enter(wake)
	b.lockAtomic(atomicSet, w, immValue(0))
	b.blockSys(b.newVReg(), sysFutexWake, w)
	b.current().Term = Term{Kind: TermBranch, Then: done}
	b.enter(done)
	b.ret(immValue(0))
}

// writeInt writes the decimal digits of n (and a newline when newline
// is 1) to fd. They are produced right to left into the static scratch
// space from position 30; for a negative n the remainders are negative
// and are negated, so MinInt64 works.
func (b *builder) writeInt(fd, n, newline Value) {
	threads := b.outputThreads()
	if threads {
		b.emitCall(b.newVReg(), rtLock, nil)
	}
	block := b.buffer(digitsBuffer, 32)
	b.emit(OpStoreByte, Value{}, block, immValue(31)).C = immValue('\n')
	pre := b.current().Label
	head := b.addBlock("digits")
	exit := b.addBlock("digits_done")
	pos, x, nextPos, nextX := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.enter(head)
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: pos, Phi: []PhiArg{{Pred: pre, Value: immValue(31)}}},
		Inst{Op: OpPhi, Dst: x, Phi: []PhiArg{{Pred: pre, Value: n}}})
	rem, neg, abs, digit := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpMod, rem, x, immValue(10))
	b.emit(OpSub, neg, immValue(0), rem)
	b.current().Insts = append(b.current().Insts, Inst{Op: OpSelect, Cmp: CondLt, Dst: abs, A: rem, B: immValue(0), C: neg, D: rem})
	b.emit(OpAdd, digit, abs, immValue('0'))
	b.emit(OpSub, nextPos, pos, immValue(1))
	b.emit(OpStoreByte, Value{}, block, nextPos).C = digit
	b.emit(OpDiv, nextX, x, immValue(10))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermIf, Cmp: CondNe, A: nextX, B: immValue(0), Then: head, Else: exit}
	hb := &b.fn.Blocks[b.blockIdx[head]]
	hb.Insts[0].Phi = append(hb.Insts[0].Phi, PhiArg{Pred: latch, Value: nextPos})
	hb.Insts[1].Phi = append(hb.Insts[1].Phi, PhiArg{Pred: latch, Value: nextX})
	b.enter(exit)
	// A minus sign before the digits when n < 0.
	signPos, start := b.newVReg(), b.newVReg()
	b.emit(OpSub, signPos, nextPos, immValue(1))
	b.current().Insts = append(b.current().Insts, Inst{Op: OpSelect, Cmp: CondLt, Dst: start, A: n, B: immValue(0), C: signPos, D: nextPos})
	b.emit(OpStoreByte, Value{}, block, signPos).C = immValue('-')
	addr, end, length := b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpAdd, addr, block, start)
	b.emit(OpAdd, end, newline, immValue(31))
	b.emit(OpSub, length, end, start)
	b.emitCall(b.newVReg(), b.lockedOut(), []Value{fd, addr, length})
	if threads {
		b.emitCall(b.newVReg(), rtUnlock, nil)
	}
	b.ret(immValue(0))
}

// readAll reads fd to its end into one string. The string grows in place
// at the arena top by readAllChunk words at a time (nothing else
// allocates meanwhile, so each growth is contiguous: checked, exit 71
// otherwise); the unused tail goes back to the arena at the end.
func (b *builder) readAll(fd Value, buffered bool) {
	if buffered {
		b.flushBeforeStdin(fd)
	}
	block, data := b.newVReg(), b.newVReg()
	b.emit(OpAlloc, block, immValue(1+readAllChunk), Value{})
	b.emit(OpAdd, data, block, immValue(8))
	pre := b.current().Label
	head := b.addBlock("read_head")
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.enter(head)
	// cap leaves room for the NUL.
	length, capacity := b.newVReg(), b.newVReg()
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: length, Phi: []PhiArg{{Pred: pre, Value: immValue(0)}}},
		Inst{Op: OpPhi, Dst: capacity, Phi: []PhiArg{{Pred: pre, Value: immValue(8*readAllChunk - 1)}}})
	avail := b.newVReg()
	b.emit(OpSub, avail, capacity, length)
	read, grow := b.branch(CondGt, avail, immValue(0), "read_chunk", "grow")

	b.enter(grow)
	extra, end, expected, grown := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpAlloc, extra, immValue(readAllChunk), Value{})
	b.emit(OpAdd, end, data, capacity)
	b.emit(OpAdd, expected, end, immValue(1))
	b.trapUnlessCode(CondEq, extra, expected, "grow", allocTrapCode)
	b.emit(OpAdd, grown, capacity, immValue(8*readAllChunk))
	growLatch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}

	b.enter(read)
	at, got := b.newVReg(), b.newVReg()
	b.emit(OpAdd, at, data, length)
	b.blockSys(got, sysRead, fd, at, avail)
	b.ioErrorUnless(CondGe, got, immValue(0))
	more, done := b.branch(CondNe, got, immValue(0), "read_more", "read_done")
	b.enter(more)
	longer := b.newVReg()
	b.emit(OpAdd, longer, length, got)
	readLatch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}

	h := b.fn.Blocks[b.blockIdx[head]].Insts
	h[0].Phi = append(h[0].Phi, PhiArg{Pred: growLatch, Value: length}, PhiArg{Pred: readLatch, Value: longer})
	h[1].Phi = append(h[1].Phi, PhiArg{Pred: growLatch, Value: grown}, PhiArg{Pred: readLatch, Value: capacity})

	b.enter(done)
	b.emit(OpStore, Value{}, block, immValue(0)).C = length
	b.emit(OpStoreByte, Value{}, data, length).C = immValue(0)
	b.releaseTail(data, length)
	b.ret(data)
}

// ioPoll busy-polls descriptor fd until it is readable, at end of file or
// failed (Io.poll, the `@[poll]` lowering of a read): ppoll with a zero
// timeout, again while nothing is ready or the call was interrupted, so
// the thread never sleeps in the kernel. The pollfd and the timespec live
// in a scratch arena block released at once. Wasm and eBPF have no
// polling; their reads stay blocking (freestanding code: see
// freestanding.go).
func (b *builder) ioPoll(fd Value) {
	if b.target != X86_64 && b.target != AArch64 && b.target != RISCV64 {
		return
	}
	mark := b.newVReg()
	b.emit(OpHeapMark, mark, Value{}, Value{})
	blk := b.newVReg()
	b.emit(OpAlloc, blk, immValue(3), Value{})
	// struct pollfd {int fd; short events = POLLIN; short revents;}
	low, pfd := b.newVReg(), b.newVReg()
	b.emit(OpAnd, low, fd, immValue(0xffffffff))
	b.emit(OpOr, pfd, low, immValue(pollIn<<32))
	b.emit(OpStore, Value{}, blk, immValue(0)).C = pfd
	b.emit(OpStore, Value{}, blk, immValue(1)).C = immValue(0) // timespec {0, 0}
	b.emit(OpStore, Value{}, blk, immValue(2)).C = immValue(0)
	tmo := b.newVReg()
	b.emit(OpAdd, tmo, blk, immValue(8))
	head := b.addBlock("poll")
	retry := b.addBlock("poll_retry")
	done := b.addBlock("poll_done")
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.curIdx = b.blockIdx[head]
	got := b.newVReg()
	b.blockSys(got, sysPoll, blk, tmo)
	b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: got, B: immValue(0), Then: head, Else: retry}
	b.curIdx = b.blockIdx[retry]
	b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: got, B: immValue(eintr), Then: head, Else: done}
	b.curIdx = b.blockIdx[done]
	b.emit(OpHeapReset, Value{}, mark, Value{})
}

// numaBind places the next n arena bytes on NUMA node (numa_bind, the
// numa-place lowering): mbind of the pages from the arena pointer's page
// up to n bytes past it, preferring the node and moving pages already
// touched. The range starts on a 64 KiB boundary, a page boundary for
// every Linux page size (4, 16 or 64 KiB). Nodes outside 0–63 give an empty mask, which the kernel
// refuses. The result is ignored: a placement changes no value, and a
// machine without the node keeps its pages where they are. The mask word
// lives in a scratch arena block released at once. Only Linux places
// pages (Wasm and eBPF have no NUMA; freestanding code: freestanding.go).
func (b *builder) numaBind(node, n Value) {
	if b.target != X86_64 && b.target != AArch64 && b.target != RISCV64 {
		return
	}
	mark := b.newVReg()
	b.emit(OpHeapMark, mark, Value{}, Value{})
	blk := b.newVReg()
	b.emit(OpAlloc, blk, immValue(1), Value{})
	bit, shifted, inRange, mask := b.newVReg(), b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpAnd, bit, node, immValue(63))
	b.emit(OpShl, shifted, immValue(1), bit)
	sel := b.emit(OpSelect, inRange, node, immValue(64))
	sel.Cmp, sel.C, sel.D = CondLt, shifted, immValue(0)
	sel = b.emit(OpSelect, mask, node, immValue(0))
	sel.Cmp, sel.C, sel.D = CondGe, inRange, immValue(0)
	b.emit(OpStore, Value{}, blk, immValue(0)).C = mask
	start, end, length := b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpAnd, start, mark, immValue(^uint64(numaAlign-1)))
	b.emit(OpAdd, end, mark, n)
	b.emit(OpSub, length, end, start)
	b.blockSys(b.newVReg(), sysMbind, start, length, blk)
	b.emit(OpHeapReset, Value{}, mark, Value{})
}

const (
	pollIn    = 1              // POLLIN
	eintr     = ^uint64(4 - 1) // −EINTR
	numaAlign = 1 << 16
)
