package backend

import (
	"fmt"
	"slices"
)

// The Io operations beyond the standard streams (std::io): files,
// directories, the command line, the environment, clocks, sleeping and
// the exit status. Each is a runtime function (or a system call inline)
// over the target's system calls: Linux on x86-64, AArch64 and RISC-V
// (openat, statx, getdents64, clock_gettime, nanosleep, …; the command
// line and the environment from the initial stack), WASI preview1 on
// wasm32 and wasm64 (path_open, path_filestat_get, fd_readdir,
// clock_time_get, poll_oneoff, args_get, environ_get, …). Failures are
// negated Linux errno numbers on every target: a WASI errno is mapped
// through wasiErrnos. Freestanding and eBPF programs have no operating
// system, so these operations are rejected there.

const (
	rtOpen    = "hi%open"    // (path, mode) → fd or −errno
	rtPut     = "hi%put"     // (fd, address, bytes) → 0 or −errno
	rtStat    = "hi%stat"    // (path, field) → the field or −errno
	rtUnlink  = "hi%unlink"  // (path, dir) → 0 or −errno
	rtReadDir = "hi%readDir" // (fd) → the names, each followed by a NUL
	rtArgs    = "hi%args"    // () → the arguments, each followed by a NUL
	rtEnviron = "hi%environ" // () → the environment, each entry followed by a NUL
	rtClock   = "hi%clock"   // (clock) → nanoseconds or −errno
	rtSleep   = "hi%sleep"   // (nanoseconds)

	// argBlockSymbol is the word the Linux entry stores its argument
	// block's address in (the initial stack: argc, argv, NULL, envp,
	// NULL), for rtArgs and rtEnviron.
	argBlockSymbol = "hi%argblock"
	// dirBufferBytes is the buffer a directory is read through, enough
	// for a record of the longest name (255 bytes) on both systems.
	dirBufferBytes = 4096
	// statWords is the buffer of a stat: struct statx (256 bytes), more
	// than WASI's filestat.
	statWords = 32

	negEINVAL = ^uint64(22 - 1)
	negEIO    = ^uint64(5 - 1)
	wasiEIO   = 29
	nsPerSec  = 1_000_000_000
)

// ioRuntime are the runtime functions of the operations that need an
// operating system.
var ioRuntime = []string{rtOpen, rtPut, rtStat, rtUnlink, rtReadDir, rtArgs, rtEnviron, rtClock, rtSleep}

// wasiErrnos maps each WASI preview1 errno (the index) to the Linux errno
// of the same meaning (ENOTCAPABLE, a capability the sandbox withholds,
// to EACCES).
var wasiErrnos = [...]byte{0, 7, 13, 98, 99, 97, 11, 114, 9, 74, 16, 125, 10, 103, 111, 104, 35, 89, 33, 122,
	17, 14, 27, 113, 43, 84, 115, 4, 22, 5, 106, 21, 40, 24, 31, 90, 72, 36, 100, 102,
	101, 23, 105, 19, 2, 8, 37, 67, 12, 42, 92, 28, 38, 107, 20, 39, 131, 88, 95, 25,
	6, 75, 130, 1, 32, 71, 93, 91, 34, 30, 29, 3, 116, 110, 26, 18, 13}

func linuxTarget(t Target) bool { return t == X86_64 || t == AArch64 || t == RISCV64 }

func wasiTarget(t Target) bool { return t == WASM32 || t == WASM64 }

// choose is a select: then when a cmp x holds, els otherwise.
func (b *builder) choose(cmp Cond, a, x, then, els Value) Value {
	d := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpSelect, Cmp: cmp, Dst: d, A: a, B: x, C: then, D: els})
	return d
}

func (b *builder) op(op Opcode, a, x Value) Value {
	d := b.newVReg()
	b.emit(op, d, a, x)
	return d
}

// sysCall appends the system call kind(args…): its result on success,
// a negated Linux errno on failure.
func (b *builder) sysCall(kind string, args ...Value) Value {
	r := b.newVReg()
	b.blockSys(r, kind, args...)
	if !wasiTarget(b.target) {
		return r
	}
	// −errno for a WASI errno: its Linux number from the table (EIO
	// for one past it).
	table := b.stringLiteral(string(wasiErrnos[:]))
	neg := b.op(OpSub, immValue(0), r)
	index := b.choose(CondLt, r, immValue(0), neg, immValue(0))
	index = b.choose(CondGt, index, immValue(uint64(len(wasiErrnos)-1)), immValue(wasiEIO), index)
	code := b.newVReg()
	b.emit(OpLoadByte, code, table, index)
	return b.choose(CondLt, r, immValue(0), b.op(OpSub, immValue(0), code), r)
}

// ioLoop is a loop whose header carries values: phis started from the
// values before it.
type ioLoop struct {
	head string
	vals []Value
}

func (b *builder) startLoop(name string, init ...Value) *ioLoop {
	pre := b.current().Label
	head := b.addBlock(name)
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.enter(head)
	l := &ioLoop{head: head, vals: make([]Value, len(init))}
	for i, v := range init {
		l.vals[i] = b.newVReg()
		b.current().Insts = append(b.current().Insts, Inst{Op: OpPhi, Dst: l.vals[i], Phi: []PhiArg{{Pred: pre, Value: v}}})
	}
	return l
}

// again ends the current block with a branch back to l's header carrying
// next.
func (b *builder) again(l *ioLoop, next ...Value) {
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: l.head}
	h := b.fn.Blocks[b.blockIdx[l.head]].Insts
	for i, v := range next {
		h[i].Phi = append(h[i].Phi, PhiArg{Pred: latch, Value: v})
	}
}

// lowerIoOp lowers the operations of ioops.go; ok is false for others.
func (b *builder) lowerIoOp(op string, args []Value) (Value, bool, error) {
	call := func(rt string, args ...Value) Value {
		r := b.newVReg()
		b.emitCall(r, rt, args)
		return r
	}
	switch op {
	case "exit":
		b.programExit(args[0])
		b.enter(b.addBlock("after_exit"))
		return immValue(0), true, nil
	case "open", "close", "put", "stat", "unlink", "rename", "mkdir", "readDir", "args", "environ", "clock", "sleep":
	default:
		return Value{}, false, nil
	}
	if !linuxTarget(b.target) && !wasiTarget(b.target) {
		return Value{}, true, limitf(CapFileSystem, "backend: Io.%s needs an operating system; %s programs have none", op, b.target)
	}
	switch op {
	case "open":
		return call(rtOpen, args...), true, nil
	case "close":
		return b.sysCall(sysClose, args[0]), true, nil
	case "put":
		return call(rtPut, args[0], args[1], b.stringLen(args[1])), true, nil
	case "stat":
		return call(rtStat, args...), true, nil
	case "unlink":
		return call(rtUnlink, args...), true, nil
	case "rename":
		return b.sysCall(sysRename, args[0], b.stringLen(args[0]), args[1], b.stringLen(args[1])), true, nil
	case "mkdir":
		return b.sysCall(sysMkdir, args[0], b.stringLen(args[0])), true, nil
	case "readDir":
		return call(rtReadDir, args[0]), true, nil
	case "args":
		return call(rtArgs), true, nil
	case "environ":
		return call(rtEnviron), true, nil
	case "clock":
		return call(rtClock, args[0]), true, nil
	}
	b.emitCall(b.newVReg(), rtSleep, args[:1])
	return immValue(0), true, nil
}

// ioRuntimeParams are the parameters of ioops.go's runtime functions.
var ioRuntimeParams = map[string][]string{
	rtOpen: {"path", "mode"}, rtPut: {"fd", "p", "n"}, rtStat: {"path", "field"}, rtUnlink: {"path", "dir"},
	rtReadDir: {"fd"}, rtArgs: nil, rtEnviron: nil, rtClock: {"clock"}, rtSleep: {"ns"},
}

// ioRuntimeBody builds the body of runtime function name.
func (b *builder) ioRuntimeBody(name string, arg func(string) Value, buffered bool) {
	switch name {
	case rtOpen:
		b.openPath(arg("path"), arg("mode"))
	case rtPut:
		b.put(arg("fd"), arg("p"), arg("n"), buffered)
	case rtStat:
		b.stat(arg("path"), arg("field"))
	case rtUnlink:
		path := arg("path")
		n := b.stringLen(path)
		dir, file := b.branch(CondNe, arg("dir"), immValue(0), "rmdir", "unlink")
		b.enter(dir)
		b.ret(b.sysCall(sysRmdir, path, n))
		b.enter(file)
		b.ret(b.sysCall(sysUnlink, path, n))
	case rtReadDir:
		b.readDir(arg("fd"))
	case rtArgs, rtEnviron:
		b.ret(b.entries(name == rtEnviron))
	case rtClock:
		b.clock(arg("clock"))
	case rtSleep:
		b.sleep(arg("ns"))
	}
}

// openPath opens path in mode (0 read, 1 create or truncate, 2 append,
// 3 directory); another mode is −EINVAL.
func (b *builder) openPath(path, mode Value) {
	n := b.stringLen(path)
	for i, kind := range []string{sysOpen, sysCreate, sysAppend, sysOpenDir} {
		this, next := b.branch(CondEq, mode, immValue(uint64(i)), "open_"+kind, "open_other")
		b.enter(this)
		b.ret(b.sysCall(kind, path, n))
		b.enter(next)
	}
	b.ret(immValue(negEINVAL))
}

// put writes n bytes at p to fd, again after a short write: 0, or the
// first failure. Pending standard output goes first when fd is 1. Where
// threads share the output, the whole put holds the output lock.
func (b *builder) put(fd, p, n Value, buffered bool) {
	threads := b.outputThreads()
	if threads {
		b.emitCall(b.newVReg(), rtLock, nil)
	}
	ret := func(v Value) {
		if threads {
			b.emitCall(b.newVReg(), rtUnlock, nil)
		}
		b.ret(v)
	}
	if buffered {
		flush, rest := b.branch(CondEq, fd, immValue(1), "put_flush", "put")
		b.enter(flush)
		if threads {
			b.flushPending()
		} else {
			b.emitCall(b.newVReg(), rtFlush, nil)
		}
		b.current().Term = Term{Kind: TermBranch, Then: rest}
		b.enter(rest)
	}
	l := b.startLoop("put_head", p, n)
	at, left := l.vals[0], l.vals[1]
	body, done := b.branch(CondGt, left, immValue(0), "put_write", "put_done")
	b.enter(body)
	r := b.sysCall(sysWrite, fd, at, left)
	failed, wrote := b.branch(CondLt, r, immValue(0), "put_failed", "put_wrote")
	b.enter(failed)
	ret(r)
	b.enter(wrote)
	stuck, more := b.branch(CondEq, r, immValue(0), "put_stuck", "put_more")
	b.enter(stuck)
	ret(immValue(negEIO))
	b.enter(more)
	b.again(l, b.op(OpAdd, at, r), b.op(OpSub, left, r))
	b.enter(done)
	ret(immValue(0))
}

// stat is field 0 (size), 1 (kind: 0 file, 1 directory, 2 other) or 2
// (modification time in nanoseconds) of path, from statx on Linux and
// path_filestat_get under WASI.
func (b *builder) stat(path, field Value) {
	mark := b.newVReg()
	b.emit(OpHeapMark, mark, Value{}, Value{})
	blk := b.newVReg()
	b.emit(OpAlloc, blk, immValue(statWords), Value{})
	n := b.stringLen(path)
	load := func(word uint64) Value {
		v := b.newVReg()
		b.emit(OpLoad, v, blk, immValue(word))
		return v
	}
	var r Value
	if wasiTarget(b.target) {
		r = b.sysCall(sysFilestat, path, n, blk)
	} else {
		r = b.sysCall(sysStatx, path, n, blk)
	}
	failed, ok := b.branch(CondLt, r, immValue(0), "stat_failed", "stat_ok")
	b.enter(failed)
	b.emit(OpHeapReset, Value{}, mark, Value{})
	b.ret(r)
	b.enter(ok)
	var size, kind, mtime Value
	if wasiTarget(b.target) {
		// filestat: filetype (8 bits) at 16, size at 32, mtim at 48;
		// filetype 3 is a directory, 4 a regular file.
		size, mtime = load(4), load(6)
		ft := b.newVReg()
		b.emit(OpLoadByte, ft, blk, immValue(16))
		kind = b.choose(CondEq, ft, immValue(4), immValue(0), b.choose(CondEq, ft, immValue(3), immValue(1), immValue(2)))
	} else {
		// statx: stx_mode (16 bits) at 28, stx_size at 40, stx_mtime
		// {seconds, nanoseconds (32 bits)} at 112.
		format := b.op(OpAnd, b.op(OpSar, load(3), immValue(32)), immValue(0xf000))
		size = load(5)
		nsec := b.op(OpAnd, load(15), immValue(0xffffffff))
		mtime = b.op(OpAdd, b.op(OpMul, load(14), immValue(nsPerSec)), nsec)
		kind = b.choose(CondEq, format, immValue(0x8000), immValue(0), b.choose(CondEq, format, immValue(0x4000), immValue(1), immValue(2)))
	}
	b.emit(OpHeapReset, Value{}, mark, Value{})
	out := b.choose(CondEq, field, immValue(2), mtime, immValue(negEINVAL))
	out = b.choose(CondEq, field, immValue(1), kind, out)
	b.ret(b.choose(CondEq, field, immValue(0), size, out))
}

// clock is the time of clock c in nanoseconds.
func (b *builder) clock(c Value) {
	mark := b.newVReg()
	b.emit(OpHeapMark, mark, Value{}, Value{})
	blk := b.newVReg()
	b.emit(OpAlloc, blk, immValue(2), Value{})
	kind := sysClockGettime
	if wasiTarget(b.target) {
		kind = sysClockTimeGet
	}
	r := b.sysCall(kind, c, blk)
	failed, ok := b.branch(CondLt, r, immValue(0), "clock_failed", "clock_ok")
	b.enter(failed)
	b.emit(OpHeapReset, Value{}, mark, Value{})
	b.ret(r)
	b.enter(ok)
	ns := b.newVReg()
	b.emit(OpLoad, ns, blk, immValue(0))
	if !wasiTarget(b.target) {
		nsec := b.newVReg()
		b.emit(OpLoad, nsec, blk, immValue(1))
		ns = b.op(OpAdd, b.op(OpMul, ns, immValue(nsPerSec)), nsec)
	}
	b.emit(OpHeapReset, Value{}, mark, Value{})
	b.ret(ns)
}

// sleep suspends the thread for at least ns nanoseconds: nanosleep,
// again for the remaining time after a signal, on Linux; poll_oneoff on
// one relative monotonic-clock subscription under WASI.
func (b *builder) sleep(ns Value) {
	wait, none := b.branch(CondGt, ns, immValue(0), "sleep", "no_sleep")
	b.enter(none)
	b.ret(immValue(0))
	b.enter(wait)
	mark := b.newVReg()
	b.emit(OpHeapMark, mark, Value{}, Value{})
	blk := b.newVReg()
	store := func(word uint64, v Value) { b.emit(OpStore, Value{}, blk, immValue(word)).C = v }
	if wasiTarget(b.target) {
		// subscription {userdata, tag 0 (clock), clock id 1
		// (monotonic), timeout, precision 0, flags 0 (relative)}, then
		// the event and the event count.
		b.emit(OpAlloc, blk, immValue(11), Value{})
		for w, v := range []Value{immValue(0), immValue(0), immValue(1), ns, immValue(0), immValue(0)} {
			store(uint64(w), v)
		}
		b.blockSys(b.newVReg(), sysPollOneoff, blk, b.op(OpAdd, blk, immValue(wasiSubscriptionSize)),
			b.op(OpAdd, blk, immValue(wasiSubscriptionSize+wasiEventSize)))
	} else {
		b.emit(OpAlloc, blk, immValue(2), Value{})
		store(0, b.op(OpDiv, ns, immValue(nsPerSec)))
		store(1, b.op(OpMod, ns, immValue(nsPerSec)))
		head := b.addBlock("nanosleep")
		done := b.addBlock("slept")
		b.current().Term = Term{Kind: TermBranch, Then: head}
		b.enter(head)
		r := b.newVReg()
		b.blockSys(r, sysNanosleep, blk)
		b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: r, B: immValue(eintr), Then: head, Else: done}
		b.enter(done)
	}
	b.emit(OpHeapReset, Value{}, mark, Value{})
	b.ret(immValue(0))
}

// cStringLen is the length of the NUL-terminated string at p.
func (b *builder) cStringLen(p Value) Value {
	l := b.startLoop("strlen", immValue(0))
	k := l.vals[0]
	c := b.newVReg()
	b.emit(OpLoadByte, c, p, k)
	more, done := b.branch(CondNe, c, immValue(0), "strlen_more", "strlen_done")
	b.enter(more)
	b.again(l, b.op(OpAdd, k, immValue(1)))
	b.enter(done)
	return k
}

// entries is the command line (environ false) or the environment, each
// entry followed by a NUL: on Linux copied from the initial stack, whose
// block the entry stored at argBlockSymbol; under WASI from
// args_get/environ_get, whose text is in that form already.
func (b *builder) entries(environ bool) Value {
	if wasiTarget(b.target) {
		sizes, get := sysArgsSizesGet, sysArgsGet
		if environ {
			sizes, get = sysEnvironSizesGet, sysEnvironGet
		}
		mark := b.newVReg()
		b.emit(OpHeapMark, mark, Value{}, Value{})
		blk := b.newVReg()
		b.emit(OpAlloc, blk, immValue(1), Value{})
		b.emit(OpStore, Value{}, blk, immValue(0)).C = immValue(0)
		b.blockSys(b.newVReg(), sizes, blk, b.op(OpAdd, blk, immValue(4)))
		w := b.newVReg()
		b.emit(OpLoad, w, blk, immValue(0))
		count := b.op(OpAnd, w, immValue(0xffffffff))
		size := b.op(OpAnd, b.op(OpSar, w, immValue(32)), immValue(0xffffffff))
		b.emit(OpHeapReset, Value{}, mark, Value{})
		text := b.newString(size)
		// The pointer array is scratch too, released once the text is in.
		ptrs, ptrMark := b.newVReg(), b.newVReg()
		b.emit(OpHeapMark, ptrMark, Value{}, Value{})
		b.emit(OpAlloc, ptrs, b.op(OpAdd, b.op(OpSar, count, immValue(1)), immValue(1)), Value{})
		b.blockSys(b.newVReg(), get, ptrs, text, b.op(OpShl, count, immValue(2)), size)
		b.emit(OpHeapReset, Value{}, ptrMark, Value{})
		return text
	}
	cell := b.buffer(argBlockSymbol, 8)
	block, argc := b.newVReg(), b.newVReg()
	b.emit(OpLoad, block, cell, immValue(0))
	b.emit(OpLoad, argc, block, immValue(0))
	first, count := immValue(1), argc
	if environ {
		// envp starts after argv's NULL and ends at a NULL of its own.
		first = b.op(OpAdd, argc, immValue(2))
		l := b.startLoop("env_count", immValue(0))
		at := b.op(OpAdd, first, l.vals[0])
		p := b.newVReg()
		b.emit(OpLoad, p, block, at)
		more, done := b.branch(CondNe, p, immValue(0), "env_more", "env_counted")
		b.enter(more)
		b.again(l, b.op(OpAdd, l.vals[0], immValue(1)))
		b.enter(done)
		count = l.vals[0]
	}
	pointer := func(k Value) Value {
		p := b.newVReg()
		b.emit(OpLoad, p, block, b.op(OpAdd, first, k))
		return p
	}
	total := b.foldLoop(count, immValue(0), func(k, acc Value) Value {
		return b.op(OpAdd, acc, b.op(OpAdd, b.cStringLen(pointer(k)), immValue(1)))
	})
	text := b.newString(total)
	b.foldLoop(count, immValue(0), func(k, at Value) Value {
		p := pointer(k)
		n := b.cStringLen(p)
		b.copyBytes(text, at, p, immValue(0), n)
		end := b.op(OpAdd, at, n)
		b.emit(OpStoreByte, Value{}, text, end).C = immValue(0)
		return b.op(OpAdd, end, immValue(1))
	})
	return text
}

// loadLE is the little-endian number of n bytes at p+at.
func (b *builder) loadLE(p, at Value, n int) Value {
	var v Value
	for i := range n {
		c := b.newVReg()
		b.emit(OpLoadByte, c, p, b.op(OpAdd, at, immValue(uint64(i))))
		if i == 0 {
			v = c
			continue
		}
		v = b.op(OpOr, v, b.op(OpShl, c, immValue(uint64(8*i))))
	}
	return v
}

// readDir reads the open directory fd to its end: the names but "." and
// "..", each followed by a NUL, in one string. The records are read into
// a buffer below the string, which grows in place at the arena top by
// readAllChunk words when a name does not fit (as readAll's), and is
// moved down over the buffer at the end. Linux reads struct
// linux_dirent64 records ({inode, offset, length (16 bits), type, name
// NUL-terminated}) with getdents64 until it returns 0; WASI reads
// dirent records ({next cookie, inode, name length (32 bits), type},
// then the name) with fd_readdir from a cookie, until a read leaves the
// buffer short. A failed read exits with ioErrorExitCode.
func (b *builder) readDir(fd Value) {
	wasi := wasiTarget(b.target)
	buf := b.newVReg()
	b.emit(OpAlloc, buf, immValue(dirBufferBytes/8+1), Value{})
	block, data := b.newVReg(), b.newVReg()
	b.emit(OpAlloc, block, immValue(1+readAllChunk), Value{})
	b.emit(OpAdd, data, block, immValue(8))

	batch := b.startLoop("dir_batch", immValue(0), immValue(8*readAllChunk-1), immValue(0))
	length, capacity, cookie := batch.vals[0], batch.vals[1], batch.vals[2]
	var used Value
	if wasi {
		usedAt := b.op(OpAdd, buf, immValue(dirBufferBytes))
		r := b.newVReg()
		b.blockSys(r, sysReaddir, fd, buf, immValue(dirBufferBytes), cookie, usedAt)
		b.ioErrorUnless(CondEq, r, immValue(0))
		w := b.newVReg()
		b.emit(OpLoad, w, buf, immValue(dirBufferBytes/8))
		used = b.op(OpAnd, w, immValue(0xffffffff))
	} else {
		used = b.newVReg()
		b.blockSys(used, sysGetdents, fd, buf, immValue(dirBufferBytes))
		b.ioErrorUnless(CondGe, used, immValue(0))
	}
	from := b.current().Label
	parse, finished := b.branch(CondGt, used, immValue(0), "dir_parse", "dir_end")
	finishedFrom := []PhiArg{{Pred: from, Value: length}}
	b.enter(parse)

	entry := b.startLoop("dir_entry", immValue(0), length, capacity, cookie)
	pos, elen, ecap, ecookie := entry.vals[0], entry.vals[1], entry.vals[2], entry.vals[3]
	header := uint64(19) // linux_dirent64's name offset
	if wasi {
		header = 24
	}
	whole, rest := b.branch(CondLe, b.op(OpAdd, pos, immValue(header)), used, "dir_record", "dir_batch_done")
	b.enter(whole)
	var name, nameLen, next, nextCookie Value
	if wasi {
		nameLen = b.loadLE(buf, b.op(OpAdd, pos, immValue(16)), 4)
		next = b.op(OpAdd, b.op(OpAdd, pos, immValue(header)), nameLen)
		in, cut := b.branch(CondLe, next, used, "dir_name", "dir_name_cut")
		b.enter(cut)
		b.current().Term = Term{Kind: TermBranch, Then: rest}
		b.enter(in)
		nextCookie = b.loadLE(buf, pos, 8)
	} else {
		reclen := b.loadLE(buf, b.op(OpAdd, pos, immValue(16)), 2)
		next = b.op(OpAdd, pos, reclen)
		nextCookie = ecookie
	}
	name = b.op(OpAdd, b.op(OpAdd, buf, pos), immValue(header))
	if !wasi {
		nameLen = b.cStringLen(name)
	}
	// "." and ".." are left out.
	c0, c1 := b.newVReg(), b.newVReg()
	b.emit(OpLoadByte, c0, name, immValue(0))
	b.emit(OpLoadByte, c1, name, immValue(1))
	dot0, dot1 := b.op(OpSetEq, c0, immValue('.')), b.op(OpSetEq, c1, immValue('.'))
	one := b.op(OpAnd, b.op(OpSetEq, nameLen, immValue(1)), dot0)
	two := b.op(OpAnd, b.op(OpSetEq, nameLen, immValue(2)), b.op(OpAnd, dot0, dot1))
	dots := b.op(OpOr, one, two)
	decide := b.current().Label
	skip, keep := b.branch(CondNe, dots, immValue(0), "dir_dots", "dir_keep")
	b.enter(keep)
	need := b.op(OpAdd, nameLen, immValue(1))
	room, grow := b.branch(CondGe, b.op(OpSub, ecap, elen), need, "dir_room", "dir_grow")
	b.enter(grow)
	extra := b.newVReg()
	b.emit(OpAlloc, extra, immValue(readAllChunk), Value{})
	b.trapUnlessCode(CondEq, extra, b.op(OpAdd, b.op(OpAdd, data, ecap), immValue(1)), "dir_grow", allocTrapCode)
	grown := b.op(OpAdd, ecap, immValue(8*readAllChunk))
	b.current().Term = Term{Kind: TermBranch, Then: room}
	grewFrom := b.current().Label
	b.enter(room)
	capNow := b.phi([]PhiArg{{Pred: keep, Value: ecap}, {Pred: grewFrom, Value: grown}})
	b.copyBytes(data, elen, name, immValue(0), nameLen)
	end := b.op(OpAdd, elen, nameLen)
	b.emit(OpStoreByte, Value{}, data, end).C = immValue(0)
	longer := b.op(OpAdd, end, immValue(1))
	b.current().Term = Term{Kind: TermBranch, Then: skip}
	keptFrom := b.current().Label
	b.enter(skip)
	lenNext := b.phi([]PhiArg{{Pred: decide, Value: elen}, {Pred: keptFrom, Value: longer}})
	capNext := b.phi([]PhiArg{{Pred: decide, Value: ecap}, {Pred: keptFrom, Value: capNow}})
	b.again(entry, next, lenNext, capNext, nextCookie)

	b.enter(rest)
	if wasi {
		// A short read was the last.
		more, last := b.branch(CondEq, used, immValue(dirBufferBytes), "dir_more", "dir_last")
		b.enter(more)
		b.again(batch, elen, ecap, ecookie)
		b.enter(last)
		finishedFrom = append(finishedFrom, PhiArg{Pred: last, Value: elen})
		b.current().Term = Term{Kind: TermBranch, Then: finished}
	} else {
		b.again(batch, elen, ecap, ecookie)
	}
	b.enter(finished)
	total := b.phi(finishedFrom)
	// The string moves down over the buffer: buf's first word is its
	// length; the copy runs forward and the source starts more than a
	// buffer above.
	final := b.op(OpAdd, buf, immValue(8))
	b.emit(OpStore, Value{}, buf, immValue(0)).C = total
	b.copyBytes(final, immValue(0), data, immValue(0), total)
	b.emit(OpStoreByte, Value{}, final, total).C = immValue(0)
	b.releaseTail(final, total)
	b.ret(final)
}

// storeArgBlock makes a Linux program's entry store its argument block's
// address at argBlockSymbol when the runtime reads the command line or
// the environment.
func storeArgBlock(m *Module, layout *dataLayout) error {
	if !linuxTarget(m.Target) || !slices.ContainsFunc(m.Functions, func(fn Function) bool { return fn.Name == rtArgs || fn.Name == rtEnviron }) {
		return nil
	}
	if m.Entry == "" || len(m.Functions) == 0 || m.Functions[0].Name != m.Entry {
		return fmt.Errorf("backend: the command line and the environment are read in a whole program, not a separately compiled object")
	}
	fn := &m.Functions[0]
	next := maxVReg(fn)
	block, cell := regValue(next+1), regValue(next+2)
	entry := &fn.Blocks[0]
	entry.Insts = append([]Inst{
		{Op: OpArgv, Dst: block},
		{Op: OpDataAddr, Dst: cell, Target: layout.rodata.bssSymbol(argBlockSymbol, 8)},
		{Op: OpStore, A: cell, B: immValue(0), C: block},
	}, entry.Insts...)
	return nil
}

// charBuffer is the static scratch space writeChar encodes into.
const charBuffer = "hi%char"

// writeChar writes the UTF-8 encoding of the scalar value c to fd: one
// to four bytes in the static scratch space, then one rtOut, so it
// allocates nothing (freestanding code writes it through hi_write).
// Where threads share the output, it holds the output lock throughout.
func (b *builder) writeChar(fd, c Value) {
	threads := b.outputThreads()
	if threads {
		b.emitCall(b.newVReg(), rtLock, nil)
	}
	buf := b.buffer(charBuffer, 8)
	byteAt := func(i uint64, v Value) { b.emit(OpStoreByte, Value{}, buf, immValue(i)).C = v }
	// tail is continuation byte 0x80 | (c >> shift) & 63.
	tail := func(shift uint64) Value {
		return b.op(OpOr, b.op(OpAnd, b.op(OpSar, c, immValue(shift)), immValue(63)), immValue(0x80))
	}
	write := func(n uint64) {
		b.emitCall(b.newVReg(), b.lockedOut(), []Value{fd, buf, immValue(n)})
		if threads {
			b.emitCall(b.newVReg(), rtUnlock, nil)
		}
		b.ret(immValue(0))
	}
	one, more := b.branch(CondLt, c, immValue(0x80), "char1", "char_more")
	b.enter(one)
	byteAt(0, c)
	write(1)
	b.enter(more)
	two, more3 := b.branch(CondLt, c, immValue(0x800), "char2", "char_more3")
	b.enter(two)
	byteAt(0, b.op(OpOr, b.op(OpSar, c, immValue(6)), immValue(0xc0)))
	byteAt(1, tail(0))
	write(2)
	b.enter(more3)
	three, four := b.branch(CondLt, c, immValue(0x10000), "char3", "char4")
	b.enter(three)
	byteAt(0, b.op(OpOr, b.op(OpSar, c, immValue(12)), immValue(0xe0)))
	byteAt(1, tail(6))
	byteAt(2, tail(0))
	write(3)
	b.enter(four)
	byteAt(0, b.op(OpOr, b.op(OpSar, c, immValue(18)), immValue(0xf0)))
	byteAt(1, tail(12))
	byteAt(2, tail(6))
	byteAt(3, tail(0))
	write(4)
}
