package backend

import (
	"encoding/binary"
	"errors"
	"math/bits"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"

	"hilang/internal/hash"
)

// writeExecutable writes data to path as an executable under
// syscall.ForkLock's read lock: a concurrent fork (exec.Command in a
// parallel test) holds the write lock, so it cannot inherit the write
// descriptor, which would make exec of path fail with ETXTBSY.
func writeExecutable(t testing.TB, path string, data []byte) {
	t.Helper()
	syscall.ForkLock.RLock()
	defer syscall.ForkLock.RUnlock()
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o755)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

// runX86 wraps machine code in a minimal static ELF executable, runs it
// with args and returns the exit status.
func runX86(t *testing.T, code []byte, args ...string) int {
	t.Helper()
	const base = 0x400000
	const hdr = 64 + 56
	elf := make([]byte, hdr, hdr+len(code))
	copy(elf, []byte{0x7f, 'E', 'L', 'F', 2, 1, 1, 0})
	le := binary.LittleEndian
	le.PutUint16(elf[16:], 2)  // ET_EXEC
	le.PutUint16(elf[18:], 62) // EM_X86_64
	le.PutUint32(elf[20:], 1)
	le.PutUint64(elf[24:], base+hdr) // entry
	le.PutUint64(elf[32:], 64)       // phoff
	le.PutUint16(elf[52:], 64)       // ehsize
	le.PutUint16(elf[54:], 56)       // phentsize
	le.PutUint16(elf[56:], 1)        // phnum
	ph := elf[64:]
	le.PutUint32(ph[0:], 1)     // PT_LOAD
	le.PutUint32(ph[4:], 5)     // R+X
	le.PutUint64(ph[16:], base) // vaddr
	le.PutUint64(ph[24:], base)
	le.PutUint64(ph[32:], uint64(hdr+len(code)))
	le.PutUint64(ph[40:], uint64(hdr+len(code)))
	le.PutUint64(ph[48:], 0x1000)
	elf = append(elf, code...)
	path := filepath.Join(t.TempDir(), "prog")
	writeExecutable(t, path, elf)
	err := exec.Command(path, args...).Run()
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		if ee.ExitCode() < 0 {
			return -1
		}
		return ee.ExitCode()
	}
	if err != nil {
		t.Fatal(err)
	}
	return 0
}

func runtimeIsX86Linux() bool {
	return runtime.GOARCH == "amd64" && runtime.GOOS == "linux"
}

func TestInterpreterSystemCallTrace(t *testing.T) {
	m := &Module{Entry: "main", Functions: []Function{{Name: "main", Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpAlloc, Dst: regValue(0), A: immediate(1)},
		{Op: OpSys, Dst: regValue(1), Target: sysWrite, Args: []Value{immediate(1), regValue(0), immediate(5)}},
	}, Term: Term{Kind: TermReturn, Value: regValue(1)}}}}}}
	in := newInterpreter(m, nil)
	o, err := in.callOutcome(&m.Functions[0], nil)
	if err != nil {
		t.Fatal(err)
	}
	// The bytes written are recorded; the buffer's address is not
	// observed.
	want := outcome{kind: outReturned, value: 5, trace: []sysEvent{{name: sysWrite, args: []uint64{1, 0, 5}, data: make([]byte, 5)}}}
	if !o.equal(want) {
		t.Fatalf("got %+v, want %+v", o, want)
	}
	want.trace[0].data[4] = 1
	if o.equal(want) {
		t.Fatal("other bytes written compare equal")
	}
}

// Outcomes compare allocations through a correspondence between the two
// runs': returning another block, one holding another word, or blocks in
// another order differs; dropping a dead allocation, which moves the
// blocks after it, does not.
func TestOutcomeAllocationCorrespondence(t *testing.T) {
	r := regValue
	run := func(dead bool, tail ...Inst) outcome {
		var insts []Inst
		if dead {
			insts = append(insts, Inst{Op: OpAlloc, Dst: r(9), A: immediate(3)})
		}
		insts = append(insts,
			Inst{Op: OpAlloc, Dst: r(0), A: immediate(1)},
			Inst{Op: OpAlloc, Dst: r(1), A: immediate(1)},
			Inst{Op: OpStore, A: r(0), B: immediate(0), C: immediate(1)},
			Inst{Op: OpStore, A: r(1), B: immediate(0), C: immediate(2)},
			Inst{Op: OpAlloc, Dst: r(2), A: immediate(2)})
		insts = append(insts, tail...)
		m := &Module{Entry: "main", Functions: []Function{{Name: "main", Blocks: []Block{{Label: "entry", Insts: insts,
			Term: Term{Kind: TermReturn, Value: r(2)}}}}}}
		o, err := newInterpreter(m, nil).callOutcome(&m.Functions[0], nil)
		if err != nil {
			t.Fatal(err)
		}
		return o
	}
	pair := func(first, second int) []Inst {
		return []Inst{
			{Op: OpStore, A: r(2), B: immediate(0), C: r(first)},
			{Op: OpStore, A: r(2), B: immediate(1), C: r(second)},
		}
	}
	ret := func(v int) []Inst { return []Inst{{Op: OpMov, Dst: r(2), A: r(v)}} }
	if a, b := run(false, ret(0)...), run(false, ret(1)...); a.equal(b) {
		t.Fatal("blocks holding 1 and 2 compare equal")
	}
	if a, b := run(false, pair(0, 1)...), run(false, pair(1, 0)...); a.equal(b) {
		t.Fatal("pairs of blocks in another order compare equal")
	}
	if a, b := run(false, pair(0, 0)...), run(false, pair(0, 1)...); a.equal(b) {
		t.Fatal("a pair of one block twice and a pair of two blocks compare equal")
	}
	for _, tail := range [][]Inst{ret(0), ret(1), pair(0, 1), pair(1, 1)} {
		if a, b := run(false, tail...), run(true, tail...); !a.equal(b) || !b.equal(a) {
			t.Fatal("a dead allocation refutes")
		}
	}
}

func TestInterpreterCallClobbersBeforeWritingResult(t *testing.T) {
	m := &Module{Target: X86_64}
	rf := regFileOf(m)
	r := regValue(bits.TrailingZeros64(rf.avail & rf.callerSaved))
	m.Functions = []Function{
		{Name: "f", Blocks: []Block{{
			Label: "entry",
			Insts: []Inst{{Op: OpMov, Dst: r, A: immediate(11)}, {Op: OpCall, Dst: r, Target: "g", Args: []Value{r}}},
			Term:  Term{Kind: TermReturn, Value: r},
		}}},
		{Name: "g", Params: make([]Class, 1), Blocks: []Block{{
			Label: "entry",
			Insts: []Inst{{Op: OpLoadParam, Dst: r, B: immediate(0)}, {Op: OpAdd, Dst: r, A: r, B: immediate(1)}},
			Term:  Term{Kind: TermReturn, Value: r},
		}}},
	}
	in := newInterpreter(m, nil)
	in.rf = rf
	fn := &m.Functions[0]
	if got, err := in.call(fn, nil, 0); err != nil || got != 12 {
		t.Fatalf("call result = %d, %v; want 12", got, err)
	}
	fn.Blocks[0].Insts[1].Dst = Value{}
	if _, err := in.call(fn, nil, 0); err == nil || !strings.Contains(err.Error(), "read of undefined") {
		t.Fatalf("expected reading the clobbered register to fail, got %v", err)
	}
}

func TestInterpreterWordSpansPages(t *testing.T) {
	const word = uint64(0x8877665544332211)
	for _, addr := range []uint64{1, memPage - 7, memPage - 1, ^uint64(0) - 3} {
		in := newInterpreter(&Module{}, nil)
		in.storeByte(addr, 0x11)
		if got := in.load(addr); got != 0x11 {
			t.Fatalf("load at %#x with unwritten bytes = %#x, want 0x11", addr, got)
		}
		in.store(addr, word)
		for i := range uint64(8) {
			if got, want := in.loadByte(addr+i), byte(word>>(8*i)); got != want {
				t.Fatalf("byte %d at %#x = %#x, want %#x", i, addr, got, want)
			}
		}
		in.storeByte(addr+7, 0xaa)
		if got, want := in.load(addr), uint64(0xaa77665544332211); got != want {
			t.Fatalf("overlapping load at %#x = %#x, want %#x", addr, got, want)
		}
	}
}

// Every differential run reads the module's constant pool: a function
// loading a constant agrees with one returning it, and disagrees with
// one returning another word, on every run, the reset ones included.
func TestDisproofRunsReadConstants(t *testing.T) {
	const word = uint64(0x5eed_c0de_1234_5678)
	m := &Module{rodata: &rodataPool{}}
	sym := m.rodata.wordsSymbol([]uint64{7, word})
	load := &Function{Name: "f", Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpDataAddr, Dst: regValue(0), Target: sym},
			{Op: OpLoad, Dst: regValue(1), A: regValue(0), B: immediate(1)},
		},
		Term: Term{Kind: TermReturn, Value: regValue(1)},
	}}}
	constant := func(v uint64) *Function {
		return &Function{Name: "f", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: immediate(v)}}}}
	}
	m.Functions = []Function{*load}
	if desc, bad := interpretedDisproof(m, load, constant(word), hash.Hash{}); bad {
		t.Fatalf("loading the constant disproved against returning it: %s", desc)
	}
	if _, bad := interpretedDisproof(m, load, constant(word+1), hash.Hash{}); !bad {
		t.Fatal("loading the constant not disproved against returning another word")
	}
	in := newInterpreter(m, nil)
	for range 2 {
		in.resetRun(disproofFuel)
		if o, err := in.callOutcome(load, nil); err != nil || o.kind != outReturned || o.value != word {
			t.Fatalf("a reset run loaded %+v, %v; want %#x", o, err, word)
		}
	}
}

// An arena reset into an allocation shortens it to the words below the
// reset (readAll shrinks its buffer to what it read): the allocations
// after reuse the memory above, which is no longer the block's. Two runs
// returning the shrunk block agree whatever they store there afterwards.
func TestOutcomeShrunkAllocation(t *testing.T) {
	r := regValue
	run := func(later uint64) outcome {
		m := &Module{Entry: "main", Functions: []Function{{Name: "main", Blocks: []Block{{Label: "entry", Insts: []Inst{
			{Op: OpAlloc, Dst: r(0), A: immediate(4)},
			{Op: OpStore, A: r(0), B: immediate(0), C: immediate(7)},
			{Op: OpAdd, Dst: r(1), A: r(0), B: immediate(8)},
			{Op: OpHeapReset, A: r(1)},
			{Op: OpAlloc, Dst: r(2), A: immediate(2)},
			{Op: OpStore, A: r(2), B: immediate(0), C: immediate(later)},
		}, Term: Term{Kind: TermReturn, Value: r(0)}}}}}}
		o, err := newInterpreter(m, nil).callOutcome(&m.Functions[0], nil)
		if err != nil {
			t.Fatal(err)
		}
		return o
	}
	if a, b := run(1), run(2); !a.equal(b) {
		t.Fatal("words above an arena reset compared as the shrunk block's")
	}
}
