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
	addr := uint64(1 << 20)
	want := outcome{kind: outReturned, value: 5, trace: []sysEvent{{name: sysWrite, args: []uint64{1, addr, 5}}}}
	if !o.equal(want) {
		t.Fatalf("got %+v, want %+v", o, want)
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
