//go:build linux && amd64

package dap

import (
	"encoding/binary"
	"fmt"
	"unsafe"

	"golang.org/x/sys/unix"
)

// The x86-64 breakpoint is int3; the kernel reports it with si_code
// SI_KERNEL and the pc past it. A system call is the syscall instruction.
var (
	trapInstr    = []byte{0xcc}
	syscallInstr = []byte{0x0f, 0x05}
)

const (
	trapCode       = 0x80 // SI_KERNEL
	trapAdvancesPC = true
)

func pcOf(r *unix.PtraceRegs) uint64 { return r.Rip }

// regSetOf maps the ptrace registers to DWARF columns.
func regSetOf(r *unix.PtraceRegs) regSet {
	var s regSet
	for col, v := range [...]uint64{r.Rax, r.Rdx, r.Rcx, r.Rbx, r.Rsi, r.Rdi, r.Rbp, r.Rsp,
		r.R8, r.R9, r.R10, r.R11, r.R12, r.R13, r.R14, r.R15, r.Rip} {
		s.set(uint64(col), v)
	}
	return s
}

// regField is the ptrace register of DWARF column col (as regSetOf
// maps them).
func regField(r *unix.PtraceRegs, col uint64) *uint64 {
	return [...]*uint64{&r.Rax, &r.Rdx, &r.Rcx, &r.Rbx, &r.Rsi, &r.Rdi, &r.Rbp, &r.Rsp,
		&r.R8, &r.R9, &r.R10, &r.R11, &r.R12, &r.R13, &r.R14, &r.R15, &r.Rip}[col]
}

// fpRegs reads (or, with set, writes) struct user_fpregs_struct of a
// stopped thread, whose xmm register k is at byte 160+16k.
func fpRegs(tid int, fp *[512]byte, set bool) error {
	req, what := unix.PTRACE_GETFPREGS, "vector registers"
	if set {
		req, what = unix.PTRACE_SETFPREGS, "setting the vector registers"
	}
	if _, _, e := unix.Syscall6(unix.SYS_PTRACE, uintptr(req), uintptr(tid), 0, uintptr(unsafe.Pointer(&fp[0])), 0, 0); e != 0 {
		return fmt.Errorf("%s of thread %d: %w", what, tid, e)
	}
	return nil
}

// vector is the low 64 bits of xmm register k of a stopped thread.
func vector(tid, k int) (uint64, error) {
	var fp [512]byte
	if err := fpRegs(tid, &fp, false); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(fp[160+16*k:]), nil
}

// setVector sets the low 64 bits of xmm register k of a stopped thread.
func setVector(tid, k int, w uint64) error {
	var fp [512]byte
	if err := fpRegs(tid, &fp, false); err != nil {
		return err
	}
	binary.LittleEndian.PutUint64(fp[160+16*k:], w)
	return fpRegs(tid, &fp, true)
}
