//go:build linux && arm64

package dap

import (
	"encoding/binary"
	"fmt"
	"unsafe"

	"golang.org/x/sys/unix"
)

// The AArch64 breakpoint is brk #0; the kernel reports it with si_code
// TRAP_BRKPT and the pc at it. A system call is svc #0.
var (
	trapInstr    = []byte{0x00, 0x00, 0x20, 0xd4}
	syscallInstr = []byte{0x01, 0x00, 0x00, 0xd4}
)

const (
	trapCode       = 1 // TRAP_BRKPT
	trapAdvancesPC = false
)

func pcOf(r *unix.PtraceRegs) uint64 { return r.Pc }

// regSetOf maps the ptrace registers to DWARF columns: x0–x30 are 0–30,
// sp 31, and the pc is kept in 32 (arm64ABI).
func regSetOf(r *unix.PtraceRegs) regSet {
	var s regSet
	for col, v := range r.Regs {
		s.set(uint64(col), v)
	}
	s.set(31, r.Sp)
	s.set(32, r.Pc)
	return s
}

// regField is the ptrace register of column col (as regSetOf maps them).
func regField(r *unix.PtraceRegs, col uint64) *uint64 {
	switch col {
	case 31:
		return &r.Sp
	case 32:
		return &r.Pc
	}
	return &r.Regs[col]
}

// ntPRFPREG is the register set of struct user_fpsimd_state: v0–v31 (16
// bytes each), then fpsr and fpcr.
const ntPRFPREG = 2

// fpRegs reads (or, with set, writes) the vector registers of a stopped
// thread with PTRACE_GETREGSET (SETREGSET).
func fpRegs(tid int, fp *[528]byte, set bool) error {
	req, what := unix.PTRACE_GETREGSET, "vector registers"
	if set {
		req, what = unix.PTRACE_SETREGSET, "setting the vector registers"
	}
	iov := unix.Iovec{Base: &fp[0]}
	iov.SetLen(len(fp))
	if _, _, e := unix.Syscall6(unix.SYS_PTRACE, uintptr(req), uintptr(tid), ntPRFPREG, uintptr(unsafe.Pointer(&iov)), 0, 0); e != 0 {
		return fmt.Errorf("%s of thread %d: %w", what, tid, e)
	}
	return nil
}

// vector is the low 64 bits of vector register k of a stopped thread.
func vector(tid, k int) (uint64, error) {
	var fp [528]byte
	if err := fpRegs(tid, &fp, false); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(fp[16*k:]), nil
}

// setVector sets the low 64 bits of vector register k of a stopped
// thread.
func setVector(tid, k int, w uint64) error {
	var fp [528]byte
	if err := fpRegs(tid, &fp, false); err != nil {
		return err
	}
	binary.LittleEndian.PutUint64(fp[16*k:], w)
	return fpRegs(tid, &fp, true)
}
