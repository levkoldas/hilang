package backend

import (
	"errors"
	"fmt"
)

// Capability is something a program can need that some targets do not
// provide: an eBPF program has no heap, a freestanding one no file system.
type Capability string

const (
	// CapHeap is arena allocation: arrays, boxed values, profile counters.
	CapHeap Capability = "heap"
	// CapConstantPool is read-only data: string literals.
	CapConstantPool Capability = "constant-pool"
	// CapFloat is floating-point arithmetic.
	CapFloat Capability = "float"
	// CapThreads is threads, atomics and shared memory.
	CapThreads Capability = "threads"
	// CapArgv is the process argument vector.
	CapArgv Capability = "argv"
	// CapFileSystem is operating-system I/O beyond writing the console.
	CapFileSystem Capability = "file-system"
	// CapOutput is standard output and standard error.
	CapOutput Capability = "output"
	// CapStderr is standard error as a stream apart from standard output
	// (a freestanding image has one console).
	CapStderr Capability = "stderr"
	// CapWideCalls is calls of more than five arguments.
	CapWideCalls Capability = "wide-calls"
	// CapLargeFrames is stack beyond the eBPF verifier's 512 bytes, in
	// one frame or summed along a chain of calls.
	CapLargeFrames Capability = "large-frames"
	// CapRecursion is a function that can call itself, directly or
	// through others: the eBPF verifier rejects every call-graph cycle.
	CapRecursion Capability = "recursion"
	// CapDeepCalls is a chain of calls more than the eBPF verifier's 8
	// frames deep.
	CapDeepCalls Capability = "deep-calls"
	// CapForeign is calling C functions and being called by C code
	// (choices.md C21): the platform C ABI of a native target.
	CapForeign Capability = "foreign"
	// CapIndirectCalls is calling through a code address: a closure that
	// crosses an object boundary (the closure ABI) or a C callback. The
	// eBPF verifier admits only direct calls.
	CapIndirectCalls Capability = "indirect-calls"
	// CapBPFContext is an eBPF program context (std::bpf's XdpMd, PtRegs,
	// …) as the entry's parameter: the eBPF target alone passes one, so
	// such a program runs only there.
	CapBPFContext Capability = "bpf-context"
)

// LimitError reports a program that needs a capability its target does
// not provide. It is the only build error a target's limits explain;
// every other build error is a compiler defect.
type LimitError struct {
	Capability Capability
	msg        string
}

func (e *LimitError) Error() string { return e.msg }

// limitf is a LimitError for capability c with a formatted message.
func limitf(c Capability, format string, args ...any) error {
	return &LimitError{Capability: c, msg: fmt.Sprintf(format, args...)}
}

// Limit is the capability err reports its target lacks, if err is (or
// wraps) a LimitError.
func Limit(err error) (Capability, bool) {
	var le *LimitError
	if errors.As(err, &le) {
		return le.Capability, true
	}
	return "", false
}
