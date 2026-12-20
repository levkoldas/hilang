package backend

import (
	"fmt"
	"maps"
	"slices"
	"strings"
)

// Freestanding code (specification.md §5.5) runs without an operating
// system, linked with the startup object of codegen's runtime.go, which
// calls the entry as hi_main. Every service the Linux code gets from a
// system call comes from that object instead:
//
//   - an exit or a trap passes its code to hi_halt(code), which never
//     returns (TermExit, the overflow exit, arena exhaustion);
//   - a write is a call of hi_write(fd, buffer, bytes), the console;
//   - the arena is the region [__hi_arena_start, __hi_arena_end), whose
//     addresses the entry takes PC-relatively instead of mapping one;
//   - there is no stack-overflow signal handler to install;
//   - there is no command line: the argument block (OpArgv) is a
//     constant zero word, argc 0.
//
// Reading, opening and creating files and threads need an operating
// system and are rejected at compile time, so a freestanding image holds
// no system-call instruction of its own. On RISC-V the SBI builtins
// (sbi_call, sbi_value) are calls of the startup object's
// hi_sbi_call(eid, fid, a0, a1, a2) and hi_sbi_value: one ecall each,
// returning the SBI error (a0) or value (a1).
//
// Interrupt handlers (core.InterruptVector) are functions of no arguments
// that the startup object's vector table enters through a stub saving
// and restoring the interrupted registers; the module exports each (so it
// is kept and has the platform ABI) and lists it in Interrupts, which
// codegen turns into the vector table.
const (
	rtHalt       = "hi_halt"
	rtWrite      = "hi_write"
	rtSBICall    = "hi_sbi_call"
	rtSBIValue   = "hi_sbi_value"
	rtArenaStart = "__hi_arena_start"
	rtArenaEnd   = "__hi_arena_end"
)

// runtimeSignatures are the startup object's functions a freestanding
// module calls.
var runtimeSignatures = map[string]Signature{
	rtHalt:     {Params: []Class{ClassInt}},
	rtWrite:    {Params: []Class{ClassInt, ClassInt, ClassInt}},
	rtSBICall:  {Params: []Class{ClassInt, ClassInt, ClassInt, ClassInt, ClassInt}, Result: ClassInt},
	rtSBIValue: {Params: []Class{ClassInt, ClassInt, ClassInt, ClassInt, ClassInt}, Result: ClassInt},
}

// Interrupt is a declared interrupt handler: the vector the hardware
// enters it through and the function it runs.
type Interrupt struct {
	Vector int
	Func   string
}

// InterruptVectors is the number of vectors of t's table: the x86-64 IDT's
// 256 gates, the 16 entries of an AArch64 exception vector table (4
// exception kinds × 4 origins), and RISC-V's vectored stvec: entry 0 for
// every exception, entry n for interrupt cause n.
func InterruptVectors(t Target) int {
	switch t {
	case X86_64:
		return 256
	case AArch64, RISCV64:
		return 16
	}
	return 0
}

// checkPlatformCalls rejects interrupt handlers, SBI calls and device
// accesses a target does not have: handlers and device accesses need a
// freestanding target, SBI calls a RISC-V one.
func checkPlatformCalls(m *Module, freestanding bool) error {
	if len(m.Interrupts) > 0 {
		if !freestanding {
			return fmt.Errorf("backend: interrupt handlers need a freestanding target (-unknown-none-elf); %s is entered at interrupt<%d>", m.Interrupts[0].Func, m.Interrupts[0].Vector)
		}
		for _, in := range m.Interrupts {
			if n := InterruptVectors(m.Target); in.Vector >= n {
				return fmt.Errorf("backend: interrupt<%d> (%s): %s has vectors 0..%d", in.Vector, in.Func, m.Target, n-1)
			}
		}
	}
	for fi := range m.Functions {
		for bi := range m.Functions[fi].Blocks {
			for _, inst := range m.Functions[fi].Blocks[bi].Insts {
				if inst.Op == OpCall && (inst.Target == rtSBICall || inst.Target == rtSBIValue) && (!freestanding || m.Target != RISCV64) {
					return fmt.Errorf("backend: %s: SBI calls exist only on riscv64-unknown-none-elf, not %s", m.Functions[fi].Name, m.Target)
				}
				if (inst.Op == OpMMIORead || inst.Op == OpMMIOWrite || inst.Op == OpFence && inst.Target == fenceIO) && !freestanding {
					return fmt.Errorf("backend: %s: memory-mapped I/O exists only on a freestanding target (-unknown-none-elf), not %s", m.Functions[fi].Name, m.Target)
				}
			}
		}
	}
	return nil
}

// makeFreestanding marks m as freestanding after checking that it needs
// nothing an operating system provides, and declares the startup
// object's functions as external.
func makeFreestanding(m *Module) error {
	switch m.Target {
	case X86_64, AArch64, RISCV64:
	default:
		return fmt.Errorf("backend: %s has no freestanding code", m.Target)
	}
	// A freestanding program has no C runtime (no startup object, no
	// thread pointer, no arena record): no C calls and no function C calls.
	for _, name := range slices.Sorted(maps.Keys(m.External)) {
		if m.External[name].C != nil {
			return limitf(CapForeign, "backend: %s is a C function, but a freestanding program has no C runtime", strings.TrimSuffix(name, foreignTarget("")))
		}
	}
	for fi := range m.Functions {
		if m.Functions[fi].C != nil {
			return limitf(CapForeign, "backend: %s is called by C, but a freestanding program has no C runtime", m.Functions[fi].Name)
		}
	}
	// One thread: the output needs no lock (io.go).
	m.Functions = slices.DeleteFunc(m.Functions, func(fn Function) bool { return fn.Name == rtLock || fn.Name == rtUnlock })
	for fi := range m.Functions {
		for bi := range m.Functions[fi].Blocks {
			blk := &m.Functions[fi].Blocks[bi]
			blk.Insts = slices.DeleteFunc(blk.Insts, func(inst Inst) bool {
				return inst.Op == OpCall && (inst.Target == rtLock || inst.Target == rtUnlock)
			})
		}
	}
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				switch {
				case inst.Op == OpArgv:
					// The empty string's address holds its NUL and
					// padding: eight zero bytes, an argc of 0.
					*inst = Inst{Op: OpDataAddr, Dst: inst.Dst, Target: m.rodata.stringSymbol(""), pos: inst.pos, scope: inst.scope}
				case inst.Op == OpSys && inst.Target == sysMbind:
					// No operating system places pages: the hint is void.
					*inst = Inst{Op: OpMov, Dst: inst.Dst, A: immediate(0), pos: inst.pos, scope: inst.scope}
				case inst.Op == OpSys && inst.Target == sysPoll:
					// No kernel to poll: the descriptor counts as ready.
					*inst = Inst{Op: OpMov, Dst: inst.Dst, A: immediate(1), pos: inst.pos, scope: inst.scope}
				case inst.Op == OpCall && slices.Contains(ioRuntime, inst.Target):
					return limitf(CapFileSystem, "backend: %s: a freestanding program has no operating system (%s)", fn.Name, inst.Target)
				case inst.Op == OpSys && inst.Target != sysWrite:
					return limitf(CapFileSystem, "backend: %s: a freestanding program has no file system (%s)", fn.Name, inst.Target)
				case inst.Op == OpSpawn || inst.Op == OpJoin:
					return limitf(CapThreads, "backend: %s: threads need an operating system; a freestanding program has none", fn.Name)
				}
			}
		}
	}
	m.Freestanding = true
	if m.External == nil {
		m.External = make(map[string]Signature, len(runtimeSignatures))
	}
	for name, sig := range runtimeSignatures {
		m.External[name] = sig
	}
	return nil
}

// linkData reports whether a data reference to name is the linker's to
// resolve: a constant of m's pool, the TLS area of the main thread
// (spawn copies its layout, concurrency.go) or (freestanding) an arena
// bound of the startup object.
func (m *Module) linkData(name string) bool {
	if _, ok := m.rodata.symbol(name); ok {
		return true
	}
	if m.CRuntime && slices.Contains(threadAreaSymbols, name) {
		return true
	}
	return m.Freestanding && (name == rtArenaStart || name == rtArenaEnd)
}
