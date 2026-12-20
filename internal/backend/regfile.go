package backend

import (
	"math/bits"
	"strconv"
)

// regFile describes what the register allocator may assume about a target.
// Colors are the values a VReg ID takes after allocation; on every native
// target they are the hardware register numbers, so encoders, lifters and
// listings name the same register. Masks are sets of colors.
type regFile struct {
	avail         uint64 // allocatable colors
	fpAvail       uint64 // the floating-point colors among avail
	callerSaved   uint64 // destroyed by a call
	divClobber    uint64 // destroyed by Div, Mod and MulHi
	setClobber    uint64 // destroyed by SetXX
	shiftClobber  uint64 // destroyed by a shift with a register count
	atomicClobber uint64 // destroyed by an atomic (x86 cmpxchg uses RAX)
	vectorClobber uint64 // destroyed by a vector loop (its counters and bases)
	order         []int  // preferred color order when no hint applies
	argColor      []int  // colors in which the integer arguments of a call are passed, in order
	retColor      int    // color holding integer call results and returned values, -1 for none
	fpArgColor    []int  // colors of the float arguments, in order; nil: floats pass as integers
	fpRetColor    int    // color holding float results when fpArgColor is set
	quotColor     int    // color in which Div produces its result, -1 for none
	remColor      int    // color in which Mod produces its result, -1 for none
	countColor    int    // color a variable shift count must occupy, -1 for none
}

func maskOf(colors ...int) uint64 {
	var m uint64
	for _, c := range colors {
		m |= 1 << uint(c)
	}
	return m
}

func colorRange(lo, hi int) []int {
	out := make([]int, 0, hi-lo+1)
	for c := lo; c <= hi; c++ {
		out = append(out, c)
	}
	return out
}

func (r *regFile) count() int { return bits.OnesCount64(r.avail) }

// calleeSaved is the set of allocatable colors a call preserves.
func (r *regFile) calleeSaved() uint64 { return r.avail &^ r.callerSaved }

// argLocs appends to dst the location of each parameter of a call with
// signature sig (§5.1): integer parameters take argColor in order and
// float ones fpArgColor in order (argColor too on a target without FP
// argument registers); the rest are stack words in parameter order. A
// location ≥ 0 is a color, -1-k is stack word k: at the bottom of the
// caller's frame, just above the return address in the callee's. A C
// signature carries its own locations (CConv, cabi.go).
func (r *regFile) argLocs(dst []int, sig Signature) []int {
	if sig.C != nil {
		return append(dst, sig.C.Locs...)
	}
	ints, floats, stack := 0, 0, 0
	for _, c := range sig.Params {
		switch {
		case c == ClassFloat && r.fpArgColor != nil:
			if floats < len(r.fpArgColor) {
				dst = append(dst, r.fpArgColor[floats])
				floats++
				continue
			}
		case ints < len(r.argColor):
			dst = append(dst, r.argColor[ints])
			ints++
			continue
		}
		dst = append(dst, -1-stack)
		stack++
	}
	return dst
}

// stackArgs is the number of outgoing stack words a call with signature
// sig uses.
func (r *regFile) stackArgs(sig Signature) int {
	if sig.C != nil {
		return sig.C.Stack
	}
	var buf [16]int
	n := 0
	for _, loc := range r.argLocs(buf[:0], sig) {
		if loc < 0 {
			n++
		}
	}
	return n
}

// popped is the number of stack words a callee of signature sig removes
// on its return: HILANG functions pop their stack parameters (callee-
// pops, so a tail call may pass more stack words than its caller
// received; tailcalls.go), rounded up to an even count, which keeps the
// stack pointer 16-byte aligned across calls and tail calls. A C call
// leaves its stack words to the caller.
func (r *regFile) popped(sig Signature) int {
	if sig.C != nil {
		return 0
	}
	return (r.stackArgs(sig) + 1) &^ 1
}

// resultColor is the color the result of a call with signature sig
// comes back in (its first word, for a C struct returned in registers).
func (r *regFile) resultColor(sig Signature) int {
	if sig.C != nil && len(sig.C.Results) > 0 {
		return sig.C.Results[0]
	}
	if sig.Result == ClassFloat && r.fpArgColor != nil {
		return r.fpRetColor
	}
	return r.retColor
}

// x86RegFile uses hardware register numbers as colors. RSP is the stack
// pointer and R10/R11 are the encoder's scratch registers; everything else is
// allocatable. Six of them (RBX, RBP, R12–R15) survive calls under the System
// V ABI; the encoder saves the ones a function uses. Binary64 values live
// in XMM0–XMM13 (colors 16+n), all caller-saved; XMM14 and XMM15 are the
// encoder's scratch and vector loops use XMM0–XMM7, and XMM8–XMM15 for
// their broadcast invariants.
var x86RegFile = regFile{
	avail: maskOf(append([]int{x86RAX, x86RCX, x86RDX, x86RBX, x86RBP, x86RSI, x86RDI,
		x86R8, x86R9, x86R12, x86R13, x86R14, x86R15}, colorRange(x86XMM0, x86XMM0+13)...)...),
	fpAvail: maskOf(colorRange(x86XMM0, x86XMM0+13)...),
	callerSaved: maskOf(append([]int{x86RAX, x86RCX, x86RDX, x86RSI, x86RDI, x86R8, x86R9},
		colorRange(x86XMM0, x86XMM0+13)...)...),
	vectorClobber: maskOf(colorRange(x86XMM0, x86XMM0+13)...),
	divClobber:    maskOf(x86RAX, x86RDX),
	shiftClobber:  maskOf(x86RCX),
	order: append([]int{x86RAX, x86RCX, x86RDX, x86RSI, x86RDI, x86R8, x86R9,
		x86RBX, x86RBP, x86R12, x86R13, x86R14, x86R15}, append(colorRange(x86XMM0+8, x86XMM0+13), colorRange(x86XMM0, x86XMM0+7)...)...),
	argColor:      []int{x86RDI, x86RSI, x86RDX, x86RCX, x86R8, x86R9},
	retColor:      x86RAX,
	fpArgColor:    colorRange(x86XMM0, x86XMM0+7),
	fpRetColor:    x86XMM0,
	quotColor:     x86RAX,
	remColor:      x86RDX,
	countColor:    x86RCX,
	atomicClobber: maskOf(x86RAX),
}

// armRegFile is AAPCS64: x0–x7 pass arguments (x0 the result), x9–x15
// are temporaries and x19–x28 survive calls; the encoder saves the ones a
// function uses with stp/ldp pairs. x8 (the system call number and the
// divide/multiply-high temporary), x16 and x17 (IP0/IP1, the ABI's
// intra-procedure scratch) are the encoder's scratch registers; x18 (the
// platform register), x29 (frame pointer), x30 (link register) and sp are
// never allocated. Division, shifts and comparisons work in any register,
// so they clobber nothing; argument parsing returns in x0, atomics use
// x9/x10 for the exclusive-store status and the new value, and vector
// loops x9–x12 for their counter and bases.
//
// Binary64 values live in the SIMD&FP registers, colors 32+n for vn:
// v0–v7 and v18–v31 are caller-saved, d8–d15 callee-saved (their low 64
// bits, all a double uses); v16 and v17 are the encoder's scratch. Vector
// loops use v0–v7, and v18–v25 for their broadcast invariants.
var armRegFile = regFile{
	avail: maskOf(append(append(append(append(colorRange(armX0, 7), colorRange(armX9, 15)...), colorRange(armX19, armX28)...),
		colorRange(armV0, armV0+15)...), colorRange(armV0+18, armV0+31)...)...),
	fpAvail: maskOf(append(colorRange(armV0, armV0+15), colorRange(armV0+18, armV0+31)...)...),
	callerSaved: maskOf(append(append(append(colorRange(armX0, 7), colorRange(armX9, 15)...),
		colorRange(armV0, armV0+7)...), colorRange(armV0+18, armV0+31)...)...),
	atomicClobber: maskOf(armX9, 10),
	vectorClobber: maskOf(append(append([]int{armX9, 10, 11, 12}, colorRange(armV0, armV0+7)...),
		colorRange(armV0+armVectorArg, armV0+armVectorArg+maxVectorArgs-1)...)...),
	order: append(append(append(append(append(colorRange(armX9, 15), colorRange(armX0, 7)...), colorRange(armX19, armX28)...),
		colorRange(armV0+18, armV0+31)...), colorRange(armV0, armV0+7)...), colorRange(armV0+8, armV0+15)...),
	argColor:   colorRange(armX0, 7),
	retColor:   armX0,
	fpArgColor: colorRange(armV0, armV0+7),
	fpRetColor: armV0,
	quotColor:  -1,
	remColor:   -1,
	countColor: -1,
}

// riscvRegFile is the RISC-V LP64 integer convention: a0–a7 pass
// arguments (a0 the result), t3–t6 are temporaries and s0–s11 survive
// calls; the encoder saves the ones a function uses. t0–t2 are the
// encoder's scratch registers; zero, ra, sp, gp and tp are never
// allocated. Argument parsing returns in a0, a compare-and-swap loop
// keeps its new value in t4 and the store-conditional status in t3, and
// RVV vector loops (vector_rvv.go) keep their addresses and count in
// t3–t6; the vector registers are never allocated.
//
// Binary64 values live in the F registers, colors 32+n for fn: ft2–ft11
// and fa0–fa7 are caller-saved, fs0–fs11 callee-saved; ft0 and ft1 are
// the encoder's scratch.
var riscvRegFile = regFile{
	avail: maskOf(append(append(append(append(colorRange(riscvS0, riscvS1), colorRange(riscvA0, riscvA7)...),
		colorRange(riscvS2, riscvS11)...), colorRange(riscvT3, riscvT6)...), colorRange(riscvF0+2, riscvF0+31)...)...),
	fpAvail: maskOf(colorRange(riscvF0+2, riscvF0+31)...),
	callerSaved: maskOf(append(append(append(append(colorRange(riscvA0, riscvA7), colorRange(riscvT3, riscvT6)...),
		colorRange(riscvF0+2, riscvF0+7)...), colorRange(riscvF0+10, riscvF0+17)...), colorRange(riscvF0+28, riscvF0+31)...)...),
	atomicClobber: maskOf(riscvT3, riscvT4),
	vectorClobber: maskOf(colorRange(riscvT3, riscvT6)...),
	order: append(append(append(append(append(append(append(colorRange(riscvT3, riscvT6), colorRange(riscvA0, riscvA7)...),
		colorRange(riscvS0, riscvS1)...), colorRange(riscvS2, riscvS11)...),
		colorRange(riscvF0+2, riscvF0+7)...), colorRange(riscvF0+28, riscvF0+31)...), colorRange(riscvF0+10, riscvF0+17)...),
		append(colorRange(riscvF0+8, riscvF0+9), colorRange(riscvF0+18, riscvF0+27)...)...),
	argColor:   colorRange(riscvA0, riscvA7),
	retColor:   riscvA0,
	fpArgColor: colorRange(riscvF0+10, riscvF0+17),
	fpRetColor: riscvF0 + 10,
	quotColor:  -1,
	remColor:   -1,
	countColor: -1,
}

// bpfRegFile is the eBPF calling convention: r1–r5 pass arguments, r0
// returns, r6–r9 survive calls (the kernel's interpreter and JITs keep a
// caller's r6–r9 across a bpf-to-bpf call, so the callee never saves
// them), and r10 is the read-only frame pointer. r4 and r5 are the
// encoder's scratch registers, so arguments 3 and 4 are written last.
var bpfRegFile = regFile{
	avail:       maskOf(bpfR0, bpfR1, bpfR2, bpfR3, bpfR6, bpfR7, bpfR8, bpfR9),
	callerSaved: maskOf(bpfR0, bpfR1, bpfR2, bpfR3),
	order:       []int{bpfR0, bpfR1, bpfR2, bpfR3, bpfR6, bpfR7, bpfR8, bpfR9},
	argColor:    []int{bpfR1, bpfR2, bpfR3, bpfR4, bpfR5},
	retColor:    bpfR0,
	quotColor:   -1,
	remColor:    -1,
	countColor:  -1,
}

// wasmRegFile maps colors to Wasm locals, which calls do not disturb.
var wasmRegFile = func() regFile {
	r := regFile{avail: ^uint64(0), retColor: -1, quotColor: -1, remColor: -1, countColor: -1}
	for c := range 64 {
		r.order = append(r.order, c)
	}
	return r
}()

// regFileVariants are the register files of every module shape, indexed
// by fileIndex: allocating modules reserve the arena pointer and limit,
// instrumented ones also the profile counters' base, and (x86-64) with
// BMI2 a shift by a register count (shlx/sarx) takes the count in any
// register, so RCX is neither clobbered nor required.
type regFileVariants [8]regFile

func fileIndex(heap, profile, bmi2 bool) int {
	i := 0
	if heap {
		i |= 1
	}
	if profile {
		i |= 2
	}
	if bmi2 {
		i |= 4
	}
	return i
}

func variantsOf(base regFile, heapRegs, profileRegs uint64, bmi2 func(*regFile)) (files regFileVariants) {
	for i := range files {
		heap, profile, withBMI2 := i&1 != 0, i&2 != 0, i&4 != 0
		r := base
		reserved := uint64(0)
		if heap || profile {
			reserved |= heapRegs
		}
		if profile {
			reserved |= profileRegs
		}
		r.avail &^= reserved
		r.order = nil
		for _, c := range base.order {
			if reserved&(1<<uint(c)) == 0 {
				r.order = append(r.order, c)
			}
		}
		if withBMI2 && bmi2 != nil {
			bmi2(&r)
		}
		files[i] = r
	}
	return files
}

// x86Files: R14 (arena limit), R15 (arena pointer), R13 (profile base).
var x86Files = variantsOf(x86RegFile, maskOf(x86R14, x86R15), maskOf(x86R13), func(r *regFile) {
	r.shiftClobber = 0
	r.countColor = -1
})

// armFiles: x27 (arena limit), x28 (arena pointer), x26 (profile base).
var armFiles = variantsOf(armRegFile, maskOf(armX27, armX28), maskOf(armX26), nil)

// riscvFiles: s10 (arena limit), s11 (arena pointer), s9 (profile base).
var riscvFiles = variantsOf(riscvRegFile, maskOf(riscvS10, riscvS11), maskOf(riscvS9), nil)

// moduleFileIndex is the variant of m's register file.
func moduleFileIndex(m *Module) int {
	bmi2 := (m.Target == X86_64 || m.Target == "") && m.CPU.Has(FeatureBMI2)
	return fileIndex(m.Heap, m.Heap && m.profileBytes > 0, bmi2)
}

// regFileOf is the register file of a module: arena registers are
// reserved when it allocates, the profile base when instrumented, and the
// target CPU decides the shift constraints.
func regFileOf(m *Module) *regFile {
	switch m.Target {
	case X86_64, "":
		return &x86Files[moduleFileIndex(m)]
	case AArch64:
		return &armFiles[moduleFileIndex(m)]
	case RISCV64:
		return &riscvFiles[moduleFileIndex(m)]
	case BPF:
		return &bpfRegFile
	}
	return &wasmRegFile
}

// regFileKey names m's register file for a checker: "<target>:<index>"
// into the target's variants, else the target.
func regFileKey(m *Module) string {
	switch m.Target {
	case X86_64, "":
		return string(X86_64) + ":" + strconv.Itoa(moduleFileIndex(m))
	case AArch64, RISCV64:
		return string(m.Target) + ":" + strconv.Itoa(moduleFileIndex(m))
	}
	return string(m.Target)
}
