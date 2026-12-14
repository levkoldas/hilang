package backend

// x86-64 encodings of the bit operations (bitops.go) and of the BMI2
// shifts, selected by the target CPU.

// vex emits a VEX prefix (Intel SDM vol. 2, §2.3): the two-byte form when
// it can express the instruction (map 0F, W = 0, no extended index or
// base register), the three-byte form otherwise. reg, index and base are
// the registers of ModRM.reg, SIB.index and ModRM.rm/SIB.base (only their
// fourth bit matters here), vvvv the extra source register, l the 256-bit
// length bit and pp the implied prefix (0 none, 1 66, 2 F3, 3 F2).
func (e *x86Encoder) vex(m byte, w bool, reg, index, base, vvvv int, l bool, pp byte) {
	last := byte(^vvvv&15)<<3 | pp
	if l {
		last |= 4
	}
	r := byte(0x80)
	if reg >= 8 {
		r = 0
	}
	if m == 1 && !w && index < 8 && base < 8 {
		e.emit(0xc5, r|last)
		return
	}
	b1 := r | m
	if index < 8 {
		b1 |= 0x40
	}
	if base < 8 {
		b1 |= 0x20
	}
	if w {
		last |= 0x80
	}
	e.emit(0xc4, b1, last)
}

// vex3 emits a register-direct 64-bit (VEX.W1) instruction of map 0F38.
func (e *x86Encoder) vex3(pp byte, opcode byte, reg, vvvv, rm int) {
	e.vex(2, true, reg, 0, rm, vvvv, false, pp)
	e.emit(opcode, 0xc0|byte(reg&7)<<3|byte(rm&7))
}

// bitCount encodes OpPopcnt, OpClz and OpCtz. popcnt needs the popcnt
// feature (expandBitCounts removes it otherwise); clz and ctz use
// lzcnt/tzcnt when the CPU has them, else bsr/bsf, which leave the
// destination undefined and set ZF for a zero source, plus a conditional
// move supplying the zero case.
func (e *x86Encoder) bitCount(op Opcode, dst, a x86Operand) {
	src := e.inReg(a, x86R10)
	t := x86R11
	if dst.kind == x86Reg {
		t = dst.reg
	}
	switch {
	case op == OpPopcnt:
		e.emit(0xf3)
		e.rm(true, []byte{0x0f, 0xb8}, t, xreg(src)) // popcnt t, src
	case op == OpClz && e.cpu.Has(FeatureLZCNT):
		e.emit(0xf3)
		e.rm(true, []byte{0x0f, 0xbd}, t, xreg(src)) // lzcnt t, src
	case op == OpCtz && e.cpu.Has(FeatureBMI1):
		e.emit(0xf3)
		e.rm(true, []byte{0x0f, 0xbc}, t, xreg(src)) // tzcnt t, src
	case op == OpClz:
		// clz = 63 − bsr, with bsr taken as −1 for zero.
		e.rm(true, []byte{0x0f, 0xbd}, x86R11, xreg(src)) // bsr r11, src
		e.loadImmKeepFlags(x86R10, ^uint64(0))
		e.rm(true, []byte{0x0f, 0x44}, x86R11, xreg(x86R10)) // cmovz r11, r10
		e.loadImmKeepFlags(x86R10, 63)
		e.alu(aluSub, xreg(x86R10), xreg(x86R11))
		e.move(dst, xreg(x86R10))
		return
	default: // OpCtz
		e.rm(true, []byte{0x0f, 0xbc}, x86R11, xreg(src)) // bsf r11, src
		e.loadImmKeepFlags(x86R10, 64)
		e.rm(true, []byte{0x0f, 0x44}, x86R11, xreg(x86R10)) // cmovz r11, r10
		e.move(dst, xreg(x86R11))
		return
	}
	e.move(dst, xreg(t))
}

// andNot encodes OpAndNot (a & ^b) with BMI1 andn: dst = ^vvvv & rm.
func (e *x86Encoder) andNot(dst, a, b x86Operand) {
	x := e.inReg(a, x86R10)
	y := e.inReg(b, x86R11)
	t := x86R11
	if dst.kind == x86Reg {
		t = dst.reg
	}
	e.vex3(0, 0xf2, t, y, x) // andn t, y, x
	e.move(dst, xreg(t))
}

// shiftBMI2 encodes a shift by a register count with shlx or sarx, which
// take the count in any register and leave the flags alone.
func (e *x86Encoder) shiftBMI2(digit int, dst, a, b x86Operand) {
	count := e.inReg(b, x86R10)
	src := e.inReg(a, x86R11)
	t := x86R11
	if dst.kind == x86Reg {
		t = dst.reg
	}
	pp := byte(1) // 66: shlx
	if digit == 7 {
		pp = 2 // F3: sarx
	}
	e.vex3(pp, 0xf7, t, count, src)
	e.move(dst, xreg(t))
}
