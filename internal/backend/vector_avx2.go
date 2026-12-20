package backend

import "fmt"

// vectorAVX2 encodes OpVector with AVX2 on 256-bit ymm registers, four
// 64-bit lanes per iteration (the vectorizer made the count a multiple of
// four): r10 runs from count·8 down to 0 in steps of 32 bytes, ymm0/ymm1
// hold the loaded x and y, ymm2 the broadcast c, ymm8–ymm15 the other
// broadcast invariants (vectorArgs), ymm3/ymm4 temporaries and ymm5 a
// reduction's accumulator. The three-operand VEX forms need no
// copies. vzeroupper ends the loop, so the legacy SSE code around it runs
// without AVX state transitions.
//
// A source with stride s ≠ 1 is gathered: ymm15 holds the lane offsets
// [0, s, 2s, 3s] (in words), r11 = base + s·r10 addresses the group's
// first lane, and vpgatherqq loads [r11 + 8·ymm15] under an all-ones
// mask in ymm3 (the gather clears it). The sources' strides other than
// 1 must be equal.
func (e *x86Encoder) vectorAVX2(inst *Inst, kind string, steps []vectorStep, strides vectorStrides, args []int, dst, src1, src2, count x86Operand, usesC, usesY bool) error {
	stride := uint64(1)
	for _, s := range strides {
		if s != 1 && stride != 1 && s != stride || s > maxVectorStride {
			return fmt.Errorf("vector %q: unequal strides", inst.Target)
		}
		if s != 1 {
			stride = s
		}
	}
	vop := e.vop
	lane := map[string]byte{"add": 0xd4, "sub": 0xfb, "and": 0xdb, "or": 0xeb, "xor": 0xef}
	red := reduction(kind)
	switch red {
	case "":
	case "and":
		vop(0x76, true, 5, 5, 5) // vpcmpeqd ymm5, ymm5, ymm5: all ones
	default:
		vop(0xef, true, 5, 5, 5) // vpxor ymm5, ymm5, ymm5
	}
	e.move(xreg(x86R10), count)
	e.rm(true, []byte{0xc1}, 4, xreg(x86R10)) // shl r10, 3
	e.emit(3)
	jz := len(e.code)
	e.emit(0x0f, 0x84, 0, 0, 0, 0) // jz done (rel32: the body exceeds rel8 with many steps)
	if usesC {
		c := e.inReg(src2, x86R11)
		e.vex(1, true, 2, 0, c, 0, false, 1)
		e.emit(0x6e, 0xc0|2<<3|byte(c&7)) // vmovq xmm2, c
		e.vex(2, false, 2, 0, 2, 0, true, 1)
		e.emit(0x59, 0xc0|2<<3|2) // vpbroadcastq ymm2, xmm2
	}
	if stride != 1 {
		e.loadImm(x86R11, stride)
		e.vex(1, true, 15, 0, x86R11, 0, false, 1)
		e.emit(0x6e, 0xc0|7<<3|byte(x86R11&7)) // vmovq xmm15, r11: [s, 0]
		e.vex(1, false, 7, 0, 15, 15, false, 1)
		e.emit(0x73, 0xc0|7<<3|7, 8) // vpslldq xmm15, xmm15, 8: [0, s]
		e.loadImm(x86R11, 2*stride)
		e.vex(1, true, 3, 0, x86R11, 0, false, 1)
		e.emit(0x6e, 0xc0|3<<3|byte(x86R11&7)) // vmovq xmm3, r11
		e.vex(2, false, 3, 0, 3, 0, false, 1)
		e.emit(0x59, 0xc0|3<<3|3)  // vpbroadcastq xmm3, xmm3: [2s, 2s]
		vop(0xd4, false, 3, 3, 15) // vpaddq xmm3, xmm3, xmm15: [2s, 3s]
		e.vex(3, false, 15, 0, 3, 15, true, 1)
		e.emit(0x38, 0xc0|7<<3|3, 1) // vinserti128 ymm15, ymm15, xmm3, 1
	}
	loop := len(e.code)
	e.alu(aluSub, xreg(x86R10), ximm(32))
	// vmovdqu ymm, [base + r10] (load 6F) or [base + r10], ymm (store 7F).
	mem := func(op byte, ymm int, base x86Operand) {
		b := e.inReg(base, x86R11)
		e.vex(1, false, ymm, x86R10, b, 0, true, 2)
		e.emit(op)
		if b&7 == 5 { // RBP/R13 base: an explicit zero displacement
			e.emit(0x44|byte(ymm)<<3, 0x10|byte(b&7), 0)
		} else {
			e.emit(0x04|byte(ymm)<<3, 0x10|byte(b&7))
		}
	}
	// load reads a source's four lanes into ymm: one vmovdqu at unit
	// stride, else the gather.
	load := func(ymm int, base x86Operand, s uint64) error {
		if s == 1 {
			mem(0x6f, ymm, base)
			return nil
		}
		e.rm(true, []byte{0x69}, x86R11, xreg(x86R10)) // imul r11, r10, s
		e.emit32(uint32(s))
		switch {
		case base.kind == x86Reg || base.kind == x86Mem:
			e.rm(true, []byte{0x03}, x86R11, base) // add r11, base
		case base.kind == x86Imm && fitsInt32(base.imm):
			e.alu(aluAdd, xreg(x86R11), base)
		default:
			return fmt.Errorf("vector %q: gather base %v", inst.Target, base)
		}
		vop(0x76, true, 3, 3, 3) // vpcmpeqd ymm3, ymm3, ymm3: gather every lane
		e.vex(2, true, ymm, 15, x86R11, 3, true, 1)
		e.emit(0x91, byte(ymm&7)<<3|4, 3<<6|7<<3|byte(x86R11&7)) // vpgatherqq ymm, [r11 + 8·ymm15], ymm3
		return nil
	}
	if kind != "fill" {
		if err := load(0, src1, strides[0]); err != nil {
			return err
		}
	}
	if usesY {
		if err := load(1, src2, strides[1]); err != nil {
			return err
		}
	}
	result := 0
	switch kind {
	case "fill":
		result = 2
	case "copy":
	default:
		var err error
		if result, err = e.avxSteps(steps, args); err != nil {
			return err
		}
	}
	if red == "" {
		mem(0x7f, result, dst)
	} else {
		vop(lane[red], true, 5, 5, result) // ymm5 ⊕= result
	}
	e.rm(true, []byte{0x85}, x86R10, xreg(x86R10)) // test r10, r10
	back := len(e.code)
	e.emit(0x0f, 0x85, 0, 0, 0, 0) // jnz loop
	putRel32(e.code[back+2:], loop-(back+6))
	putRel32(e.code[jz+2:], len(e.code)-(jz+6))
	if red != "" {
		// Fold the upper 128 bits onto the lower, then the two lanes left.
		e.vex(3, false, 5, 0, 6, 0, true, 1)
		e.emit(0x39, 0xc0|5<<3|6, 1) // vextracti128 xmm6, ymm5, 1
		vop(lane[red], false, 5, 5, 6)
		e.vex(1, false, 6, 0, 5, 0, false, 1)
		e.emit(0x70, 0xc0|6<<3|5, 0x4e) // vpshufd xmm6, xmm5, 0x4e: swap halves
		vop(lane[red], false, 5, 5, 6)
	}
	e.emit(0xc5, 0xf8, 0x77) // vzeroupper
	if red != "" {
		out, err := e.operand(inst.Dst)
		if err != nil {
			return err
		}
		e.xmmStore(out, 5)
	}
	return nil
}

func putRel32(b []byte, rel int) {
	b[0], b[1], b[2], b[3] = byte(rel), byte(rel>>8), byte(rel>>16), byte(rel>>24)
}
