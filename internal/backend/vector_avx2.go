package backend

import "fmt"

// vectorAVX2 encodes OpVector with AVX2 on 256-bit ymm registers, four
// 64-bit lanes per iteration (the vectorizer made the count a multiple of
// four): r10 runs from count·8 down to 0 in steps of 32 bytes, ymm0/ymm1
// hold the loaded x and y, ymm2 the broadcast c, ymm3/ymm4 temporaries and
// ymm5 a reduction's accumulator. The three-operand VEX forms need no
// copies. vzeroupper ends the loop, so the legacy SSE code around it runs
// without AVX state transitions.
func (e *x86Encoder) vectorAVX2(inst *Inst, kind string, steps []vectorStep, dst, src1, src2, count x86Operand, usesC, usesY bool) error {
	// vp<op> ymm/xmm reg, vvvv, rm (map 0F, 66).
	vop := func(op byte, l bool, reg, vvvv, rm int) {
		e.vex(1, false, reg, 0, rm, vvvv, l, 1)
		e.emit(op, 0xc0|byte(reg&7)<<3|byte(rm&7))
	}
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
	if kind != "fill" {
		mem(0x6f, 0, src1)
	}
	if usesY {
		mem(0x6f, 1, src2)
	}
	result := 0
	switch kind {
	case "fill":
		result = 2
	case "copy":
	default:
		reg := map[string]int{"x": 0, "y": 1, "c": 2}
		tmp := 3
		for _, st := range steps {
			switch st.op.name {
			case "shl":
				e.vex(1, false, 6, 0, reg[st.a], tmp, true, 1)
				e.emit(0x73, 0xc0|6<<3|byte(reg[st.a]), byte(st.op.shift)) // vpsllq tmp, a, imm
			case "mul":
				// As the SSE2 sequence, in ymm6/ymm7.
				a, b := reg[st.a], reg[st.b]
				shift := func(ext byte, dst, src int) { // vpsrlq (/2) or vpsllq (/6) dst, src, 32
					e.vex(1, false, int(ext), 0, src, dst, true, 1)
					e.emit(0x73, 0xc0|ext<<3|byte(src&7), 32)
				}
				shift(2, 6, a)
				vop(0xf4, true, 6, 6, b) // vpmuludq ymm6, ymm6, b
				shift(2, 7, b)
				vop(0xf4, true, 7, 7, a) // vpmuludq ymm7, ymm7, a
				vop(0xd4, true, 6, 6, 7) // vpaddq ymm6, ymm6, ymm7
				shift(6, 6, 6)
				vop(0xf4, true, tmp, a, b)   // vpmuludq tmp, a, b
				vop(0xd4, true, tmp, tmp, 6) // vpaddq tmp, tmp, ymm6
			default:
				op, ok := lane[st.op.name]
				if !ok {
					return fmt.Errorf("no AVX2 lane operation %s", st.op.name)
				}
				vop(op, true, tmp, reg[st.a], reg[st.b])
			}
			reg["t0"] = tmp
			result = tmp
			tmp = 7 - tmp // alternate ymm3 / ymm4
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
