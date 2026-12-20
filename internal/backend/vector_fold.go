package backend

import "fmt"

// Lane programs and ordered binary64 folds on x86-64 (SSE2 and AVX2).

// sseLane is the SSE2 instruction (66 0F op /r) of each two-operand lane
// operation: integer lanes (paddq…pxor) and binary64 lanes (addpd…divpd).
var sseLane = map[string]byte{"add": 0xd4, "sub": 0xfb, "and": 0xdb, "or": 0xeb, "xor": 0xef,
	"fadd": 0x58, "fsub": 0x5c, "fmul": 0x59, "fdiv": 0x5e}

// vop emits the VEX form of a 66 0F op /r vector instruction: reg = vvvv
// op rm, on ymm registers when l is set.
func (e *x86Encoder) vop(op byte, l bool, reg, vvvv, rm int) {
	e.vex(1, false, reg, 0, rm, vvvv, l, 1)
	e.emit(op, 0xc0|byte(reg&7)<<3|byte(rm&7))
}

// sseOp emits the SSE2 instruction 66 0F op /r over XMM registers reg
// and rm (a REX prefix for XMM8–XMM15).
func (e *x86Encoder) sseOp(op byte, reg, rm int) {
	e.emit(0x66)
	e.rm(false, []byte{0x0f, op}, reg, xreg(rm))
}

// laneRegs names the vector registers of a lane program's operands: x,
// y and c in registers 0, 1 and 2, and each invariant cN in args[N−1]
// (vectorArgs).
func laneRegs(args []int) map[string]int {
	reg := map[string]int{"x": 0, "y": 1, "c": 2}
	for i, r := range args {
		reg[vectorArgName(i)] = r
	}
	return reg
}

// vectorArgs broadcasts the invariants of a vector instruction (Args) to
// every lane of XMM8–XMM15 (ymm with AVX2) before the loop sets up
// anything else: one already in XMM8–XMM13 in place (the vector
// instruction clobbers them; its low lane, the scalar, is unchanged), the
// others into the registers left, none holding one of the instruction's
// other operands (a binary64 c or fold accumulator). At most seven
// invariants (vectorInvariants) and two such operands fit the eight.
// It returns the register of each.
func (e *x86Encoder) vectorArgs(args []Value, others ...x86Operand) ([]int, error) {
	regs := make([]int, len(args))
	ops := make([]x86Operand, len(args))
	taken := 0 // bit r−8 for XMMr
	for _, op := range others {
		if op.kind == x86XMM && op.reg >= 8 {
			taken |= 1 << (op.reg - 8)
		}
	}
	for i, a := range args {
		op, err := e.operand(a)
		if err != nil {
			return nil, err
		}
		ops[i], regs[i] = op, -1
		if op.kind == x86XMM && op.reg >= 8 && taken&(1<<(op.reg-8)) == 0 {
			regs[i] = op.reg
			taken |= 1 << (op.reg - 8)
		}
	}
	next := 8
	for i := range regs {
		if regs[i] >= 0 {
			continue
		}
		for taken&(1<<(next-8)) != 0 {
			next++
		}
		if next > 15 {
			return nil, fmt.Errorf("vector: %d invariants exceed XMM8–XMM15", len(args))
		}
		regs[i] = next
		taken |= 1 << (next - 8)
	}
	for i, op := range ops {
		r := regs[i]
		if op.kind != x86XMM || op.reg != r {
			e.xmmLoad(r, op)
		}
		if e.cpu.Has(FeatureAVX2) {
			e.vex(2, false, r, 0, r, 0, true, 1)
			e.emit(0x59, 0xc0|byte(r&7)<<3|byte(r&7)) // vpbroadcastq ymm_r, xmm_r
		} else {
			e.sseOp(0x6c, r, r) // punpcklqdq xmm_r, xmm_r
		}
	}
	return regs, nil
}

// sseSteps emits a lane program with SSE2 over XMM0 (x), XMM1 (y), XMM2
// (c) and the invariants' registers args, alternating XMM3 and XMM4 for
// results (XMM6 and XMM7 are a multiply's scratch), and returns the
// register holding the program's value: XMM0, the loaded x, when it has
// no steps.
func (e *x86Encoder) sseSteps(steps []vectorStep, args []int) (int, error) {
	reg := laneRegs(args)
	result, tmp := 0, 3
	for _, st := range steps {
		e.sseOp(0x6f, tmp, reg[st.a]) // movdqa tmp, a
		switch st.op.name {
		case "shl":
			e.emit(0x66, 0x0f, 0x73, 0xf0|byte(tmp), byte(st.op.shift)) // psllq tmp, imm
		case "fsqrt":
			e.emit(0x66, 0x0f, 0x51, 0xc0|byte(tmp)<<3|byte(tmp)) // sqrtpd tmp, tmp
		case "mul":
			// a·b mod 2^64 = lo·lo + ((hi(a)·lo(b) + hi(b)·lo(a)) << 32),
			// each partial product by pmuludq, in XMM6/XMM7.
			a, b := reg[st.a], reg[st.b]
			e.sseOp(0x6f, 6, a)                  // movdqa xmm6, a
			e.emit(0x66, 0x0f, 0x73, 0xd0|6, 32) // psrlq xmm6, 32
			e.sseOp(0xf4, 6, b)                  // pmuludq xmm6, b
			e.sseOp(0x6f, 7, b)                  // movdqa xmm7, b
			e.emit(0x66, 0x0f, 0x73, 0xd0|7, 32) // psrlq xmm7, 32
			e.sseOp(0xf4, 7, a)                  // pmuludq xmm7, a
			e.sseOp(0xd4, 6, 7)                  // paddq xmm6, xmm7
			e.emit(0x66, 0x0f, 0x73, 0xf0|6, 32) // psllq xmm6, 32
			e.sseOp(0xf4, tmp, b)                // pmuludq tmp, b (tmp = a)
			e.sseOp(0xd4, tmp, 6)                // paddq tmp, xmm6
		default:
			opc, ok := sseLane[st.op.name]
			if !ok {
				return 0, fmt.Errorf("no SSE2 lane operation %s", st.op.name)
			}
			e.sseOp(opc, tmp, reg[st.b])
		}
		reg["t0"] = tmp
		result = tmp
		tmp = 7 - tmp // alternate XMM3 / XMM4
	}
	return result, nil
}

// avxSteps is sseSteps with the three-operand AVX2 forms on ymm
// registers, four lanes at a time.
func (e *x86Encoder) avxSteps(steps []vectorStep, args []int) (int, error) {
	reg := laneRegs(args)
	result, tmp := 0, 3
	for _, st := range steps {
		switch st.op.name {
		case "shl":
			e.vex(1, false, 6, 0, reg[st.a], tmp, true, 1)
			e.emit(0x73, 0xc0|6<<3|byte(reg[st.a]&7), byte(st.op.shift)) // vpsllq tmp, a, imm
		case "fsqrt":
			e.vop(0x51, true, tmp, 0, reg[st.a]) // vsqrtpd tmp, a
		case "mul":
			// As the SSE2 sequence, in ymm6/ymm7.
			a, b := reg[st.a], reg[st.b]
			shift := func(ext byte, dst, src int) { // vpsrlq (/2) or vpsllq (/6) dst, src, 32
				e.vex(1, false, int(ext), 0, src, dst, true, 1)
				e.emit(0x73, 0xc0|ext<<3|byte(src&7), 32)
			}
			shift(2, 6, a)
			e.vop(0xf4, true, 6, 6, b) // vpmuludq ymm6, ymm6, b
			shift(2, 7, b)
			e.vop(0xf4, true, 7, 7, a) // vpmuludq ymm7, ymm7, a
			e.vop(0xd4, true, 6, 6, 7) // vpaddq ymm6, ymm6, ymm7
			shift(6, 6, 6)
			e.vop(0xf4, true, tmp, a, b)   // vpmuludq tmp, a, b
			e.vop(0xd4, true, tmp, tmp, 6) // vpaddq tmp, tmp, ymm6
		default:
			op, ok := sseLane[st.op.name]
			if !ok {
				return 0, fmt.Errorf("no AVX2 lane operation %s", st.op.name)
			}
			e.vop(op, true, tmp, reg[st.a], reg[st.b])
		}
		reg["t0"] = tmp
		result = tmp
		tmp = 7 - tmp // alternate ymm3 / ymm4
	}
	return result, nil
}

// vectorFold encodes an ordered binary64 fold (fold-fadd, fold-fsub,
// fold-fmul): XMM5 starts at the initial accumulator (operand A), R10
// counts the element index up from 0 to the count, and each iteration
// loads two lanes (four with AVX2) from [x + 8·R10] (and y), computes the
// lane program as a map does, then folds the lanes into XMM5 one at a
// time in element order with the scalar operation (addsd, subsd, mulsd;
// their VEX forms with AVX2, followed by vzeroupper). The result is
// exactly the scalar loop's accumulator after those elements.
func (e *x86Encoder) vectorFold(inst *Inst, name string, steps []vectorStep, args []int, init, src1, src2, count x86Operand, usesC, usesY bool) error {
	avx := e.cpu.Has(FeatureAVX2)
	lanes := uint64(2)
	if avx {
		lanes = 4
	}
	scalar, ok := map[string]byte{"fadd": 0x58, "fsub": 0x5c, "fmul": 0x59}[name]
	if !ok {
		return fmt.Errorf("no x86-64 fold %s", name)
	}
	e.xmmLoad(5, init)
	if usesC {
		c := e.inReg(src2, x86R11)
		if avx {
			e.vex(1, true, 2, 0, c, 0, false, 1)
			e.emit(0x6e, 0xc0|2<<3|byte(c&7)) // vmovq xmm2, c
			e.vex(2, false, 2, 0, 2, 0, true, 1)
			e.emit(0x59, 0xc0|2<<3|2) // vpbroadcastq ymm2, xmm2
		} else {
			e.emit(0x66, rexByte(true, 2, 0, c), 0x0f, 0x6e, 0xc0|2<<3|byte(c&7)) // movq xmm2, c
			e.emit(0x66, 0x0f, 0x6c, 0xd2)                                        // punpcklqdq xmm2, xmm2
		}
	}
	e.rm(true, []byte{0x31}, x86R10, xreg(x86R10)) // xor r10, r10
	e.alu(aluCmp, xreg(x86R10), count)
	skip := len(e.code)
	e.emit(0x0f, 0x83, 0, 0, 0, 0) // jae done
	loop := len(e.code)
	// movdqu xmm, [base + 8·r10] (vmovdqu ymm with AVX2).
	load := func(xmm int, base x86Operand) {
		b := e.inReg(base, x86R11)
		if avx {
			e.vex(1, false, xmm, x86R10, b, 0, true, 2)
			e.emit(0x6f)
		} else {
			rex := byte(0x42) // X: R10 as the index
			if b >= 8 {
				rex |= 1
			}
			e.emit(0xf3, rex, 0x0f, 0x6f)
		}
		if b&7 == 5 { // RBP/R13 base: an explicit zero displacement
			e.emit(0x44|byte(xmm)<<3, 0xd0|byte(b&7), 0)
		} else {
			e.emit(0x04|byte(xmm)<<3, 0xd0|byte(b&7))
		}
	}
	load(0, src1)
	if usesY {
		load(1, src2)
	}
	var r int
	var err error
	if avx {
		r, err = e.avxSteps(steps, args)
	} else {
		r, err = e.sseSteps(steps, args)
	}
	if err != nil {
		return err
	}
	// xmm5 = xmm5 ⊖ the low lane of xmm.
	combine := func(xmm int) {
		if avx {
			e.vex(1, false, 5, 0, xmm, 5, false, 3)
			e.emit(scalar, 0xc0|5<<3|byte(xmm))
		} else {
			e.sse(0xf2, scalar, 5, xreg(xmm))
		}
	}
	// The low lane of dst is the high lane of src.
	high := func(dst, src int) {
		if avx {
			e.vex(1, false, dst, 0, src, src, false, 1)
			e.emit(0x15, 0xc0|byte(dst)<<3|byte(src)) // vunpckhpd dst, src, src
		} else {
			e.emit(0x66, 0x0f, 0x70, 0xc0|byte(dst)<<3|byte(src), 0xee) // pshufd dst, src, 0xee
		}
	}
	combine(r)
	high(6, r)
	combine(6)
	if avx {
		e.vex(3, false, r, 0, 6, 0, true, 1)
		e.emit(0x19, 0xc0|byte(r)<<3|6, 1) // vextractf128 xmm6, ymm_r, 1
		combine(6)
		high(7, 6)
		combine(7)
	}
	e.alu(aluAdd, xreg(x86R10), ximm(lanes))
	e.alu(aluCmp, xreg(x86R10), count)
	back := len(e.code)
	e.emit(0x0f, 0x82, 0, 0, 0, 0) // jb loop
	putRel32(e.code[back+2:], loop-(back+6))
	putRel32(e.code[skip+2:], len(e.code)-(skip+6))
	if avx {
		e.emit(0xc5, 0xf8, 0x77) // vzeroupper
	}
	out, err := e.operand(inst.Dst)
	if err != nil {
		return err
	}
	e.xmmStore(out, 5)
	return nil
}

// neonLane is the NEON instruction (Vd.2D = Vn.2D op Vm.2D, before the
// register fields) of each two-operand lane operation.
var neonLane = map[string]uint32{"add": 0x4ee08400, "sub": 0x6ee08400, "and": 0x4e201c00, "or": 0x4ea01c00, "xor": 0x6e201c00,
	"fadd": 0x4e60d400, "fsub": 0x4ee0d400, "fmul": 0x6e60dc00, "fdiv": 0x6e60fc00}

// neonSteps emits a lane program with NEON over v0 (x), v1 (y), v2 (c)
// and v18… (c1…), alternating v3 and v4 for results (neonMul64 uses v7,
// v16 and v17), and returns the register holding the program's value:
// v0, the loaded x, when it has no steps.
func (e *armEncoder) neonSteps(steps []vectorStep) (int, error) {
	vreg := map[string]uint32{"x": 0, "y": 1, "c": 2}
	for i := range maxVectorArgs {
		vreg[vectorArgName(i)] = uint32(armVectorArg + i)
	}
	result, out := 0, uint32(3)
	for _, st := range steps {
		a, b := vreg[st.a], vreg[st.b]
		switch st.op.name {
		case "shl":
			e.emitWord(0x4f005400 | uint32(64+st.op.shift)<<16 | a<<5 | out)
		case "sar":
			e.emitWord(0x4f000400 | uint32(128-st.op.shift)<<16 | a<<5 | out)
		case "fsqrt":
			e.emitWord(0x6ee1f800 | a<<5 | out) // fsqrt out.2d, a.2d
		case "mul":
			for _, w := range neonMul64(a, b, out) {
				e.emitWord(w)
			}
		default:
			op, ok := neonLane[st.op.name]
			if !ok {
				return 0, fmt.Errorf("no NEON lane operation %s", st.op.name)
			}
			e.emitWord(op | b<<16 | a<<5 | out)
		}
		vreg["t0"] = out
		result = int(out)
		out = 7 - out // alternate v3 / v4
	}
	return result, nil
}

// neonFold encodes an ordered binary64 fold after vector has moved the
// initial accumulator to x10, the sources to x11 and x12 and 8·count to
// x9: d5 starts at the accumulator, x16 keeps 8·count, and each
// iteration loads two lanes at the forward offset x17 = x16 − x9 (x9
// counting the bytes left down to 0), computes the lane program and
// folds lane 0, then lane 1 (mov d6, v.d[1]), into d5 with the scalar
// fadd, fsub or fmul.
func (e *armEncoder) neonFold(inst Inst, name string, steps []vectorStep, usesC, usesY bool) error {
	scalar, ok := map[string]uint32{"fadd": 0x1e602800, "fsub": 0x1e603800, "fmul": 0x1e600800}[name]
	if !ok {
		return fmt.Errorf("no NEON fold %s", name)
	}
	e.emitWord(0x9e670000 | 10<<5 | 5) // fmov d5, x10
	e.emitWord(0xaa0903f0)             // mov x16, x9
	done, loop := e.newLocalLabel(), e.newLocalLabel()
	e.emitCBZ(9, done, true)
	if usesC {
		e.emitWord(0x4e080c00 | 12<<5 | 2) // dup v2.2d, x12
	}
	e.labels[loop] = len(e.code)
	e.emitWord(0xcb000000 | 9<<16 | 16<<5 | 17) // sub x17, x16, x9
	e.emitWord(0x3ce06800 | 17<<16 | 11<<5 | 0) // ldr q0, [x11, x17]
	if usesY {
		e.emitWord(0x3ce06800 | 17<<16 | 12<<5 | 1) // ldr q1, [x12, x17]
	}
	r, err := e.neonSteps(steps)
	if err != nil {
		return err
	}
	e.emitWord(scalar | uint32(r)<<16 | 5<<5 | 5) // d5 = d5 ⊖ lane 0
	e.emitWord(0x5e180400 | uint32(r)<<5 | 6)     // mov d6, v_r.d[1]
	e.emitWord(scalar | 6<<16 | 5<<5 | 5)         // d5 = d5 ⊖ lane 1
	e.emitWord(0xd1000000 | 16<<10 | 9<<5 | 9)    // sub x9, x9, #16
	e.emitCBNZ(9, loop, true)
	e.labels[done] = len(e.code)
	e.emitWord(0x9e6600b0) // fmov x16, d5
	dst, err := armOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	return e.copy(dst, armRegOperand(armX16))
}
