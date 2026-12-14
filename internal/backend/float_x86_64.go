package backend

// x86-64 binary64 operations (SSE2). Values of the floating-point class
// live in XMM registers (x86XMM operands) and are used in place, memory
// operands are read by the instruction itself; values in general
// registers or constants pass through the scratch XMM14/XMM15, with
// R10/R11 the usual integer scratch.

const (
	x86XMM0  = 16 // color of xmm0 (xmm n is color x86XMM0+n)
	x86XMM14 = 14
	x86XMM15 = 15
)

// xmmLoad moves the 64-bit operand op into xmm: movapd from another XMM
// register, movq from a general register or memory.
func (e *x86Encoder) xmmLoad(xmm int, op x86Operand) {
	switch op.kind {
	case x86XMM:
		if op.reg != xmm {
			e.emit(0x66)
			e.rm(false, []byte{0x0f, 0x28}, xmm, xreg(op.reg)) // movapd xmm, xmm
		}
		return
	case x86Imm:
		e.loadImm(x86R10, op.imm)
		op = xreg(x86R10)
	}
	e.emit(0x66)
	e.rm(true, []byte{0x0f, 0x6e}, xmm, op) // movq xmm, r/m64
}

// xmmStore moves the low 64 bits of xmm into dst (movq r/m64, xmm), or
// copies it to dst's XMM register.
func (e *x86Encoder) xmmStore(dst x86Operand, xmm int) {
	switch dst.kind {
	case x86None:
		return
	case x86XMM:
		e.xmmLoad(dst.reg, x86Operand{kind: x86XMM, reg: xmm})
		return
	}
	e.emit(0x66)
	e.rm(true, []byte{0x0f, 0x7e}, xmm, dst)
}

// xmmSource returns an r/m operand an SSE instruction can read op from:
// an XMM register or memory as they are, anything else through scratch.
func (e *x86Encoder) xmmSource(op x86Operand, scratch int) x86Operand {
	switch op.kind {
	case x86XMM:
		return xreg(op.reg)
	case x86Mem:
		return op
	}
	e.xmmLoad(scratch, op)
	return xreg(scratch)
}

// sse emits a scalar-double instruction `prefix 0F op xmm, xmm/m64`.
func (e *x86Encoder) sse(prefix, op byte, reg int, rm x86Operand) {
	e.emit(prefix)
	e.rm(false, []byte{0x0f, op}, reg, rm)
}

// xmmOut is the register a binary64 result is computed in: dst's own XMM
// register, else XMM15 (stored by xmmStore).
func xmmOut(dst x86Operand) int {
	if dst.kind == x86XMM {
		return dst.reg
	}
	return x86XMM15
}

func (e *x86Encoder) float(inst *Inst, dst, a, b x86Operand) {
	switch inst.Op {
	case OpFAdd, OpFSub, OpFMul, OpFDiv:
		op := map[Opcode]byte{OpFAdd: 0x58, OpFSub: 0x5c, OpFMul: 0x59, OpFDiv: 0x5e}[inst.Op]
		out := xmmOut(dst)
		if b.kind == x86XMM && b.reg == out && !(a.kind == x86XMM && a.reg == out) {
			if inst.Op == OpFAdd || inst.Op == OpFMul {
				a, b = b, a // out op= a
			} else {
				out = x86XMM15 // b would be overwritten first
			}
		}
		e.xmmLoad(out, a)
		e.sse(0xf2, op, out, e.xmmSource(b, x86XMM14))
		e.xmmStore(dst, out)
	case OpFSqrt:
		out := xmmOut(dst)
		e.sse(0xf2, 0x51, out, e.xmmSource(a, x86XMM14))
		e.xmmStore(dst, out)
	case OpFEq, OpFNe, OpFLt, OpFLe:
		// cmpsd yields an all-ones or all-zeros mask with IEEE unordered
		// semantics: eq, lt and le are false on NaN, neq is true.
		pred := map[Opcode]byte{OpFEq: 0, OpFLt: 1, OpFLe: 2, OpFNe: 4}[inst.Op]
		e.xmmLoad(x86XMM15, a)
		e.sse(0xf2, 0xc2, x86XMM15, e.xmmSource(b, x86XMM14))
		e.emit(pred)
		e.emit(0x66)
		e.rm(true, []byte{0x0f, 0x7e}, x86XMM15, xreg(x86R10))
		e.alu(aluAnd, xreg(x86R10), ximm(1))
		e.move(dst, xreg(x86R10))
	case OpIntToFloat:
		src := a
		if src.kind == x86Imm || src.kind == x86XMM {
			src = xreg(e.inReg(src, x86R10))
		}
		out := xmmOut(dst)
		e.emit(0x66)
		e.rm(false, []byte{0x0f, 0x57}, out, xreg(out)) // xorpd out, out: no false dependency
		e.emit(0xf2)
		e.rm(true, []byte{0x0f, 0x2a}, out, src) // cvtsi2sd out, r/m64
		e.xmmStore(dst, out)
	case OpFloatToInt:
		e.floatToInt(dst, a)
	}
}

// floatToInt truncates with saturation and NaN → 0. cvttsd2si returns the
// "integer indefinite" MinInt for NaN and out-of-range inputs; only then is
// the input inspected.
func (e *x86Encoder) floatToInt(dst, a x86Operand) {
	x := x86XMM15
	if a.kind == x86XMM {
		x = a.reg
	} else {
		e.xmmLoad(x, a)
	}
	e.emit(0xf2)
	e.rm(true, []byte{0x0f, 0x2c}, x86R10, xreg(x)) // cvttsd2si r10, x
	e.loadImm(x86R11, 1<<63)
	e.alu(aluCmp, xreg(x86R10), xreg(x86R11))
	jne := len(e.code)
	e.emit(0x75, 0) // jne done
	e.emit(0x66)
	e.rm(false, []byte{0x0f, 0x2e}, x, xreg(x)) // ucomisd x, x
	jp := len(e.code)
	e.emit(0x7a, 0) // jp nan
	e.emit(0x66)
	e.rm(false, []byte{0x0f, 0x57}, x86XMM14, xreg(x86XMM14)) // xorpd xmm14, xmm14
	e.emit(0x66)
	e.rm(false, []byte{0x0f, 0x2e}, x, xreg(x86XMM14)) // ucomisd x, xmm14
	jbe := len(e.code)
	e.emit(0x76, 0)                           // jbe done: negative overflow keeps MinInt
	e.rm(true, []byte{0xff}, 1, xreg(x86R10)) // dec r10: MinInt − 1 = MaxInt
	jmp := len(e.code)
	e.emit(0xeb, 0) // jmp done
	nan := len(e.code)
	e.rm(false, []byte{0x31}, x86R10, xreg(x86R10)) // xor r10d, r10d
	done := len(e.code)
	e.code[jne+1] = byte(done - (jne + 2))
	e.code[jp+1] = byte(nan - (jp + 2))
	e.code[jbe+1] = byte(done - (jbe + 2))
	e.code[jmp+1] = byte(done - (jmp + 2))
	e.move(dst, xreg(x86R10))
}
