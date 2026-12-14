package backend

// RISC-V binary64 operations (D extension). Values of the floating-point
// class live in F registers (riscvFPOperand) and are used in place;
// operands in integer registers, spill slots or constants are moved into
// the scratch ft0/ft1 first (fmv.d.x, fld), and results meant for an
// integer register or slot leave through ft0. Every operation names its
// rounding mode instead of relying on fcsr.

const (
	riscvF0        = 32 // color of F register f0 (fn is color riscvF0+n)
	riscvFT0       = 0
	riscvFT1       = 1
	riscvOpFP      = 0x53
	riscvOpLoadFP  = 0x07
	riscvOpStoreFP = 0x27
	riscvRoundRNE  = 0 // round to nearest, ties to even
	riscvRoundRTZ  = 1 // round toward zero
)

func riscvFPType(funct7, rs2, rs1, rm, rd uint32) uint32 {
	return riscvRType(funct7, rs2, rs1, rm, rd, riscvOpFP)
}

// fpIn returns an F register holding op, loading it into f when it is not
// already in one; integer scratch is scratch.
func (e *riscvEncoder) fpIn(op riscvOperand, f, scratch int) (int, error) {
	switch op.kind {
	case riscvFPOperand:
		return op.reg, nil
	case riscvSlotOperand:
		disp, err := e.stackDisp(op.slot)
		if err != nil {
			return 0, err
		}
		if riscvFitsImm12(disp) {
			e.emitWord(riscvIType(uint32(disp), riscvSP, riscvF3D, uint32(f), riscvOpLoadFP)) // fld
			return f, nil
		}
	}
	r, err := e.operandReg(op, scratch)
	if err != nil {
		return 0, err
	}
	e.emitWord(riscvFPType(0x79, 0, uint32(r), 0, uint32(f))) // fmv.d.x
	return f, nil
}

// fpOut is the F register a binary64 result is computed in.
func fpOutRiscv(dst riscvOperand) int {
	if dst.kind == riscvFPOperand {
		return dst.reg
	}
	return riscvFT0
}

// fpStore moves F register f into dst unless it is already there.
func (e *riscvEncoder) fpStore(dst riscvOperand, f int) error {
	return e.move(dst, riscvOperand{kind: riscvFPOperand, reg: f})
}

func (e *riscvEncoder) float(inst Inst) error {
	if inst.Dst.Kind == NoValue {
		return nil
	}
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	a, err := riscvOperandOf(inst.A)
	if err != nil {
		return err
	}
	var b riscvOperand
	if !isUnaryFloatOp(inst.Op) && inst.Op != OpIntToFloat {
		if b, err = riscvOperandOf(inst.B); err != nil {
			return err
		}
	}
	switch inst.Op {
	case OpFAdd, OpFSub, OpFMul, OpFDiv:
		funct7 := map[Opcode]uint32{OpFAdd: 0x01, OpFSub: 0x05, OpFMul: 0x09, OpFDiv: 0x0d}[inst.Op]
		fa, err := e.fpIn(a, riscvFT0, riscvT0)
		if err != nil {
			return err
		}
		fb, err := e.fpIn(b, riscvFT1, riscvT1)
		if err != nil {
			return err
		}
		out := fpOutRiscv(dst)
		e.emitWord(riscvFPType(funct7, uint32(fb), uint32(fa), riscvRoundRNE, uint32(out)))
		return e.fpStore(dst, out)
	case OpFSqrt:
		fa, err := e.fpIn(a, riscvFT0, riscvT0)
		if err != nil {
			return err
		}
		out := fpOutRiscv(dst)
		e.emitWord(riscvFPType(0x2d, 0, uint32(fa), riscvRoundRNE, uint32(out)))
		return e.fpStore(dst, out)
	case OpFEq, OpFNe, OpFLt, OpFLe:
		// feq/flt/fle are false on unordered operands; fne is feq inverted.
		funct3 := map[Opcode]uint32{OpFEq: 2, OpFNe: 2, OpFLt: 1, OpFLe: 0}[inst.Op]
		fa, err := e.fpIn(a, riscvFT0, riscvT0)
		if err != nil {
			return err
		}
		fb, err := e.fpIn(b, riscvFT1, riscvT1)
		if err != nil {
			return err
		}
		rd := riscvT0
		if dst.kind == riscvRegOperand {
			rd = dst.reg
		}
		e.emitWord(riscvFPType(0x51, uint32(fb), uint32(fa), funct3, uint32(rd)))
		if inst.Op == OpFNe {
			e.emitWord(riscvIType(1, uint32(rd), riscvF3XOR, uint32(rd), riscvOpOpImm))
		}
		return e.store(dst, rd, riscvT1)
	case OpIntToFloat:
		r, err := e.operandReg(a, riscvT0)
		if err != nil {
			return err
		}
		out := fpOutRiscv(dst)
		e.emitWord(riscvFPType(0x69, 2, uint32(r), riscvRoundRNE, uint32(out))) // fcvt.d.l
		return e.fpStore(dst, out)
	case OpFloatToInt:
		// fcvt.l.d saturates but turns NaN into MaxInt; feq x, x is 0 only
		// for NaN, and masking with its negation makes that 0.
		fa, err := e.fpIn(a, riscvFT0, riscvT0)
		if err != nil {
			return err
		}
		e.emitWord(riscvFPType(0x61, 2, uint32(fa), riscvRoundRTZ, riscvT0))                   // fcvt.l.d t0, fa, rtz
		e.emitWord(riscvFPType(0x51, uint32(fa), uint32(fa), 2, riscvT1))                      // feq.d t1, fa, fa
		e.emitWord(riscvRType(riscvF7SUB, riscvT1, riscvZero, riscvF3ADD, riscvT1, riscvOpOP)) // neg t1
		rd := riscvT0
		if dst.kind == riscvRegOperand {
			rd = dst.reg
		}
		e.emitWord(riscvRType(0, riscvT1, riscvT0, riscvF3AND, uint32(rd), riscvOpOP)) // and rd, t0, t1
		return e.store(dst, rd, riscvT1)
	}
	return nil
}
