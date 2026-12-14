package backend

// AArch64 binary64 operations. Values of the floating-point class live in
// d registers (armFP operands) and are used in place; operands in general
// registers, spill slots or constants are moved into the scratch d16/d17
// first (fmov from x16/x17, ldr d), and results meant for a general
// register or slot leave through d16.

const (
	armD16 = 16
	armD17 = 17
)

// fpIn returns a d register holding op, loading it into d when it is not
// already in one.
func (e *armEncoder) fpIn(op armOperand, d int) (int, error) {
	switch op.kind {
	case armFP:
		return op.reg, nil
	case armSlot:
		off, err := e.slotOffset(op.slot)
		if err != nil {
			return 0, err
		}
		e.emitWord(0xfd400000 | uint32(off/8)<<10 | armSP<<5 | uint32(d)) // ldr d, [sp, #off]
		return d, nil
	}
	r, err := e.intoReg(op, armX16)
	if err != nil {
		return 0, err
	}
	e.emitWord(0x9e670000 | uint32(r)<<5 | uint32(d)) // fmov d, x
	return d, nil
}

// fpOut is the d register a binary64 result is computed in: dst's own
// for an FP-class destination, else d16 (finished by fpStore).
func fpOut(dst armOperand) int {
	if dst.kind == armFP {
		return dst.reg
	}
	return armD16
}

// fpStore moves the double register d into dst unless it is already there.
func (e *armEncoder) fpStore(dst armOperand, d int) error {
	if dst.kind == armNone {
		return nil
	}
	return e.copy(dst, armOperand{kind: armFP, reg: d})
}

func (e *armEncoder) float(inst Inst, dst, a, b armOperand) error {
	switch inst.Op {
	case OpFAdd, OpFSub, OpFMul, OpFDiv:
		base := map[Opcode]uint32{OpFAdd: 0x1e602800, OpFSub: 0x1e603800, OpFMul: 0x1e600800, OpFDiv: 0x1e601800}[inst.Op]
		da, err := e.fpIn(a, armD16)
		if err != nil {
			return err
		}
		db, err := e.fpIn(b, armD17)
		if err != nil {
			return err
		}
		out := fpOut(dst)
		e.emitWord(base | uint32(db)<<16 | uint32(da)<<5 | uint32(out))
		return e.fpStore(dst, out)
	case OpFSqrt:
		da, err := e.fpIn(a, armD16)
		if err != nil {
			return err
		}
		out := fpOut(dst)
		e.emitWord(0x1e61c000 | uint32(da)<<5 | uint32(out)) // fsqrt
		return e.fpStore(dst, out)
	case OpFEq, OpFNe, OpFLt, OpFLe:
		// After fcmp an unordered result sets C and V: EQ, MI (less) and
		// LS (less or equal) are false and NE true, as IEEE requires.
		cond := map[Opcode]uint32{OpFEq: 0x0, OpFNe: 0x1, OpFLt: 0x4, OpFLe: 0x9}[inst.Op]
		da, err := e.fpIn(a, armD16)
		if err != nil {
			return err
		}
		db, err := e.fpIn(b, armD17)
		if err != nil {
			return err
		}
		e.emitWord(0x1e602000 | uint32(db)<<16 | uint32(da)<<5) // fcmp
		rd, err := e.destination(dst)
		if err != nil {
			return err
		}
		e.emitCSet(rd, cond)
		return e.finish(dst, rd)
	case OpIntToFloat:
		r, err := e.intoReg(a, armX16)
		if err != nil {
			return err
		}
		out := fpOut(dst)
		e.emitWord(0x9e620000 | uint32(r)<<5 | uint32(out)) // scvtf d, x
		return e.fpStore(dst, out)
	case OpFloatToInt:
		// fcvtzs truncates and saturates, and gives 0 for NaN.
		da, err := e.fpIn(a, armD16)
		if err != nil {
			return err
		}
		rd, err := e.destination(dst)
		if err != nil {
			return err
		}
		e.emitWord(0x9e780000 | uint32(da)<<5 | uint32(rd)) // fcvtzs x, d
		return e.finish(dst, rd)
	}
	return nil
}
