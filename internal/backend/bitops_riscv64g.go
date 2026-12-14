package backend

// RISC-V encodings selected by the target CPU's bit-manipulation and
// conditional extensions: Zbb (cpop, clz, ctz, andn), Zba (sh3add) and
// Zicond (czero.eqz, czero.nez).

const (
	riscvF7Zbb    = 0x20 // andn: funct7 of the Zbb logical-with-negate group
	riscvF7Zba    = 0x10 // sh1add/sh2add/sh3add
	riscvF3Sh3Add = 0x6
	riscvF3AndN   = 0x7
	riscvF7Zicond = 0x07
	riscvF3CzEqz  = 0x5
	riscvF3CzNez  = 0x7
)

// bitCount encodes OpPopcnt, OpClz and OpCtz with Zbb (expandBitCounts
// removes them for CPUs without it).
func (e *riscvEncoder) bitCount(op Opcode, dst, a riscvOperand) error {
	x, err := e.operandReg(a, riscvT0)
	if err != nil {
		return err
	}
	imm := map[Opcode]uint32{OpClz: 0x600, OpCtz: 0x601, OpPopcnt: 0x602}[op]
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	e.emitWord(riscvIType(imm, uint32(x), riscvF3SLL, uint32(rd), riscvOpOpImm))
	return e.store(dst, rd, riscvT1)
}

// andNot encodes OpAndNot (a & ^b) as Zbb andn.
func (e *riscvEncoder) andNot(dst, a, b riscvOperand) error {
	x, err := e.operandReg(a, riscvT0)
	if err != nil {
		return err
	}
	y, err := e.operandReg(b, riscvT2)
	if err != nil {
		return err
	}
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	e.emitWord(riscvRType(riscvF7Zbb, uint32(y), uint32(x), riscvF3AndN, uint32(rd), riscvOpOP))
	return e.store(dst, rd, riscvT1)
}

// addScaled emits rd = base + index·8: one sh3add with Zba, else a shift
// and an add (clobbering index).
func (e *riscvEncoder) addScaled(rd, base, index int) {
	if e.cpu.Has(FeatureZba) {
		e.emitWord(riscvRType(riscvF7Zba, uint32(base), uint32(index), riscvF3Sh3Add, uint32(rd), riscvOpOP))
		return
	}
	e.emitWord(riscvIType(3, uint32(index), riscvF3SLL, uint32(index), riscvOpOpImm))
	e.emitWord(riscvRType(0, uint32(index), uint32(base), riscvF3ADD, uint32(rd), riscvOpOP))
}

// czero emits czero.eqz (rd = cond == 0 ? 0 : v) or, with nez set,
// czero.nez (rd = cond != 0 ? 0 : v).
func (e *riscvEncoder) czero(nez bool, rd, v, cond int) {
	f3 := uint32(riscvF3CzEqz)
	if nez {
		f3 = riscvF3CzNez
	}
	e.emitWord(riscvRType(riscvF7Zicond, uint32(cond), uint32(v), f3, uint32(rd), riscvOpOP))
}

// prefetch emits prefetch.r 0(t0) with t0 = A + B·8 (Zicbop) for
// OpPrefetch, and nothing on a CPU without Zicbop.
func (e *riscvEncoder) prefetch(inst Inst) error {
	if !e.cpu.Has(FeatureZicbop) {
		return nil
	}
	a, err := riscvOperandOf(inst.A)
	if err != nil {
		return err
	}
	b, err := riscvOperandOf(inst.B)
	if err != nil {
		return err
	}
	if err := e.intoReg(a, riscvT0); err != nil {
		return err
	}
	if err := e.intoReg(b, riscvT1); err != nil {
		return err
	}
	e.addScaled(riscvT0, riscvT0, riscvT1)
	e.emitWord(riscvPrefetchR | riscvT0<<15)
	return nil
}

// riscvPrefetchR is prefetch.r 0(rs1) without its rs1: the ori x0, rs1, 1
// hint encoding Zicbop assigns it.
const riscvPrefetchR = 1<<20 | riscvF3OR<<12 | riscvOpOpImm

// isRISCVPrefetchR recognizes the encoder's prefetch.r.
func isRISCVPrefetchR(w uint32) bool { return w&0xfff07fff == riscvPrefetchR }
