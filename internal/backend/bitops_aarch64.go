package backend

// AArch64 encodings of the bit operations (bitops.go): clz, rbit and bic
// are base instructions; with CSSC (Armv8.9) cnt and ctz work on general
// registers, otherwise popcount goes through the SIMD unit (cnt on 8 byte
// lanes, then addv) in the scratch register d16.

func (e *armEncoder) bitCount(op Opcode, dst, a armOperand) error {
	x, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	rn := uint32(x)
	switch {
	case op == OpClz:
		e.emitWord(0xdac01000 | rn<<5 | armX16) // clz x16, x
	case op == OpCtz && e.cpu.Has(FeatureCSSC):
		e.emitWord(0xdac01800 | rn<<5 | armX16) // ctz x16, x
	case op == OpCtz:
		e.emitWord(0xdac00000 | rn<<5 | armX16)     // rbit x16, x
		e.emitWord(0xdac01000 | armX16<<5 | armX16) // clz x16, x16
	case op == OpPopcnt && e.cpu.Has(FeatureCSSC):
		e.emitWord(0xdac01c00 | rn<<5 | armX16) // cnt x16, x
	default: // OpPopcnt
		e.emitWord(0x9e670000 | rn<<5 | armD16)     // fmov d16, x
		e.emitWord(0x0e205800 | armD16<<5 | armD16) // cnt v16.8b, v16.8b
		e.emitWord(0x0e31b800 | armD16<<5 | armD16) // addv b16, v16.8b
		e.emitWord(0x9e660000 | armD16<<5 | armX16) // fmov x16, d16
	}
	return e.copy(dst, armRegOperand(armX16))
}

// andNot encodes OpAndNot (a & ^b) as bic.
func (e *armEncoder) andNot(dst, a, b armOperand) error {
	x, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	y, err := e.intoReg(b, armX17)
	if err != nil {
		return err
	}
	e.emitWord(0x8a200000 | uint32(y)<<16 | uint32(x)<<5 | armX16) // bic x16, x, y
	return e.copy(dst, armRegOperand(armX16))
}
