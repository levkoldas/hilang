package backend

// dataAddr emits dst = &Target as lea r, [rip + disp32]: the displacement
// is a PC32 relocation against the constant, so the code runs at any
// address. A spilled destination is built in R10, the encoder's scratch.
func (e *x86Encoder) dataAddr(inst *Inst, dst x86Operand) {
	r := x86R10
	if dst.kind == x86Reg {
		r = dst.reg
	}
	e.emit(rexByte(true, r, 0, 0), 0x8d, byte(r&7)<<3|0b101)
	e.calls = append(e.calls, x86Patch{at: len(e.code), target: inst.Target, data: true})
	e.emit32(0)
	if r != dst.reg || dst.kind != x86Reg {
		e.move(dst, xreg(r))
	}
}
