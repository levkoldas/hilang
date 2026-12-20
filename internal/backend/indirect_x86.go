package backend

import "fmt"

// funcAddr emits dst = &Target as lea r, [rip + disp32] against the
// function's code: resolved within the object, or a PC32 relocation for a
// function another object defines.
func (e *x86Encoder) funcAddr(inst *Inst, dst x86Operand) {
	r := x86R10
	if dst.kind == x86Reg {
		r = dst.reg
	}
	e.emit(rexByte(true, r, 0, 0), 0x8d, byte(r&7)<<3|0b101)
	e.calls = append(e.calls, x86Patch{at: len(e.code), target: inst.Target, addr: true})
	e.emit32(0)
	if r != dst.reg || dst.kind != x86Reg {
		e.move(dst, xreg(r))
	}
}

// callIndirect emits an OpCallIndirect: the arguments placed by its
// signature, then call r/m64 on the code address. The allocator keeps
// the address out of the signature's argument registers, and R10/R11
// are never allocated, so placing the arguments leaves it intact.
func (e *x86Encoder) callIndirect(inst *Inst, dst x86Operand) error {
	sig, err := parseSig(inst.Target)
	if err != nil {
		return err
	}
	code, err := e.operand(inst.A)
	if err != nil {
		return err
	}
	if code.kind != x86Reg && code.kind != x86Mem {
		return fmt.Errorf("indirect call through %s", inst.A)
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	e.calls = append(e.calls, x86Patch{at: len(e.code), target: inst.Target, indirect: true})
	e.rm(false, []byte{0xff}, 2, code) // call r/m64
	e.popped(sig)
	result, _ := e.operand(regValue(x86RegFile.resultColor(sig)))
	e.move(dst, result)
	return nil
}

// mmioRead emits a device load of inst's width from the address in A,
// zero-extended into dst: movzx r32, byte/word [r10], mov r32, [r10] or
// mov r64, [r10]. The address is moved to R10 so the access is one
// instruction with a plain [r10] operand, which the lifters match.
func (e *x86Encoder) mmioRead(inst *Inst, dst, a x86Operand) {
	e.move(xreg(x86R10), a)
	r := x86R11
	if dst.kind == x86Reg {
		r = dst.reg
	}
	modrm := byte(r&7)<<3 | byte(x86R10&7)
	e.calls = append(e.calls, x86Patch{at: len(e.code), device: true})
	switch mmioWidth(inst) {
	case 1:
		e.emit(rexByte(false, r, 0, x86R10), 0x0f, 0xb6, modrm)
	case 2:
		e.emit(rexByte(false, r, 0, x86R10), 0x0f, 0xb7, modrm)
	case 4:
		e.emit(rexByte(false, r, 0, x86R10), 0x8b, modrm)
	default:
		e.emit(rexByte(true, r, 0, x86R10), 0x8b, modrm)
	}
	if dst.kind != x86Reg {
		e.move(dst, xreg(r))
	}
}

// mmioWrite emits a device store of the low bytes of C at the address in
// A: mov [r10], r8/r16/r32/r64.
func (e *x86Encoder) mmioWrite(inst *Inst, a, c x86Operand) {
	v := e.inReg(c, x86R11)
	e.move(xreg(x86R10), a)
	modrm := byte(v&7)<<3 | byte(x86R10&7)
	e.calls = append(e.calls, x86Patch{at: len(e.code), device: true})
	switch mmioWidth(inst) {
	case 1:
		e.emit(rexByte(false, v, 0, x86R10), 0x88, modrm)
	case 2:
		e.emit(0x66, rexByte(false, v, 0, x86R10), 0x89, modrm)
	case 4:
		e.emit(rexByte(false, v, 0, x86R10), 0x89, modrm)
	default:
		e.emit(rexByte(true, v, 0, x86R10), 0x89, modrm)
	}
}
