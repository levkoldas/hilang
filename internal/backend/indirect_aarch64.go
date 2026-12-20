package backend

import "fmt"

// AArch64 indirect calls, function addresses and device accesses.

const (
	armDMBISH uint32 = 0xd5033bbf // dmb ish: orders memory between cores
	armDMBSY  uint32 = 0xd5033fbf // dmb sy: orders device accesses too
	armBLR    uint32 = 0xd63f0000 // blr xn (n in bits 9:5)
)

// Patch kinds of a function's code address: the adrp and the add after
// it, left to the linker as relocations against the function's symbol
// (R_AARCH64_ADR_PREL_PG_HI21 and R_AARCH64_ADD_ABS_LO12_NC) whether this
// object or another defines it, as for a constant (dataAddr).
const (
	armPatchFuncPage armPatchKind = iota + 110
	armPatchFuncLo12
	// armPatchIndirect and armPatchDevice are no field: the word is an
	// indirect call (target its signature) or a device access, which
	// the module records in the FuncMap (armRecord).
	armPatchIndirect
	armPatchDevice
)

// armRecord records a patch that is no field in fm: an indirect call or
// a device access at byte at.
func armRecord(fm *FuncMap, p armPatch, at int) bool {
	switch p.kind {
	case armPatchIndirect:
		fm.markIndirect(at, p.target)
	case armPatchDevice:
		fm.markMMIO(at)
	default:
		return false
	}
	return true
}

// armMMIOLoad and armMMIOStore are the unsigned-offset LDR/STR forms of
// each access width with offset 0: ldrb/ldrh/ldr w/ldr x and
// strb/strh/str w/str x, Rt in bits 4:0 and Rn in bits 9:5.
var (
	armMMIOLoad  = map[int]uint32{1: 0x39400000, 2: 0x79400000, 4: 0xb9400000, 8: 0xf9400000}
	armMMIOStore = map[int]uint32{1: 0x39000000, 2: 0x79000000, 4: 0xb9000000, 8: 0xf9000000}
)

// funcAddr emits dst = &Target as adrp rd, fn; add rd, rd, :lo12:fn.
func (e *armEncoder) funcAddr(inst Inst, dst armOperand) error {
	rd, err := e.destination(dst)
	if err != nil {
		return err
	}
	e.patches = append(e.patches, armPatch{at: len(e.code), target: inst.Target, kind: armPatchFuncPage})
	e.emitWord(0x90000000 | uint32(rd))
	e.patches = append(e.patches, armPatch{at: len(e.code), target: inst.Target, kind: armPatchFuncLo12})
	e.emitWord(0x91000000 | uint32(rd)<<5 | uint32(rd))
	return e.finish(dst, rd)
}

// callIndirect emits an OpCallIndirect: the arguments placed by its
// signature, then blr on the code address. The allocator keeps the
// address out of the signature's argument registers, and x16 is never
// allocated, so placing the arguments leaves it intact; a spilled
// address is loaded into x16 after them.
func (e *armEncoder) callIndirect(inst Inst, dst, code armOperand) error {
	sig, err := parseSig(inst.Target)
	if err != nil {
		return err
	}
	if len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("indirect call %q with %d arguments", inst.Target, len(inst.Args))
	}
	if code.kind != armReg && code.kind != armSlot {
		return fmt.Errorf("indirect call through %s", inst.A)
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	r, err := e.intoReg(code, armX16)
	if err != nil {
		return err
	}
	e.addPatch(len(e.code), inst.Target, armPatchIndirect)
	e.emitWord(armBLR | uint32(r)<<5)
	if err := e.popped(sig); err != nil {
		return err
	}
	if dst.kind == armNone {
		return nil
	}
	result, _ := armOperandOf(regValue(armRegFile.resultColor(sig)))
	return e.copy(dst, result)
}

// mmioRead emits a device load of inst's width from the address in A,
// zero-extended into dst: one ldrb/ldrh/ldr w/ldr x with a plain [xn]
// operand, which the lifter matches.
func (e *armEncoder) mmioRead(inst Inst, dst, a armOperand) error {
	rn, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	rt, err := e.destination(dst)
	if err != nil {
		return err
	}
	e.addPatch(len(e.code), "", armPatchDevice)
	e.emitWord(armMMIOLoad[mmioWidth(&inst)] | uint32(rn)<<5 | uint32(rt))
	return e.finish(dst, rt)
}

// mmioWrite emits a device store of the low bytes of C at the address in
// A: one strb/strh/str w/str x with a plain [xn] operand.
func (e *armEncoder) mmioWrite(inst Inst, a, c armOperand) error {
	rn, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	rt, err := e.intoReg(c, armX17)
	if err != nil {
		return err
	}
	e.addPatch(len(e.code), "", armPatchDevice)
	e.emitWord(armMMIOStore[mmioWidth(&inst)] | uint32(rn)<<5 | uint32(rt))
	return nil
}
