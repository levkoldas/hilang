package backend

import "fmt"

// RISC-V indirect calls, function addresses and device accesses.

// riscvFenceIORW is fence iorw, iorw: it orders device I/O too (pred,
// succ: i o r w = 8 4 2 1; riscvFenceRWRW orders memory only).
const riscvFenceIORW = 15<<24 | 15<<20 | riscvOpFence

const (
	// riscvPatchFunc is a function's code address: an auipc + addi pair
	// resolved like a call within the module, or left to the linker as
	// PCREL_HI20 and PCREL_LO12_I against another object's function.
	riscvPatchFunc riscvPatchKind = iota + 110
	// riscvPatchIndirect and riscvPatchDevice are no field: the word is
	// an indirect call (target its signature) or a device access, which
	// the module records in the FuncMap (riscvRecord).
	riscvPatchIndirect
	riscvPatchDevice
)

// riscvMMIOLoad and riscvMMIOStore are the funct3 of each access width's
// load (lbu/lhu/lwu/ld: zero-extended) and store (sb/sh/sw/sd).
var (
	riscvMMIOLoad  = map[int]uint32{1: 4, 2: 5, 4: 6, 8: 3}
	riscvMMIOStore = map[int]uint32{1: 0, 2: 1, 4: 2, 8: 3}
)

// riscvRecord records a patch that is no field in fm: an indirect call
// or a device access at byte at.
func riscvRecord(fm *FuncMap, p riscvPatch, at int) bool {
	switch p.kind {
	case riscvPatchIndirect:
		fm.markIndirect(at, p.target)
	case riscvPatchDevice:
		fm.markMMIO(at)
	default:
		return false
	}
	return true
}

// riscvFuncReloc is the relocation pair of a function address patch
// against a function another object defines; it records the address in
// fm either way.
func riscvFuncReloc(m *Module, fm *FuncMap, p riscvPatch, at int) ([]Reloc, bool) {
	if fm.Funcs == nil {
		fm.Funcs = map[int]string{}
	}
	fm.Funcs[at] = p.target
	sig, ok := m.External[p.target]
	if !ok {
		return nil, false
	}
	return []Reloc{
		{Offset: at, Kind: RelocRVPCRelHi20, Symbol: sig.linkSymbol(p.target)},
		{Offset: at + 4, Kind: RelocRVPCRelLo12I, Symbol: PairLabel(at)},
	}, true
}

// regOf is the register holding op: its own, or scratch loaded with it.
func (e *riscvEncoder) regOf(op riscvOperand, scratch int) (int, error) {
	if op.kind == riscvRegOperand {
		return op.reg, nil
	}
	return scratch, e.intoReg(op, scratch)
}

// funcAddr emits dst = &Target as auipc rd, %pcrel_hi(fn); addi rd, rd,
// %pcrel_lo(the auipc). A spilled destination is built in t0.
func (e *riscvEncoder) funcAddr(inst Inst) error {
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	at := len(e.code)
	e.emitWord(riscvUType(0, uint32(rd), riscvOpAUIPC))
	e.emitWord(riscvIType(0, uint32(rd), riscvF3ADD, uint32(rd), riscvOpOpImm))
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchFunc, at: at, target: inst.Target})
	return e.store(dst, rd, riscvT1)
}

// callIndirect emits an OpCallIndirect: the arguments placed by its
// signature, then jalr ra, 0(code). The allocator keeps the address out
// of the signature's argument registers, and t0 is never allocated, so
// placing the arguments leaves it intact; a spilled address is loaded
// into t0 after them.
func (e *riscvEncoder) callIndirect(inst Inst) error {
	sig, err := parseSig(inst.Target)
	if err != nil {
		return err
	}
	if len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("backend: indirect call %q with %d arguments", inst.Target, len(inst.Args))
	}
	code, err := riscvOperandOf(inst.A)
	if err != nil {
		return err
	}
	if code.kind != riscvRegOperand && code.kind != riscvSlotOperand {
		return fmt.Errorf("backend: indirect call through %s", inst.A)
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	r, err := e.regOf(code, riscvT0)
	if err != nil {
		return err
	}
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchIndirect, at: len(e.code), target: inst.Target})
	e.emitWord(riscvIType(0, uint32(r), 0, riscvRA, riscvOpJALR))
	e.popped(sig)
	if inst.Dst.Kind == NoValue {
		return nil
	}
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	result, _ := riscvOperandOf(regValue(riscvRegFile.resultColor(sig)))
	return e.move(dst, result)
}

// mmioRead emits a device load of inst's width from the address in A,
// zero-extended into dst: one lbu/lhu/lwu/ld with offset 0.
func (e *riscvEncoder) mmioRead(inst Inst) error {
	a, err := riscvOperandOf(inst.A)
	if err != nil {
		return err
	}
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	rs, err := e.regOf(a, riscvT0)
	if err != nil {
		return err
	}
	rd := riscvT1
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchDevice, at: len(e.code)})
	e.emitWord(riscvIType(0, uint32(rs), riscvMMIOLoad[mmioWidth(&inst)], uint32(rd), riscvOpLoad))
	return e.store(dst, rd, riscvT2)
}

// mmioWrite emits a device store of the low bytes of C at the address in
// A: one sb/sh/sw/sd with offset 0.
func (e *riscvEncoder) mmioWrite(inst Inst) error {
	a, err := riscvOperandOf(inst.A)
	if err != nil {
		return err
	}
	c, err := riscvOperandOf(inst.C)
	if err != nil {
		return err
	}
	rs, err := e.regOf(a, riscvT0)
	if err != nil {
		return err
	}
	v, err := e.regOf(c, riscvT1)
	if err != nil {
		return err
	}
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchDevice, at: len(e.code)})
	e.emitWord(riscvSType(0, uint32(v), uint32(rs), riscvMMIOStore[mmioWidth(&inst)], riscvOpStore))
	return nil
}

// callIndirect lifts jalr ra, 0(rs) (or the tail jump jalr zero, 0(t1))
// with signature sig: a call to an unknown function, which reads its
// parameters from their argument colors and its stack words from stack.
func (l *riscvLifter) callIndirect(code Value, sig string, stack func(int) (Value, bool)) (Signature, error) {
	s, err := parseSig(sig)
	if err != nil {
		return Signature{}, err
	}
	args, err := liftCallArgs(l.rf, "an indirect callee", s, stack)
	if err != nil {
		return Signature{}, err
	}
	l.emit(Inst{Op: OpCallIndirect, Dst: regValue(l.rf.resultColor(s)), A: code, Target: sig, Args: args})
	l.resetFacts()
	return s, nil
}

// device lifts a device access the encoder marked (FuncMap.MMIO) by its
// semantics: lbu/lhu/lwu/ld (a load, zero-extended) or sb/sh/sw/sd (a
// store of the low bytes), offset 0.
func (l *riscvLifter) device(w uint32) error {
	f3 := rvF3(w)
	switch w & 0x7f {
	case riscvOpLoad:
		if rd := rvRd(w); w>>20 == 0 && rd != riscvZero {
			for width, f := range riscvMMIOLoad {
				if f == f3 {
					l.define(rd, Inst{Op: OpMMIORead, A: l.reg(rvRs1(w)), B: immediate(uint64(width))})
					return nil
				}
			}
		}
	case riscvOpStore:
		if w>>25 == 0 && w>>7&31 == 0 {
			for width, f := range riscvMMIOStore {
				if f == f3 {
					l.emit(Inst{Op: OpMMIOWrite, A: l.reg(rvRs1(w)), B: immediate(uint64(width)), C: l.reg(rvRs2(w))})
					return nil
				}
			}
		}
	}
	return fmt.Errorf("unsupported device access %#08x", w)
}
