package backend

import "hilang/internal/link"

// The C boundary on RISC-V (cabi.go, cabi_x86.go): the arena hand-over
// through the thread's arena record and the stores of a struct returned
// in registers. t0 holds the record's or the buffer's address.

// recordAddress leaves the address of this thread's arena record in t0:
// addi t0, tp, Variant1ArenaRecord.
func (e *riscvEncoder) recordAddress() {
	off := int32(link.Variant1ArenaRecord)
	e.emitWord(riscvIType(uint32(off), riscvTP, riscvF3ADD, riscvT0, riscvOpOpImm))
}

// accessT0 emits a 64-bit move between color r and disp(t0): sd/ld, or
// fsd/fld for an F register.
func (e *riscvEncoder) accessT0(store bool, r, disp int) {
	switch {
	case r >= riscvF0 && store:
		e.emitWord(riscvSType(uint32(disp), uint32(r-riscvF0), riscvT0, riscvF3D, riscvOpStoreFP))
	case r >= riscvF0:
		e.emitWord(riscvIType(uint32(disp), riscvT0, riscvF3D, uint32(r-riscvF0), riscvOpLoadFP))
	case store:
		e.emitWord(riscvSType(uint32(disp), uint32(r), riscvT0, riscvF3SD, riscvOpStore))
	default:
		e.emitWord(riscvIType(uint32(disp), riscvT0, riscvF3LD, uint32(r), riscvOpLoad))
	}
}

func (e *riscvEncoder) arenaRegs() []int { return cArenaColors(RISCV64, e.heap, e.profile) }

// cCallBefore hands the arena to the thread's arena record before a call by the C ABI.
func (e *riscvEncoder) cCallBefore() {
	if regs := e.arenaRegs(); len(regs) > 0 {
		e.recordAddress()
		for i, r := range regs {
			e.accessT0(true, r, 8*i)
		}
	}
}

// cCallAfter stores a struct returned in registers into the buffer the
// RetBuf stack word addresses and takes the arena pointer back.
func (e *riscvEncoder) cCallAfter(sig Signature) error {
	c := sig.C
	if c.RetBuf >= 0 {
		if err := e.loadSP(riscvT0, 8*(-1-c.Locs[c.RetBuf])); err != nil {
			return err
		}
		for i, r := range c.Results {
			e.accessT0(true, r, 8*i)
		}
	}
	if e.heap {
		e.recordAddress()
		e.accessT0(false, riscvS11, 0)
	}
	return nil
}

// cEnter ends the prologue of a function C calls: the arena registers
// (saved with the callee-saved ones) take the arena record's values.
func (e *riscvEncoder) cEnter() {
	if regs := e.arenaRegs(); len(regs) > 0 {
		e.recordAddress()
		for i, r := range regs {
			e.accessT0(false, r, 8*i)
		}
	}
}

// cLeave starts its epilogue: the arena pointer goes back to the record.
func (e *riscvEncoder) cLeave() {
	if e.heap {
		e.recordAddress()
		e.accessT0(true, riscvS11, 0)
	}
}
