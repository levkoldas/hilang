package backend

import "hilang/internal/link"

// The C boundary on AArch64 (cabi.go, cabi_x86.go): the arena hand-over
// through the thread's arena record and the stores of a struct returned
// in registers. x16 holds the record's or the buffer's address.

// recordAddress leaves the address of this thread's arena record in x16:
// mrs x16, tpidr_el0; sub x16, x16, #-Variant1ArenaRecord.
func (e *armEncoder) recordAddress() {
	e.emitWord(0xd53bd040 | armX16)
	e.emitWord(0xd1000000 | uint32(-link.Variant1ArenaRecord)<<10 | armX16<<5 | armX16)
}

// accessX16 emits a 64-bit move between color r and [x16, #disp]: str/ldr
// of an x register, or of a d register for a SIMD&FP color.
func (e *armEncoder) accessX16(store bool, r, disp int) {
	base := uint32(0xf9400000) // ldr x
	switch {
	case r >= armV0 && store:
		base, r = 0xfd000000, r-armV0 // str d
	case r >= armV0:
		base, r = 0xfd400000, r-armV0 // ldr d
	case store:
		base = 0xf9000000 // str x
	}
	e.emitWord(base | uint32(disp/8)<<10 | armX16<<5 | uint32(r))
}

func (e *armEncoder) arenaRegs() []int { return cArenaColors(AArch64, e.heap, e.profile) }

// cCallBefore hands the arena to the thread's arena record before a call by the C ABI.
func (e *armEncoder) cCallBefore() {
	if regs := e.arenaRegs(); len(regs) > 0 {
		e.recordAddress()
		for i, r := range regs {
			e.accessX16(true, r, 8*i)
		}
	}
}

// cCallAfter stores a struct returned in registers into the buffer the
// RetBuf stack word addresses and takes the arena pointer back.
func (e *armEncoder) cCallAfter(sig Signature) {
	c := sig.C
	if c.RetBuf >= 0 {
		off := 8 * (-1 - c.Locs[c.RetBuf])
		e.emitWord(0xf9400000 | uint32(off/8)<<10 | armSP<<5 | armX16) // ldr x16, [sp, #off]
		for i, r := range c.Results {
			e.accessX16(true, r, 8*i)
		}
	}
	if e.heap {
		e.recordAddress()
		e.accessX16(false, armX28, 0)
	}
}

// cEnter ends the prologue of a function C calls: the arena registers
// (saved with the callee-saved ones) take the arena record's values.
func (e *armEncoder) cEnter() {
	if regs := e.arenaRegs(); len(regs) > 0 {
		e.recordAddress()
		for i, r := range regs {
			e.accessX16(false, r, 8*i)
		}
	}
}

// cLeave starts its epilogue: the arena pointer goes back to the record.
func (e *armEncoder) cLeave() {
	if e.heap {
		e.recordAddress()
		e.accessX16(true, armX28, 0)
	}
}
