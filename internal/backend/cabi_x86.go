package backend

import "hilang/internal/link"

// The C boundary on x86-64 (cabi.go): what a call by the C ABI and a
// function C calls add to HILANG's convention.

// threadPointer loads the thread pointer into r11 (mov r11, fs:[0]: the
// TCB's self pointer); this thread's arena record is at
// link.X86ArenaRecord from it.
func (e *x86Encoder) threadPointer() {
	e.emit(0x64, 0x4c, 0x8b, 0x1c, 0x25, 0, 0, 0, 0)
}

// recordAccess moves between color and word i of the arena record at
// r11 (threadPointer).
func (e *x86Encoder) recordAccess(store bool, color, i int) {
	e.r11Access(store, color, int8(link.X86ArenaRecord+8*i))
}

// r11Access emits a 64-bit move between reg and [r11 + disp]: a store
// (mov [r11+d], reg; movsd for an XMM color) or a load.
func (e *x86Encoder) r11Access(store bool, color int, disp int8) {
	if color >= x86XMM0 {
		x := color - x86XMM0
		e.emit(0xf2)
		e.emit(0x41 | byte(x>>3)<<2)
		op := byte(0x10)
		if store {
			op = 0x11
		}
		e.emit(0x0f, op, 0x40|byte(x&7)<<3|byte(x86R11&7), byte(disp))
		return
	}
	op := byte(0x8b)
	if store {
		op = 0x89
	}
	e.emit(0x49|byte(color>>3)<<2, op, 0x40|byte(color&7)<<3|byte(x86R11&7), byte(disp))
}

// arenaRegs are the registers the arena record holds (cArenaColors).
func (e *x86Encoder) arenaRegs() []int {
	return cArenaColors(X86_64, e.heap, e.profileBytes > 0)
}

// cCallBefore follows the argument moves of a call by the C ABI: the
// arena is handed to the thread's arena record (C code may call back into HILANG) and a
// variadic callee learns its vector-register count in AL.
func (e *x86Encoder) cCallBefore(sig Signature) {
	if regs := e.arenaRegs(); len(regs) > 0 {
		e.threadPointer()
		for i, r := range regs {
			e.recordAccess(true, r, i)
		}
	}
	if n := sig.C.VectorArgs; n >= 0 {
		e.emit(0xb8)
		e.emit32(uint32(n))
	}
}

// cCallAfter follows a call by the C ABI: a struct returned in registers
// is stored into the buffer whose address waits in the RetBuf stack word,
// and the arena pointer comes back from this thread's arena record,
// where a HILANG function C called left it.
func (e *x86Encoder) cCallAfter(sig Signature) {
	c := sig.C
	if c.RetBuf >= 0 {
		e.rm(true, []byte{0x8b}, x86R11, x86Operand{kind: x86Mem, disp: int32(8 * (-1 - c.Locs[c.RetBuf]))})
		for i, r := range c.Results {
			e.r11Access(true, r, int8(8*i))
		}
	}
	if e.heap {
		e.threadPointer()
		e.recordAccess(false, x86R15, 0)
	}
}

// cEnter ends the prologue of a function C calls: the arena registers
// (saved with the other callee-saved ones) take the arena record's values.
func (e *x86Encoder) cEnter() {
	if regs := e.arenaRegs(); len(regs) > 0 {
		e.threadPointer()
		for i, r := range regs {
			e.recordAccess(false, r, i)
		}
	}
}

// cLeave starts the epilogue of a function C calls: the arena pointer
// goes back to the thread's arena record for the C code that called it.
func (e *x86Encoder) cLeave() {
	if e.heap {
		e.threadPointer()
		e.recordAccess(true, x86R15, 0)
	}
}
