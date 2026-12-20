package backend

// eBPF encoder for the backend IR. eBPF programs use 64-bit instructions,
// r0 for return values, r1–r5 for call arguments and r10 as the read-only
// frame pointer. Colors of the eBPF register file (bpfRegFile) are the
// register numbers; r4 and r5 are the encoder's scratch registers.
//
// Frame layout below r10: the frame blocks (OpFrameLoad, OpFrameStore:
// the words bpf_stack.go placed there, a block's word at its offset from
// r10), then spill slot with byte offset N at -8-F-N for F bytes of frame
// blocks, then the scratch words the helper sequences
// (encode_bpf_helpers.go) stage their stack operands in.

import (
	"encoding/binary"
	"fmt"
	"strings"
)

// Opcode bytes. ALU and jump opcodes are listed in their immediate (K) form;
// OR in bpfX for the register-source form.
const (
	bpfX     = 0x08
	bpfK     = 0x00
	bpfMOV   = 0xb7
	bpfADD   = 0x07
	bpfSUB   = 0x17
	bpfMUL   = 0x27
	bpfDIV   = 0x37
	bpfOR    = 0x47
	bpfAND   = 0x57
	bpfLSH   = 0x67
	bpfMOD   = 0x97
	bpfXOR   = 0xa7
	bpfARSH  = 0xc7
	bpfJA    = 0x05
	bpfJEQ   = 0x15
	bpfJNE   = 0x55
	bpfJSGT  = 0x65
	bpfJSGE  = 0x75
	bpfJSLT  = 0xc5
	bpfJSLE  = 0xd5
	bpfCALL  = 0x85
	bpfEXIT  = 0x95
	bpfLDDW  = 0x18
	bpfSTXDW = 0x7b
	bpfLDXDW = 0x79
	bpfLDXW  = 0x61
	bpfLDXH  = 0x69
	bpfLDXB  = 0x71
	bpfJGT   = 0x25 // unsigned >
	// bpfAtomicAddDW is lock *(u64 *)(dst + off) += src (BPF_STX |
	// BPF_ATOMIC | BPF_DW, imm BPF_ADD).
	bpfAtomicAddDW = 0xdb
	// bpfSTDW is *(u64 *)(dst + off) = imm (BPF_ST | BPF_MEM | BPF_DW).
	bpfSTDW = 0x7a
	// bpfToBE is BPF_ALU | BPF_END | BPF_TO_BE: the low imm bits of dst
	// in big-endian order, zero-extended.
	bpfToBE = 0xdc
)

// bpfLoadOp is the LDX opcode reading size bytes.
var bpfLoadOp = map[uint64]byte{1: bpfLDXB, 2: bpfLDXH, 4: bpfLDXW, 8: bpfLDXDW}

// bpfPseudoCall in src_reg marks a bpf-to-bpf call whose imm is the
// instruction offset of the callee relative to the next instruction.
const bpfPseudoCall = 1

// bpfPseudoMapFD in an lddw's src_reg marks a map load: the loader
// replaces the immediate with the map (R_BPF_64_64 names it).
const bpfPseudoMapFD = 1

const (
	bpfR0  = 0
	bpfR1  = 1
	bpfR2  = 2
	bpfR3  = 3
	bpfR4  = 4
	bpfR5  = 5
	bpfR6  = 6
	bpfR7  = 7
	bpfR8  = 8
	bpfR9  = 9
	bpfR10 = 10
)

// bpfMaxSlot is the largest spill byte offset that still lies inside the
// 512-byte eBPF stack.
const bpfMaxSlot = 512 - 8

type bpfOperandKind uint8

const (
	bpfRegOperand bpfOperandKind = iota
	bpfImmOperand
	bpfSlotOperand
)

type bpfOperand struct {
	kind bpfOperandKind
	reg  int
	imm  uint64
	slot int
}

func bpfReg(reg int) bpfOperand  { return bpfOperand{kind: bpfRegOperand, reg: reg} }
func bpfImm(v uint64) bpfOperand { return bpfOperand{kind: bpfImmOperand, imm: v} }

func bpfValue(v Value) (bpfOperand, error) {
	switch v.Kind {
	case VReg:
		if v.ID < 0 || v.ID > 63 || bpfRegFile.avail&(1<<uint(v.ID)) == 0 {
			return bpfOperand{}, fmt.Errorf("r%d is not an allocatable register", v.ID)
		}
		return bpfReg(v.ID), nil
	case Immediate:
		return bpfImm(v.Imm), nil
	case StackSlot:
		if v.ID < 0 || v.ID%8 != 0 || v.ID > bpfMaxSlot {
			return bpfOperand{}, fmt.Errorf("invalid stack slot %d", v.ID)
		}
		return bpfOperand{kind: bpfSlotOperand, slot: v.ID}, nil
	}
	return bpfOperand{}, fmt.Errorf("unsupported operand kind %d", v.Kind)
}

// bpfFitsImm reports whether v survives the sign extension of a 32-bit
// instruction immediate.
func bpfFitsImm(v uint64) bool {
	return int64(v) == int64(int32(v))
}

type bpfPatchKind uint8

const (
	bpfPatchJump bpfPatchKind = iota
	bpfPatchCall
)

type bpfPatch struct {
	at     int
	target string
	kind   bpfPatchKind
}

type bpfFuncCode struct {
	code    []byte
	labels  map[string]int
	patches []bpfPatch
	// maps are the lddw instructions loading a map, by symbol.
	maps []bpfPatch
	// lines are the line rows, at function-relative byte offsets.
	lines []LineRow
}

type bpfEncoder struct {
	code      []byte
	labels    map[string]int
	patches   []bpfPatch
	maps      []bpfPatch
	nextLabel string
	// frame is the size of the frame blocks, above the spill slots;
	// scratch the frame offset of the helper sequences' scratch words
	// (the end of the spill slots); prog the program they serve.
	frame, scratch int
	prog           *BPFProgram
	// traps are the jumps to the function's bounds trap (a frame access
	// outside its block), raises those to its return after a raising
	// call found the trap flag set (bpf_calls.go).
	traps, raises []int
	// trap is the offset below r10 of the function's trap word (0: none),
	// entry whether the function is the entry, raising the module's
	// raising subprograms.
	trap    int
	entry   bool
	raising map[string]bool
}

func (e *bpfEncoder) pos() int { return len(e.code) / 8 }

func (e *bpfEncoder) emit(op byte, dst, src int, off int16, imm int32) {
	var insn [8]byte
	insn[0] = op
	insn[1] = byte((src&0xf)<<4 | dst&0xf)
	binary.LittleEndian.PutUint16(insn[2:], uint16(off))
	binary.LittleEndian.PutUint32(insn[4:], uint32(imm))
	e.code = append(e.code, insn[:]...)
}

func (e *bpfEncoder) mov(dst, src int) {
	if dst != src {
		e.emit(bpfMOV|bpfX, dst, src, 0, 0)
	}
}

func (e *bpfEncoder) movImm(dst int, value uint64) {
	if bpfFitsImm(value) {
		e.emit(bpfMOV|bpfK, dst, 0, 0, int32(value))
		return
	}
	e.emit(bpfLDDW, dst, 0, 0, int32(uint32(value)))
	e.emit(0, 0, 0, 0, int32(uint32(value>>32)))
}

func (e *bpfEncoder) loadSlot(dst, slot int) {
	e.emit(bpfLDXDW, dst, bpfR10, int16(-8-e.frame-slot), 0)
}

func (e *bpfEncoder) storeSlot(src, slot int) {
	e.emit(bpfSTXDW, bpfR10, src, int16(-8-e.frame-slot), 0)
}

// intoReg returns a register holding op, materializing immediates and spill
// slots in scratch.
func (e *bpfEncoder) intoReg(op bpfOperand, scratch int) int {
	switch op.kind {
	case bpfImmOperand:
		e.movImm(scratch, op.imm)
		return scratch
	case bpfSlotOperand:
		e.loadSlot(scratch, op.slot)
		return scratch
	}
	return op.reg
}

// copy moves src into dst. A register destination is written directly; a
// slot destination goes through r4 unless src is already a register.
func (e *bpfEncoder) copy(dst, src bpfOperand) error {
	switch dst.kind {
	case bpfRegOperand:
		switch src.kind {
		case bpfImmOperand:
			e.movImm(dst.reg, src.imm)
		case bpfSlotOperand:
			e.loadSlot(dst.reg, src.slot)
		default:
			e.mov(dst.reg, src.reg)
		}
		return nil
	case bpfSlotOperand:
		if src.kind == bpfSlotOperand && src.slot == dst.slot {
			return nil
		}
		e.storeSlot(e.intoReg(src, bpfR4), dst.slot)
		return nil
	}
	return fmt.Errorf("invalid destination")
}

func bpfALUOp(op Opcode) (byte, error) {
	switch op {
	case OpAdd:
		return bpfADD, nil
	case OpSub:
		return bpfSUB, nil
	case OpMul:
		return bpfMUL, nil
	case OpDiv:
		return bpfDIV, nil
	case OpMod:
		return bpfMOD, nil
	case OpOr:
		return bpfOR, nil
	case OpAnd:
		return bpfAND, nil
	case OpShl:
		return bpfLSH, nil
	case OpSar:
		return bpfARSH, nil
	case OpXor:
		return bpfXOR, nil
	}
	return 0, fmt.Errorf("unsupported ALU opcode %d", op)
}

// alu computes dst = a op b. It works in place when dst is a register that
// b does not alias, otherwise in r5, with r4 as the scratch for b.
func (e *bpfEncoder) alu(op Opcode, dst, a, b bpfOperand) error {
	base, err := bpfALUOp(op)
	if err != nil {
		return err
	}
	// Signed division and modulo carry offset 1 (eBPF ISA v4 SDIV/SMOD).
	var off int16
	if op == OpDiv || op == OpMod {
		off = 1
	}
	work := bpfR5
	if dst.kind == bpfRegOperand {
		bAliases := b.kind == bpfRegOperand && b.reg == dst.reg
		aIsDst := a.kind == bpfRegOperand && a.reg == dst.reg
		if !bAliases || aIsDst {
			work = dst.reg
		}
	}
	if err := e.copy(bpfReg(work), a); err != nil {
		return err
	}
	if b.kind == bpfImmOperand && (op == OpShl || op == OpSar) {
		e.emit(base|bpfK, work, 0, off, int32(b.imm&63))
	} else if b.kind == bpfImmOperand && bpfFitsImm(b.imm) {
		e.emit(base|bpfK, work, 0, off, int32(b.imm))
	} else {
		e.emit(base|bpfX, work, e.intoReg(b, bpfR4), off, 0)
	}
	if work != bpfR5 {
		return nil
	}
	return e.copy(dst, bpfReg(bpfR5))
}

func bpfJumpOp(c Cond) (byte, error) {
	switch c {
	case CondEq:
		return bpfJEQ, nil
	case CondNe:
		return bpfJNE, nil
	case CondLt:
		return bpfJSLT, nil
	case CondLe:
		return bpfJSLE, nil
	case CondGt:
		return bpfJSGT, nil
	case CondGe:
		return bpfJSGE, nil
	}
	return 0, fmt.Errorf("unsupported condition %d", c)
}

// cmpJump emits a compare-and-jump taken when (a c b) holds and returns its
// instruction index. At least one of a and b must not be an immediate.
func (e *bpfEncoder) cmpJump(c Cond, a, b bpfOperand, off int16) (int, error) {
	if a.kind == bpfImmOperand {
		a, b, c = b, a, c.Swapped()
	}
	op, err := bpfJumpOp(c)
	if err != nil {
		return 0, err
	}
	left := e.intoReg(a, bpfR4)
	if b.kind == bpfImmOperand && bpfFitsImm(b.imm) {
		at := e.pos()
		e.emit(op|bpfK, left, 0, off, int32(b.imm))
		return at, nil
	}
	right := e.intoReg(b, bpfR5)
	at := e.pos()
	e.emit(op|bpfX, left, right, off, 0)
	return at, nil
}

// setcc computes dst = (a c b) ? 1 : 0. The flag is built in dst (or r4 for
// a slot) only after the compare, so dst may alias either operand.
func (e *bpfEncoder) setcc(c Cond, dst, a, b bpfOperand) error {
	if a.kind == bpfImmOperand && b.kind == bpfImmOperand {
		var flag uint64
		if c.Holds(a.imm, b.imm) {
			flag = 1
		}
		return e.copy(dst, bpfImm(flag))
	}
	if _, err := e.cmpJump(c, a, b, 2); err != nil {
		return err
	}
	out := bpfR4
	if dst.kind == bpfRegOperand {
		out = dst.reg
	}
	e.movImm(out, 0)
	e.emit(bpfJA, 0, 0, 1, 0)
	e.movImm(out, 1)
	return e.copy(dst, bpfReg(out))
}

// patchJump sets the offset of the jump at index at so it lands on the next
// instruction to be emitted.
func (e *bpfEncoder) patchJump(at int) {
	binary.LittleEndian.PutUint16(e.code[at*8+2:], uint16(e.pos()-at-1))
}

// selectValue computes dst = (a c b) ? onTrue : onFalse. eBPF has no
// conditional move, so a compare-and-jump skips over the false-arm move. The
// result is built in dst (or r4 for a slot) only after the compare, and each
// path reads just one arm, so dst may alias any operand. When an arm already
// lives in dst, the compare jumps over the single move of the other arm.
func (e *bpfEncoder) selectValue(c Cond, dst, a, b, onTrue, onFalse bpfOperand) error {
	if a.kind == bpfImmOperand && b.kind == bpfImmOperand {
		if c.Holds(a.imm, b.imm) {
			return e.copy(dst, onTrue)
		}
		return e.copy(dst, onFalse)
	}
	out := bpfReg(bpfR4)
	if dst.kind == bpfRegOperand {
		out = dst
	}
	isOut := func(op bpfOperand) bool { return op.kind == bpfRegOperand && op.reg == out.reg }
	if isOut(onFalse) && !isOut(onTrue) {
		inv, ok := c.Inverse()
		if !ok {
			return fmt.Errorf("condition %d has no inverse", c)
		}
		c, onTrue, onFalse = inv, onFalse, onTrue
	}
	taken, err := e.cmpJump(c, a, b, 0)
	if err != nil {
		return err
	}
	if err := e.copy(out, onFalse); err != nil {
		return err
	}
	if !isOut(onTrue) {
		skip := e.pos()
		e.emit(bpfJA, 0, 0, 0, 0)
		e.patchJump(taken)
		if err := e.copy(out, onTrue); err != nil {
			return err
		}
		taken = skip
	}
	e.patchJump(taken)
	return e.copy(dst, out)
}

func (e *bpfEncoder) jump(target string) {
	e.patches = append(e.patches, bpfPatch{at: e.pos(), target: target, kind: bpfPatchJump})
	e.emit(bpfJA, 0, 0, 0, 0)
}

// branchTo jumps to target unless it is the fall-through block.
func (e *bpfEncoder) branchTo(target string) {
	if target != e.nextLabel {
		e.jump(target)
	}
}

func (e *bpfEncoder) condBranch(c Cond, a, b bpfOperand, target string) error {
	at, err := e.cmpJump(c, a, b, 0)
	if err != nil {
		return err
	}
	e.patches = append(e.patches, bpfPatch{at: at, target: target, kind: bpfPatchJump})
	return nil
}

func (e *bpfEncoder) termIf(term Term) error {
	a, err := bpfValue(term.A)
	if err != nil {
		return err
	}
	c := term.Cmp
	var b bpfOperand
	if c == CondNZ {
		c, b = CondNe, bpfImm(0)
	} else if b, err = bpfValue(term.B); err != nil {
		return err
	}
	if a.kind == bpfImmOperand && b.kind == bpfImmOperand {
		if c.Holds(a.imm, b.imm) {
			e.branchTo(term.Then)
		} else {
			e.branchTo(term.Else)
		}
		return nil
	}
	if term.Then == term.Else {
		e.branchTo(term.Then)
		return nil
	}
	switch e.nextLabel {
	case term.Then:
		inv, ok := c.Inverse()
		if !ok {
			return fmt.Errorf("condition %d has no inverse", c)
		}
		return e.condBranch(inv, a, b, term.Else)
	case term.Else:
		return e.condBranch(c, a, b, term.Then)
	}
	if err := e.condBranch(c, a, b, term.Then); err != nil {
		return err
	}
	e.jump(term.Else)
	return nil
}

func (e *bpfEncoder) terminator(term Term) error {
	switch term.Kind {
	case TermBranch:
		e.branchTo(term.Then)
		return nil
	case TermIf:
		return e.termIf(term)
	case TermReturn, TermExit:
		value, err := bpfValue(term.Value)
		if err != nil {
			return err
		}
		if err := e.copy(bpfReg(bpfR0), value); err != nil {
			return err
		}
		if term.Kind == TermExit {
			return e.endProgram()
		}
		e.emit(bpfEXIT, 0, 0, 0, 0)
		return nil
	}
	return fmt.Errorf("unsupported terminator %d", term.Kind)
}

// The trap convention's sequences (bpf_calls.go); the lifter matches
// them exactly.

// trapPrologue is the first instruction of a function with a trap word:
// the entry zeroes its trap flag, a raising subprogram of params
// parameters keeps the flag's address, its argument after theirs.
func (e *bpfEncoder) trapPrologue(params int) {
	if e.entry {
		e.emit(bpfSTDW, bpfR10, 0, int16(-e.trap), 0)
		return
	}
	e.emit(bpfSTXDW, bpfR10, bpfR1+params, int16(-e.trap), 0)
}

// raise ends the program from a subprogram, its status in r0: r5 = the
// flag's address; the flag = 1; exit.
func (e *bpfEncoder) raise() {
	e.emit(bpfLDXDW, bpfR5, bpfR10, int16(-e.trap), 0)
	e.emit(bpfSTDW, bpfR5, 0, 0, 1)
	e.emit(bpfEXIT, 0, 0, 0, 0)
}

// endProgram ends the program with the status in r0: the entry exits, a
// subprogram raises.
func (e *bpfEncoder) endProgram() error {
	if e.entry {
		e.emit(bpfEXIT, 0, 0, 0, 0)
		return nil
	}
	if e.trap == 0 {
		return fmt.Errorf("a subprogram ends the program without a trap word")
	}
	e.raise()
	return nil
}

// flagAddress puts the trap flag's address in reg, the argument a
// raising callee takes after its own: the entry's is r10 − trap, a
// subprogram's its trap word.
func (e *bpfEncoder) flagAddress(reg int) {
	if e.entry {
		e.emit(bpfMOV|bpfX, reg, bpfR10, 0, 0)
		e.emit(bpfADD|bpfK, reg, 0, 0, int32(-e.trap))
		return
	}
	e.emit(bpfLDXDW, reg, bpfR10, int16(-e.trap), 0)
}

// checkRaised follows a call of a raising subprogram: r5 = the flag; if
// r5 ≠ 0 goto the function's raised return, an exit with the callee's
// status still in r0.
func (e *bpfEncoder) checkRaised() {
	e.emit(bpfLDXDW, bpfR5, bpfR10, int16(-e.trap), 0)
	if !e.entry {
		e.emit(bpfLDXDW, bpfR5, bpfR5, 0, 0)
	}
	e.raises = append(e.raises, e.pos())
	e.emit(bpfJNE|bpfK, bpfR5, 0, 0, 0)
}

// bpfArgRegs is the number of arguments an eBPF call takes (r1–r5).
const bpfArgRegs = 5

// call passes its arguments in r1–r5 as one parallel copy, and to a
// raising callee the trap flag's address after them. A runtime target of
// std::bpf (bpf_program.go) is expanded in place instead.
func (e *bpfEncoder) call(inst Inst) error {
	if inst.Target == "" {
		return fmt.Errorf("call has no target")
	}
	if strings.HasPrefix(inst.Target, bpfRuntimePrefix) {
		return e.helper(inst)
	}
	raising := e.raising[inst.Target]
	if len(inst.Args) > bpfArgRegs || raising && len(inst.Args) == bpfArgRegs {
		return limitf(CapWideCalls, "backend: eBPF calls take at most %d arguments, and a callee that may end the program (exit or trap) a trap flag besides", bpfArgRegs)
	}
	if raising && e.trap == 0 {
		return fmt.Errorf("a call of %s, which may end the program, without a trap word", inst.Target)
	}
	moves := make([]bpfMove, len(inst.Args))
	for i, arg := range inst.Args {
		op, err := bpfValue(arg)
		if err != nil {
			return err
		}
		moves[i] = bpfMove{dst: bpfReg(bpfR1 + i), src: op}
	}
	if err := e.parallelMove(moves, bpfR0); err != nil {
		return err
	}
	if raising {
		e.flagAddress(bpfR1 + len(inst.Args))
	}
	e.patches = append(e.patches, bpfPatch{at: e.pos(), target: inst.Target, kind: bpfPatchCall})
	e.emit(bpfCALL, 0, bpfPseudoCall, 0, 0)
	if raising {
		e.checkRaised()
	}
	if inst.Dst.Kind == NoValue {
		return nil
	}
	dst, err := bpfValue(inst.Dst)
	if err != nil {
		return err
	}
	return e.copy(dst, bpfReg(bpfR0))
}

func (e *bpfEncoder) instruction(inst Inst) error {
	switch inst.Op {
	case OpCall:
		return e.call(inst)
	case OpPhi:
		return fmt.Errorf("phi reached the encoder")
	case OpPrefetch:
		return nil // eBPF has no prefetch
	case OpFrameLoad, OpFrameStore, OpBlockLoad, OpBlockStore:
		return e.frameAccess(inst)
	case OpFrameAddr:
		return e.frameAddr(inst)
	case OpLoad, OpStore:
		return e.wordAccess(inst)
	}
	if isFloatOp(inst.Op) {
		return limitf(CapFloat, "backend: eBPF has no floating point")
	}
	if inst.Op == OpAtomic || inst.Op == OpSpawn || inst.Op == OpJoin {
		return limitf(CapThreads, "backend: eBPF programs have no threads or shared memory")
	}
	if inst.Op == OpFuncAddr || inst.Op == OpCallIndirect {
		return limitf(CapIndirectCalls, "backend: eBPF has no indirect calls: the verifier admits only direct bpf-to-bpf and helper calls, so no closure crosses into or out of an eBPF program")
	}
	dst, err := bpfValue(inst.Dst)
	if err != nil {
		return err
	}
	switch inst.Op {
	case OpArgv:
		return limitf(CapArgv, "backend: eBPF programs receive a context pointer, not an argument vector")
	case OpLoadParam:
		return fmt.Errorf("parameter load outside the entry block head")
	}
	a, err := bpfValue(inst.A)
	if err != nil {
		return err
	}
	if inst.Op == OpMov {
		return e.copy(dst, a)
	}
	if inst.Op == OpSelect {
		c, b := inst.Cmp, bpfImm(0)
		if c == CondNZ {
			c = CondNe
		} else if b, err = bpfValue(inst.B); err != nil {
			return err
		}
		onTrue, err := bpfValue(inst.C)
		if err != nil {
			return err
		}
		onFalse, err := bpfValue(inst.D)
		if err != nil {
			return err
		}
		return e.selectValue(c, dst, a, b, onTrue, onFalse)
	}
	b, err := bpfValue(inst.B)
	if err != nil {
		return err
	}
	if c, ok := CondOf(inst.Op); ok {
		return e.setcc(c, dst, a, b)
	}
	return e.alu(inst.Op, dst, a, b)
}

// frameAccess encodes a frame or block load or store (bpf_stack.go). A
// frame access at a constant index addresses its word from r10. Any
// other is first bounded, since the verifier admits a variable-offset
// stack access only inside a range it knows: r4 = index; if r4 > words−1
// (unsigned) goto the trap; r4 <<= 3; r4 += the base (r10, or the block's
// address, from a spill slot through r5); a stored value from a spill
// slot or a wide constant staged in r5; the access at r4 − offset (a
// block: at r4).
func (e *bpfEncoder) frameAccess(inst Inst) error {
	store := inst.Op == OpFrameStore || inst.Op == OpBlockStore
	frame := inst.Op == OpFrameLoad || inst.Op == OpFrameStore
	words := inst.C
	if store {
		words = inst.D
	}
	if words.Kind != Immediate || words.Imm == 0 || words.Imm > bpfFrameWords {
		return fmt.Errorf("%s without a constant block", inst.Op)
	}
	base, disp := bpfReg(bpfR10), 0
	if frame {
		off := inst.B.Imm
		if inst.B.Kind != Immediate || off%8 != 0 || off < 8*words.Imm || off > uint64(bpfMaxSlot+8) {
			return fmt.Errorf("%s of %d words %d bytes below r10", inst.Op, words.Imm, off)
		}
		disp = -int(off)
	} else {
		var err error
		if base, err = bpfValue(inst.B); err != nil {
			return err
		}
		if base.kind == bpfImmOperand {
			return fmt.Errorf("%s of a block at a constant address", inst.Op)
		}
	}
	index, err := bpfValue(inst.A)
	if err != nil {
		return err
	}
	value := bpfOperand{}
	if store {
		if value, err = bpfValue(inst.C); err != nil {
			return err
		}
	}
	// stage puts a stored value no instruction can name in r5.
	stage := func() {
		if store && (value.kind == bpfSlotOperand || value.kind == bpfImmOperand && !bpfFitsImm(value.imm)) {
			value = bpfReg(e.intoReg(value, bpfR5))
		}
	}
	reg := bpfR10
	if frame && index.kind == bpfImmOperand {
		if index.imm >= words.Imm {
			return fmt.Errorf("%s of word %d of a %d-word block", inst.Op, index.imm, words.Imm)
		}
		disp += 8 * int(index.imm)
		stage()
	} else {
		e.mov(bpfR4, e.intoReg(index, bpfR4))
		e.traps = append(e.traps, e.pos())
		e.emit(bpfJGT|bpfK, bpfR4, 0, 0, int32(words.Imm-1))
		e.emit(bpfLSH|bpfK, bpfR4, 0, 0, 3)
		e.emit(bpfADD|bpfX, bpfR4, e.intoReg(base, bpfR5), 0, 0)
		stage()
		reg = bpfR4
	}
	return e.access(inst, reg, disp, value)
}

// access is the load into inst's destination, or the store of value, of
// the word at reg + disp.
func (e *bpfEncoder) access(inst Inst, reg, disp int, value bpfOperand) error {
	if disp != int(int16(disp)) {
		return fmt.Errorf("%s at offset %d", inst.Op, disp)
	}
	switch inst.Op {
	case OpStore, OpFrameStore, OpBlockStore:
		if value.kind == bpfImmOperand {
			e.emit(bpfSTDW, reg, 0, int16(disp), int32(value.imm))
		} else {
			e.emit(bpfSTXDW, reg, value.reg, int16(disp), 0)
		}
		return nil
	}
	dst, err := bpfValue(inst.Dst)
	if err != nil {
		return err
	}
	to := bpfR5
	if dst.kind == bpfRegOperand {
		to = dst.reg
	}
	e.emit(bpfLDXDW, to, reg, int16(disp), 0)
	return e.copy(dst, bpfReg(to))
}

// wordAccess encodes a load or store of a constant word through an
// address a parameter received (bpf_stack.go): the access at the address
// (from a spill slot through r4) plus 8·index; a stored value from a
// spill slot or a wide constant is staged in r5 first.
func (e *bpfEncoder) wordAccess(inst Inst) error {
	if inst.B.Kind != Immediate {
		return limitf(CapHeap, "backend: eBPF programs have no heap: %s at a run-time index outside a block of the stack", inst.Op)
	}
	base, err := bpfValue(inst.A)
	if err != nil {
		return err
	}
	if base.kind == bpfImmOperand {
		return limitf(CapHeap, "backend: eBPF programs have no heap: %s at a constant address", inst.Op)
	}
	value := bpfOperand{}
	if inst.Op == OpStore {
		if value, err = bpfValue(inst.C); err != nil {
			return err
		}
		if value.kind == bpfSlotOperand || value.kind == bpfImmOperand && !bpfFitsImm(value.imm) {
			value = bpfReg(e.intoReg(value, bpfR5))
		}
	}
	return e.access(inst, e.intoReg(base, bpfR4), 8*int(int64(inst.B.Imm)), value)
}

// frameAddr encodes OpFrameAddr: mov dst, r10; add dst, −B (through r4
// into a spill slot).
func (e *bpfEncoder) frameAddr(inst Inst) error {
	if inst.B.Kind != Immediate || inst.B.Imm%8 != 0 || inst.B.Imm > uint64(bpfMaxSlot+8) {
		return fmt.Errorf("frame address %s below r10", inst.B)
	}
	dst, err := bpfValue(inst.Dst)
	if err != nil {
		return err
	}
	reg := bpfR4
	if dst.kind == bpfRegOperand {
		reg = dst.reg
	}
	e.emit(bpfMOV|bpfX, reg, bpfR10, 0, 0)
	e.emit(bpfADD|bpfK, reg, 0, 0, -int32(inst.B.Imm))
	return e.copy(dst, bpfReg(reg))
}

// bpfSpillBytes returns the size of fn's frame below r10: its frame
// blocks, its spill slots, then the scratch words its helper sequences
// need.
func bpfSpillBytes(fn Function) int {
	return bpfFrameBytes(fn) + bpfSlotBytes(fn) + 8*bpfScratchWords(fn)
}

// bpfFrameBytes is the size of fn's frame blocks: the farthest offset
// below r10 a frame access names.
func bpfFrameBytes(fn Function) int {
	bytes := 0
	for _, block := range fn.Blocks {
		for _, inst := range block.Insts {
			if (inst.Op == OpFrameLoad || inst.Op == OpFrameStore) && inst.B.Kind == Immediate {
				bytes = max(bytes, int(min(inst.B.Imm, bpfCombinedStack+8)))
			}
		}
	}
	return bytes
}

// bpfSlotBytes is the size of fn's spill slots.
func bpfSlotBytes(fn Function) int {
	top := -8
	visit := func(v Value) {
		if v.Kind == StackSlot && v.ID > top {
			top = v.ID
		}
	}
	for _, block := range fn.Blocks {
		visit(block.Term.A)
		visit(block.Term.B)
		visit(block.Term.Value)
		for _, inst := range block.Insts {
			visit(inst.Dst)
			visit(inst.A)
			visit(inst.B)
			visit(inst.C)
			visit(inst.D)
			for _, a := range inst.Args {
				visit(a)
			}
		}
	}
	return top + 8
}

// bpfScratchWords is the largest number of scratch words a helper
// sequence of fn stages.
func bpfScratchWords(fn Function) int {
	words := 0
	for _, block := range fn.Blocks {
		for _, inst := range block.Insts {
			if inst.Op == OpCall {
				words = max(words, bpfHelperScratch(inst.Target))
			}
		}
	}
	return words
}

type bpfMove struct{ dst, src bpfOperand }

// parallelMove performs moves into registers as if simultaneously: a move
// whose destination no pending move still reads goes first; a remaining
// cycle is broken by parking one destination's value in temp, a register
// no pending move reads or writes. Values are only ever moved, never
// combined (an xor exchange would be pointer arithmetic the verifier
// rejects on a context or map).
func (e *bpfEncoder) parallelMove(moves []bpfMove, temp int) error {
	pending := make([]bpfMove, 0, len(moves))
	for _, m := range moves {
		if m.dst != m.src {
			pending = append(pending, m)
		}
	}
	read := func(loc bpfOperand, skip int) bool {
		for i, m := range pending {
			if i != skip && m.src == loc {
				return true
			}
		}
		return false
	}
	for len(pending) > 0 {
		progress := false
		for i := 0; i < len(pending); i++ {
			if read(pending[i].dst, i) {
				continue
			}
			if err := e.copy(pending[i].dst, pending[i].src); err != nil {
				return err
			}
			pending = append(pending[:i], pending[i+1:]...)
			i--
			progress = true
		}
		if progress {
			continue
		}
		// Every pending move is on a cycle of registers: park the first
		// destination's value in temp, so its move can go.
		d := pending[0].dst
		e.mov(temp, d.reg)
		for i := range pending {
			if pending[i].src == d {
				pending[i].src = bpfReg(temp)
			}
		}
	}
	return nil
}

// encodeBPFFunction encodes fn of a module with trap convention traps.
func encodeBPFFunction(fn Function, prog *BPFProgram, traps bpfTraps) (bpfFuncCode, error) {
	frame := bpfFrameBytes(fn)
	e := &bpfEncoder{labels: make(map[string]int), frame: frame, scratch: frame + bpfSlotBytes(fn), prog: prog,
		entry: fn.Name == traps.entry, raising: traps.raising}
	var code bpfFuncCode
	switch {
	case len(fn.Params) > bpfArgRegs:
		return bpfFuncCode{}, limitf(CapWideCalls, "backend: eBPF calls take at most %d arguments", bpfArgRegs)
	case traps.raising[fn.Name] && len(fn.Params) == bpfArgRegs:
		return bpfFuncCode{}, limitf(CapWideCalls, "backend: eBPF calls take at most %d arguments, and a callee that may end the program (exit or trap) a trap flag besides", bpfArgRegs)
	}
	if size := traps.frameBytes(&fn); size > bpfMaxSlot+8 {
		return bpfFuncCode{}, limitf(CapLargeFrames, "backend: a frame of %d bytes exceeds the eBPF stack", size)
	}
	if traps.word(&fn) {
		e.trap = bpfSpillBytes(fn) + 8
		e.trapPrologue(len(fn.Params))
	}
	entry := &fn.Blocks[0]
	head := armParamHead(entry)
	params := make([]bpfMove, 0, head)
	for _, inst := range entry.Insts[:head] {
		dst, err := bpfValue(inst.Dst)
		if err != nil {
			return bpfFuncCode{}, err
		}
		if inst.B.Imm >= uint64(bpfArgRegs) {
			return bpfFuncCode{}, fmt.Errorf("parameter index %d out of range", inst.B.Imm)
		}
		params = append(params, bpfMove{dst: dst, src: bpfReg(bpfR1 + int(inst.B.Imm))})
	}
	// r4 is free once the cycles remain: parameters come only from r1–r5,
	// and r4 is no destination.
	if err := e.parallelMove(params, bpfR4); err != nil {
		return bpfFuncCode{}, err
	}
	for bi := range fn.Blocks {
		block := &fn.Blocks[bi]
		e.labels[block.Label] = e.pos()
		e.nextLabel = ""
		if bi+1 < len(fn.Blocks) {
			e.nextLabel = fn.Blocks[bi+1].Label
		}
		insts := block.Insts
		if bi == 0 {
			insts = insts[head:]
		}
		var lines []LineRow
		for _, inst := range insts {
			if inst.pos != 0 && (len(lines) == 0 || lines[len(lines)-1].Span != inst.pos) {
				lines = append(lines, LineRow{Offset: 8 * e.pos(), Span: inst.pos, scope: inst.scope})
			}
			if err := e.instruction(inst); err != nil {
				return bpfFuncCode{}, fmt.Errorf("%s: %w", block.Label, err)
			}
		}
		code.lines = append(code.lines, lines...)
		if err := e.terminator(block.Term); err != nil {
			return bpfFuncCode{}, fmt.Errorf("%s: %w", block.Label, err)
		}
	}
	if len(e.traps) > 0 {
		// The bounds trap of the variable-index frame and block
		// accesses.
		for _, at := range e.traps {
			if e.pos()-at-1 > 32767 {
				return bpfFuncCode{}, fmt.Errorf("backend: bpf: %s: bounds trap out of branch range", fn.Name)
			}
			e.patchJump(at)
		}
		e.movImm(bpfR0, trapExitCode)
		if err := e.endProgram(); err != nil {
			return bpfFuncCode{}, fmt.Errorf("backend: bpf: %s: %w", fn.Name, err)
		}
	}
	if len(e.raises) > 0 {
		// The return of a raised status: r0 is the callee's.
		for _, at := range e.raises {
			if e.pos()-at-1 > 32767 {
				return bpfFuncCode{}, fmt.Errorf("backend: bpf: %s: raised return out of branch range", fn.Name)
			}
			e.patchJump(at)
		}
		e.emit(bpfEXIT, 0, 0, 0, 0)
	}
	code.code, code.labels, code.patches, code.maps = e.code, e.labels, e.patches, e.maps
	return code, nil
}

// encodeBPFModule lays the functions out entry first and resolves the
// calls between them. The relocations are the map loads (RelocBPF64);
// the debug records and line rows locate the functions in the sources.
func encodeBPFModule(m *Module) ([]byte, []FuncMap, []Reloc, []FuncDebug, []LineRow, error) {
	if m == nil || len(m.Functions) == 0 {
		return nil, nil, nil, nil, nil, fmt.Errorf("backend: bpf: empty module")
	}
	funcs := append([]Function(nil), m.Functions...)
	for i := range funcs {
		if funcs[i].Name == m.Entry && i != 0 {
			funcs[0], funcs[i] = funcs[i], funcs[0]
			break
		}
	}
	if err := checkBPFCalls(funcs, m.Entry); err != nil {
		return nil, nil, nil, nil, nil, err
	}
	traps := bpfTrapsOf(funcs, m.Entry)
	indices := make(map[string]int, len(funcs))
	for i := range funcs {
		indices[funcs[i].Name] = i
	}
	encoded := make([]bpfFuncCode, len(funcs))
	for i, fn := range funcs {
		code, err := encodeBPFFunction(fn, m.BPF, traps)
		if err != nil {
			return nil, nil, nil, nil, nil, fmt.Errorf("backend: bpf: %s/%w", fn.Name, err)
		}
		encoded[i] = code
	}
	var out []byte
	var relocs []Reloc
	var lines []LineRow
	debug := make([]FuncDebug, len(encoded))
	starts := make([]int, len(encoded))
	maps := make([]FuncMap, len(encoded))
	for i := range encoded {
		starts[i] = len(out) / 8
		maps[i] = FuncMap{Name: funcs[i].Name, Start: len(out), End: len(out) + len(encoded[i].code),
			Sig: funcs[i].Signature(), Entry: funcs[i].Name == m.Entry, bpf: bpfLiftContextOf(&funcs[i], m.BPF, traps)}
		for _, b := range funcs[i].Blocks {
			maps[i].BlockStarts = append(maps[i].BlockStarts, len(out)+8*encoded[i].labels[b.Label])
		}
		debug[i] = FuncDebug{Name: funcs[i].Name, Source: funcs[i].src.name, Span: funcs[i].src.span, Outermost: maps[i].Entry}
		for _, p := range funcs[i].src.params {
			debug[i].Params = append(debug[i].Params, ParamDebug{Name: p})
		}
		for _, row := range encoded[i].lines {
			lines = append(lines, LineRow{Offset: row.Offset + len(out), Span: row.Span})
		}
		for _, p := range encoded[i].maps {
			relocs = append(relocs, Reloc{Offset: len(out) + 8*p.at, Kind: RelocBPF64, Symbol: p.target})
		}
		out = append(out, encoded[i].code...)
	}
	for fi := range encoded {
		for _, patch := range encoded[fi].patches {
			at := (starts[fi] + patch.at) * 8
			if patch.kind == bpfPatchCall {
				index, ok := indices[patch.target]
				if !ok {
					if index, ok = indices[patch.target+"$body"]; !ok {
						return nil, nil, nil, nil, nil, fmt.Errorf("backend: bpf: unresolved call %q", patch.target)
					}
				}
				rel := starts[index] - (starts[fi] + patch.at) - 1
				binary.LittleEndian.PutUint32(out[at+4:], uint32(int32(rel)))
				continue
			}
			local, ok := encoded[fi].labels[patch.target]
			if !ok {
				return nil, nil, nil, nil, nil, fmt.Errorf("backend: bpf: %s: unresolved branch %q", funcs[fi].Name, patch.target)
			}
			off := local - patch.at - 1
			if off < -32768 || off > 32767 {
				return nil, nil, nil, nil, nil, fmt.Errorf("backend: bpf: branch out of range")
			}
			binary.LittleEndian.PutUint16(out[at+2:], uint16(int16(off)))
		}
	}
	return out, maps, relocs, debug, lines, nil
}
