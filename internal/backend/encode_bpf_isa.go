package backend

// eBPF encoder for the backend IR. eBPF programs use 64-bit instructions,
// r0 for return values, r1–r5 for call arguments and r10 as the read-only
// frame pointer. Colors of the eBPF register file (bpfRegFile) are the
// register numbers; r4 and r5 are the encoder's scratch registers.
//
// Frame layout below r10: spill slot with byte offset N at -8-N.

import (
	"encoding/binary"
	"fmt"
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
)

// bpfPseudoCall in src_reg marks a bpf-to-bpf call whose imm is the
// instruction offset of the callee relative to the next instruction.
const bpfPseudoCall = 1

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
}

type bpfEncoder struct {
	code      []byte
	labels    map[string]int
	patches   []bpfPatch
	nextLabel string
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
	e.emit(bpfLDXDW, dst, bpfR10, int16(-8-slot), 0)
}

func (e *bpfEncoder) storeSlot(src, slot int) {
	e.emit(bpfSTXDW, bpfR10, src, int16(-8-slot), 0)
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
		e.emit(bpfEXIT, 0, 0, 0, 0)
		return nil
	}
	return fmt.Errorf("unsupported terminator %d", term.Kind)
}

// bpfArgRegs is the number of arguments an eBPF call takes (r1–r5).
const bpfArgRegs = 5

// call passes its arguments in r1–r5 as one parallel copy.
func (e *bpfEncoder) call(inst Inst) error {
	if inst.Target == "" {
		return fmt.Errorf("call has no target")
	}
	if len(inst.Args) > bpfArgRegs {
		return fmt.Errorf("backend: eBPF calls take at most %d arguments", bpfArgRegs)
	}
	moves := make([]bpfMove, len(inst.Args))
	for i, arg := range inst.Args {
		op, err := bpfValue(arg)
		if err != nil {
			return err
		}
		moves[i] = bpfMove{dst: bpfReg(bpfR1 + i), src: op}
	}
	if err := e.parallelMove(moves); err != nil {
		return err
	}
	e.patches = append(e.patches, bpfPatch{at: e.pos(), target: inst.Target, kind: bpfPatchCall})
	e.emit(bpfCALL, 0, bpfPseudoCall, 0, 0)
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
	}
	if isFloatOp(inst.Op) {
		return fmt.Errorf("backend: eBPF has no floating point")
	}
	if inst.Op == OpAtomic || inst.Op == OpSpawn || inst.Op == OpJoin {
		return fmt.Errorf("backend: eBPF programs have no threads or shared memory")
	}
	dst, err := bpfValue(inst.Dst)
	if err != nil {
		return err
	}
	switch inst.Op {
	case OpArgv:
		return fmt.Errorf("eBPF programs receive a context pointer, not an argument vector")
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

// bpfSpillBytes returns the size of the spill area used by fn.
func bpfSpillBytes(fn Function) int {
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
		}
	}
	return top + 8
}

type bpfMove struct{ dst, src bpfOperand }

// parallelMove performs moves into registers as if simultaneously: a move
// whose destination no pending move still reads goes first; a remaining
// cycle is broken by exchanging two registers with three xors (r4 and r5
// may be destinations, so no register is free to park a value in).
func (e *bpfEncoder) parallelMove(moves []bpfMove) error {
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
		// Every pending move is on a cycle of registers: swap the first
		// destination with its source, which then holds the
		// destination's old value.
		m := pending[0]
		d, s := m.dst.reg, m.src.reg
		e.emit(bpfXOR|bpfX, d, s, 0, 0)
		e.emit(bpfXOR|bpfX, s, d, 0, 0)
		e.emit(bpfXOR|bpfX, d, s, 0, 0)
		pending = pending[1:]
		for i := range pending {
			if pending[i].src == m.dst {
				pending[i].src = m.src
			}
		}
	}
	return nil
}

func encodeBPFFunction(fn Function) (bpfFuncCode, error) {
	e := &bpfEncoder{labels: make(map[string]int)}
	if len(fn.Params) > bpfArgRegs {
		return bpfFuncCode{}, fmt.Errorf("backend: eBPF calls take at most %d arguments", bpfArgRegs)
	}
	if spill := bpfSpillBytes(fn); spill > bpfMaxSlot+8 {
		return bpfFuncCode{}, fmt.Errorf("frame of %d bytes exceeds the eBPF stack", spill)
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
	if err := e.parallelMove(params); err != nil {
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
		for _, inst := range insts {
			if err := e.instruction(inst); err != nil {
				return bpfFuncCode{}, fmt.Errorf("%s: %w", block.Label, err)
			}
		}
		if err := e.terminator(block.Term); err != nil {
			return bpfFuncCode{}, fmt.Errorf("%s: %w", block.Label, err)
		}
	}
	return bpfFuncCode{code: e.code, labels: e.labels, patches: e.patches}, nil
}

func encodeBPFModule(m *Module) ([]byte, []FuncMap, error) {
	if m == nil || len(m.Functions) == 0 {
		return nil, nil, fmt.Errorf("backend: bpf: empty module")
	}
	funcs := append([]Function(nil), m.Functions...)
	for i := range funcs {
		if funcs[i].Name == m.Entry && i != 0 {
			funcs[0], funcs[i] = funcs[i], funcs[0]
			break
		}
	}
	indices := make(map[string]int, len(funcs))
	for i := range funcs {
		indices[funcs[i].Name] = i
	}
	encoded := make([]bpfFuncCode, len(funcs))
	for i, fn := range funcs {
		code, err := encodeBPFFunction(fn)
		if err != nil {
			return nil, nil, fmt.Errorf("backend: bpf: %s/%w", fn.Name, err)
		}
		encoded[i] = code
	}
	var out []byte
	starts := make([]int, len(encoded))
	maps := make([]FuncMap, len(encoded))
	for i := range encoded {
		starts[i] = len(out) / 8
		maps[i] = FuncMap{Name: funcs[i].Name, Start: len(out), End: len(out) + len(encoded[i].code),
			Sig: funcs[i].Signature(), Entry: funcs[i].Name == m.Entry}
		for _, b := range funcs[i].Blocks {
			maps[i].BlockStarts = append(maps[i].BlockStarts, len(out)+8*encoded[i].labels[b.Label])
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
						return nil, nil, fmt.Errorf("backend: bpf: unresolved call %q", patch.target)
					}
				}
				rel := starts[index] - (starts[fi] + patch.at) - 1
				binary.LittleEndian.PutUint32(out[at+4:], uint32(int32(rel)))
				continue
			}
			local, ok := encoded[fi].labels[patch.target]
			if !ok {
				return nil, nil, fmt.Errorf("backend: bpf: %s: unresolved branch %q", funcs[fi].Name, patch.target)
			}
			off := local - patch.at - 1
			if off < -32768 || off > 32767 {
				return nil, nil, fmt.Errorf("backend: bpf: branch out of range")
			}
			binary.LittleEndian.PutUint16(out[at+2:], uint16(int16(off)))
		}
	}
	return out, maps, nil
}
