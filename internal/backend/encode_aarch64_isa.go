package backend

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"
	"strings"
)

// AAPCS64 register numbers used by the encoder. Colors of the AArch64
// register file (armRegFile) are these numbers. x8, x16 and x17 are the
// encoder's scratch registers and are never allocated.
const (
	armX0  = 0
	armX1  = 1
	armX2  = 2
	armX8  = 8
	armX9  = 9
	armX10 = 10
	armX16 = 16
	armX17 = 17
	armX19 = 19
	armX26 = 26 // profile counters (instrumented programs)
	armX27 = 27 // arena limit (allocating programs)
	armX28 = 28 // arena pointer (allocating programs)
	armX30 = 30
	armXZR = 31
	armSP  = 31
	armV0  = 32 // color of SIMD&FP register v0 (dn is color armV0+n)
)

const (
	armMaxFrame             = 16 * 4095 // SUB/ADD (immediate) with the lsl #12 form
	armMaxSlotOffset        = 8 * 4095  // LDR/STR (unsigned immediate) reach
	armNOP           uint32 = 0xd503201f
	armRet           uint32 = 0xd65f03c0
	armBR            uint32 = 0xd61f0000 // br xn (n in bits 9:5): an indirect tail call
	armSVC           uint32 = 0xd4000001
	armBRK           uint32 = 0xd4200000
	armCondNE        uint32 = 1
	armCondVS        uint32 = 6
)

type armOperandKind uint8

const (
	armNone armOperandKind = iota
	armReg
	armImm
	armSlot
	armStack // [sp, #off]: an incoming or outgoing stack argument
	armFP    // SIMD&FP register d<reg> holding a binary64
)

type armOperand struct {
	kind armOperandKind
	reg  int
	imm  uint64
	slot int // spill slot (armSlot) or sp offset (armStack)
}

func armImmOperand(v uint64) armOperand { return armOperand{kind: armImm, imm: v} }
func armRegOperand(reg int) armOperand  { return armOperand{kind: armReg, reg: reg} }

func armOperandOf(v Value) (armOperand, error) {
	switch v.Kind {
	case NoValue:
		return armOperand{kind: armNone}, nil
	case VReg:
		if v.ID < 0 || v.ID > 63 || armRegFile.avail&(1<<uint(v.ID)) == 0 {
			return armOperand{}, fmt.Errorf("backend: color %d is not an allocatable register", v.ID)
		}
		if v.ID >= armV0 {
			return armOperand{kind: armFP, reg: v.ID - armV0}, nil
		}
		return armRegOperand(v.ID), nil
	case Immediate:
		return armImmOperand(v.Imm), nil
	case StackSlot:
		if v.ID < 0 {
			return armOperand{}, fmt.Errorf("backend: invalid stack slot %d", v.ID)
		}
		return armOperand{kind: armSlot, slot: v.ID}, nil
	default:
		return armOperand{}, fmt.Errorf("backend: unsupported operand kind %d", v.Kind)
	}
}

type armPatchKind uint8

const (
	armPatchBranch26 armPatchKind = iota // B/BL: 26-bit PC-relative word offset
	armPatchCond19                       // B.cond/CBZ/CBNZ: 19-bit PC-relative word offset
)

type armPatch struct {
	at     int // word offset inside the function
	target string
	kind   armPatchKind
}

type armFuncCode struct {
	name     string
	code     []uint32
	labels   map[string]int // block and local labels, in words
	patches  []armPatch
	slotBase int       // offset of spill slot 0 from sp (slotOffset)
	debug    FuncDebug // function-relative offsets
	lines    []LineRow // function-relative offsets
}

// encodeArm64Module emits AArch64 machine code for m. The entry function is
// placed first so the result can be used directly as an executable text
// segment. All code is emitted deterministically; unresolved or out-of-range
// branch targets are reported as errors.
func encodeArm64Module(m *Module) ([]byte, []FuncMap, []Reloc, []FuncDebug, []LineRow, error) {
	if m == nil {
		return nil, nil, nil, nil, nil, fmt.Errorf("backend: nil module")
	}
	if len(m.Functions) == 0 {
		return nil, nil, nil, nil, nil, fmt.Errorf("backend: module has no functions")
	}
	if m.Target != "" && m.Target != AArch64 {
		return nil, nil, nil, nil, nil, fmt.Errorf("backend: unsupported target %q for ARM64 encoder", m.Target)
	}

	funcs := make([]Function, len(m.Functions))
	copy(funcs, m.Functions)
	if m.Entry != "" { // a library object has no entry
		found := false
		for i, fn := range funcs {
			if fn.Name == m.Entry {
				if i != 0 {
					funcs[0], funcs[i] = funcs[i], funcs[0]
				}
				found = true
				break
			}
		}
		if !found {
			return nil, nil, nil, nil, nil, fmt.Errorf("backend: entry function %q not found", m.Entry)
		}
	}

	seen := make(map[string]bool, len(funcs))
	for _, fn := range funcs {
		if fn.Name == "" {
			return nil, nil, nil, nil, nil, fmt.Errorf("backend: function has no name")
		}
		if seen[fn.Name] {
			return nil, nil, nil, nil, nil, fmt.Errorf("backend: duplicate function %q", fn.Name)
		}
		seen[fn.Name] = true
	}

	encoded := make([]armFuncCode, 0, len(funcs))
	env := m.env()
	for _, fn := range funcs {
		code, err := encodeArm64Function(fn, fn.Name == m.Entry && m.Entry != "", env)
		if err != nil {
			return nil, nil, nil, nil, nil, err
		}
		encoded = append(encoded, code)
	}

	out := make([]byte, 0)
	starts := make(map[string]int, len(encoded))
	byName := make(map[string]armFuncCode, len(encoded))
	maps := make([]FuncMap, 0, len(encoded))
	debug := make([]FuncDebug, 0, len(encoded))
	var lines []LineRow
	for i, ef := range encoded {
		for len(out)%16 != 0 {
			out = appendWordLE(out, armNOP)
		}
		starts[ef.name] = len(out)
		byName[ef.name] = ef
		fm := FuncMap{Name: ef.name, Start: len(out), End: len(out) + 4*len(ef.code), SlotBase: int32(ef.slotBase), Sig: funcs[i].Signature(),
			Entry: funcs[i].Name == m.Entry && m.Entry != "", Heap: m.Heap}
		for _, b := range funcs[i].Blocks {
			fm.BlockStarts = append(fm.BlockStarts, len(out)+4*ef.labels[b.Label])
		}
		maps = append(maps, fm)
		dbg := ef.debug
		shiftDebug(&dbg, len(out))
		debug = append(debug, dbg)
		for _, row := range ef.lines {
			lines = append(lines, LineRow{Offset: row.Offset + len(out), Span: row.Span})
		}
		for _, w := range ef.code {
			out = appendWordLE(out, w)
		}
	}

	var relocs []Reloc
	for fi, ef := range encoded {
		for _, patch := range ef.patches {
			at := starts[ef.name] + patch.at*4
			if armRecord(&maps[fi], patch, at) {
				continue
			}
			if r, ok := armModuleReloc(m, &maps[fi], patch, at); ok {
				relocs = append(relocs, r)
				continue
			}
			target, err := resolveArm64Target(patch.target, ef, starts, byName)
			if err != nil {
				return nil, nil, nil, nil, nil, fmt.Errorf("backend: function %s: %w", ef.name, err)
			}
			if err := patchArm64Word(out, at, target, patch.kind); err != nil {
				return nil, nil, nil, nil, nil, fmt.Errorf("backend: function %s: %w", ef.name, err)
			}
		}
	}
	return out, maps, relocs, debug, lines, nil
}

func appendWordLE(dst []byte, w uint32) []byte {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], w)
	return append(dst, b[:]...)
}

func resolveArm64Target(target string, fn armFuncCode, starts map[string]int, byName map[string]armFuncCode) (int, error) {
	if target == "" {
		return 0, fmt.Errorf("empty branch target")
	}
	if off, ok := fn.labels[target]; ok {
		return starts[fn.name] + off*4, nil
	}
	if off, ok := starts[target]; ok {
		return off, nil
	}
	if off, ok := starts[target+"$body"]; ok {
		return off, nil
	}
	if i := strings.LastIndex(target, ":"); i >= 0 {
		fnName, label := target[:i], target[i+1:]
		if off, ok := starts[fnName]; ok {
			if callee, ok := byName[fnName]; ok {
				if local, ok := callee.labels[label]; ok {
					return off + local*4, nil
				}
			}
		}
	}
	return 0, fmt.Errorf("unresolved label %q", target)
}

// patchArm64Word patches one relocation in a fully assembled text segment.
// at and target are byte offsets; branch offsets are measured in instructions.
func patchArm64Word(out []byte, at, target int, kind armPatchKind) error {
	if at < 0 || at+4 > len(out) {
		return fmt.Errorf("malformed relocation at %d", at)
	}
	word := binary.LittleEndian.Uint32(out[at:])
	delta := int64(target) - int64(at)
	switch kind {
	case armPatchBranch26:
		if delta%4 != 0 {
			return fmt.Errorf("unaligned branch target")
		}
		off := delta / 4
		if off < -(1<<25) || off > (1<<25)-1 {
			return fmt.Errorf("branch out of range (%d instructions)", off)
		}
		word = (word &^ 0x03ffffff) | (uint32(off) & 0x03ffffff)
	case armPatchCond19:
		if delta%4 != 0 {
			return fmt.Errorf("unaligned conditional branch target")
		}
		off := delta / 4
		if off < -(1<<18) || off > (1<<18)-1 {
			return fmt.Errorf("conditional branch out of range (%d instructions)", off)
		}
		const mask = uint32(0x7ffff) << 5
		word = (word &^ mask) | ((uint32(off) & 0x7ffff) << 5)
	default:
		return fmt.Errorf("unsupported relocation kind %d", kind)
	}
	binary.LittleEndian.PutUint32(out[at:], word)
	return nil
}

type armEncoder struct {
	fn      Function
	isEntry bool
	cpu     Features
	frame   int
	// popBytes are the stack parameters the function pops on return
	// (regFile.popped): its CFA is sp + popBytes at entry.
	popBytes   int
	out        int   // outgoing stack-argument bytes at the bottom of the frame
	saved      []int // registers the prologue saves, from sp+out upwards
	slotBase   int   // offset of spill slot 0 from sp
	argvBase   int   // entry only: offset of argc from sp
	code       []uint32
	labels     map[string]int
	patches    []armPatch
	nextLabel  string
	localCount int
	sigs       map[string]Signature // every callee's calling convention
	// freestanding: halt, write and the arena come from the startup
	// object (freestanding.go).
	freestanding bool
	threadAreas  bool // spawn gives the child a TLS area (concurrency.go)
	flush        bool // exits write the pending output first (io.go)
	// heap and profile: the module reserves the arena registers and the
	// profile base, which a C boundary hands over (cabi_aarch64.go).
	heap, profile bool
	dbg           funcDebug
	overflow      string // label of the overflow exit, once a check needs it
}

func encodeArm64Function(fn Function, isEntry bool, env moduleEnv) (armFuncCode, error) {
	var extra []int
	if fn.C != nil {
		extra = cArenaColors(AArch64, env.heap, env.profileBytes > 0)
	}
	layout, err := armFrameFor(fn, isEntry, env.freestanding, env.sigs, extra)
	if err != nil {
		return armFuncCode{}, fmt.Errorf("backend: %s: %w", fn.Name, err)
	}
	e := &armEncoder{
		fn:       fn,
		isEntry:  isEntry,
		cpu:      env.cpu,
		frame:    layout.frame,
		out:      layout.out,
		saved:    layout.saved,
		slotBase: layout.slotBase,
		argvBase: layout.frame,
		labels:   make(map[string]int),
		sigs:     env.sigs,

		freestanding: env.freestanding,
		flush:        env.flush && !isRuntimeFunction(fn.Name),
		heap:         env.heap,
		profile:      env.profileBytes > 0,
		threadAreas:  env.threadAreas,
	}
	if !isEntry {
		e.popBytes = 8 * armRegFile.popped(fn.Signature())
	}
	if isEntry && !env.freestanding {
		// Before anything else: a stack overflow anywhere in the program
		// must find the handler installed.
		e.installStackGuard()
	}
	if isEntry && env.heap {
		// x28 is the arena pointer and x27 its limit for the whole run
		// (callee-saved registers the allocator never assigns); profile
		// counters take the arena's start, which x26 keeps.
		e.mapArena()
		if env.profileBytes > 0 {
			e.emitMovReg(armX26, armX28)
			e.emitMovImm(armX16, uint64(env.profileBytes))
			e.emitAddReg(armX28, armX28, armX16)
		}
	}
	e.dbg.line(0, fn.src.span, 0)
	if err := e.prologue(); err != nil {
		return armFuncCode{}, fmt.Errorf("backend: %s: %w", fn.Name, err)
	}
	for bi := range fn.Blocks {
		blk := &fn.Blocks[bi]
		e.labels[blk.Label] = len(e.code)
		if bi+1 < len(fn.Blocks) {
			e.nextLabel = fn.Blocks[bi+1].Label
		} else {
			e.nextLabel = ""
		}
		first := 0
		if bi == 0 {
			first = armParamHead(blk) // moved into place by the prologue
		}
		tail := tailJump(&e.fn, e.isEntry, e.sigs, blk)
		for ii := first; ii < len(blk.Insts); ii++ {
			inst := blk.Insts[ii]
			e.dbg.point(4*len(e.code), bi, ii)
			e.dbg.line(4*len(e.code), inst.pos, inst.scope)
			var err error
			if tail && ii == len(blk.Insts)-1 {
				err = e.tailCall(inst)
			} else {
				err = e.instruction(inst)
			}
			if err != nil {
				return armFuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
		}
		if tail {
			continue
		}
		e.dbg.point(4*len(e.code), bi, -1)
		switch blk.Term.Kind {
		case TermBranch:
			if blk.Term.Then == "" {
				return armFuncCode{}, fmt.Errorf("backend: %s/%s: missing branch target", fn.Name, blk.Label)
			}
			e.jumpUnlessNext(blk.Term.Then)
		case TermIf:
			if err := e.branch(blk.Term); err != nil {
				return armFuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
		case TermReturn:
			op, err := armOperandOf(blk.Term.Value)
			if err != nil {
				return armFuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
			if err := e.ret(op); err != nil {
				return armFuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
		case TermExit:
			op, err := armOperandOf(blk.Term.Value)
			if err != nil {
				return armFuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
			if err := e.exit(op); err != nil {
				return armFuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
		default:
			return armFuncCode{}, fmt.Errorf("backend: %s/%s: unsupported terminator %d", fn.Name, blk.Label, blk.Term.Kind)
		}
	}
	e.dbg.point(4*len(e.code), -1, -1)
	if e.overflow != "" {
		// The shared out-of-line exit of the function's checked
		// arithmetic: every b.vs/b.ne check targets it.
		e.labels[e.overflow] = len(e.code)
		if e.flush {
			e.emitBL(rtFlush)
		}
		if err := e.exit(armImmOperand(overflowExitCode)); err != nil {
			return armFuncCode{}, err
		}
	}
	fc := armFuncCode{name: fn.Name, code: e.code, labels: e.labels, patches: e.patches, slotBase: e.slotBase}
	fc.debug, fc.lines = e.dbg.finish(&fn, isEntry, env.rf, e.saved, 4*len(e.code), armDwarf,
		func(slot int) int64 { return int64(e.slotBase + slot - e.frame - e.popBytes) })
	return fc, nil
}

// armParamHead is the number of parameter loads opening the entry block.
func armParamHead(b *Block) int {
	n := 0
	for n < len(b.Insts) && b.Insts[n].Op == OpLoadParam {
		n++
	}
	return n
}

// armFrame is a function's stack frame, from sp upwards: outgoing stack
// arguments, the saved callee-saved registers (and x30 when a call
// returns into the function: overwritesLink), the spill slots. Incoming
// stack arguments lie just above it.
type armFrame struct {
	frame, out, slotBase int
	saved                []int
}

// savedCallee lists the colors in callee a function writes, in
// increasing order.
func savedCallee(fn *Function, callee uint64) []int {
	written := uint64(0)
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			if inst.Dst.Kind == VReg && inst.Dst.ID >= 0 && inst.Dst.ID < 64 {
				written |= 1 << uint(inst.Dst.ID)
			}
		}
	}
	var out []int
	for m := written & callee; m != 0; m &= m - 1 {
		out = append(out, bits.TrailingZeros64(m))
	}
	return out
}

// armFrameFor lays fn's frame out; the entry never returns, so it saves
// nothing. extra are registers saved besides the callee-saved ones fn
// writes (a function C calls saves the arena registers,
// cabi_aarch64.go).
func armFrameFor(fn Function, isEntry, freestanding bool, sigs map[string]Signature, extra []int) (armFrame, error) {
	var f armFrame
	f.out = outgoingBytes(&fn, &armRegFile, sigs)
	if !isEntry {
		// General registers (then x30), then FP registers, so pairs
		// stay within a class.
		saved := savedCallee(&fn, armRegFile.calleeSaved())
		split := 0
		for split < len(saved) && saved[split] < armV0 {
			split++
		}
		f.saved = append(f.saved, saved[:split]...)
		for _, r := range extra {
			if !slices.Contains(f.saved, r) {
				f.saved = append(f.saved, r)
			}
		}
		if overwritesLink(&fn, isEntry, freestanding, sigs) {
			f.saved = append(f.saved, armX30)
		}
		f.saved = append(f.saved, saved[split:]...)
	}
	f.slotBase = f.out + 8*len(f.saved)
	f.frame = align16(f.slotBase + spillBytes(&fn))
	if f.frame > armMaxFrame || f.slotBase > 8*255 {
		return armFrame{}, fmt.Errorf("frame %d too large", f.frame)
	}
	return f, nil
}

// prologue reserves the frame, saves the callee-saved registers the
// function writes in stp pairs, and moves the parameters (integers in
// x0–x7, floats in d0–d7, the rest above the frame) into their allocated
// locations as one parallel copy.
func (e *armEncoder) prologue() error {
	p := int64(e.popBytes)
	if p > 0 {
		// The CFA is the caller's sp after the return, which pops the
		// stack parameters.
		e.dbg.frameRow(4*len(e.code), CFIDefCFAOffset, 0, p)
	}
	if e.frame > 0 {
		if err := e.emitSubSP(e.frame); err != nil {
			return err
		}
		if hi := e.frame &^ 0xfff; hi != 0 && hi != e.frame {
			// Two subs: the first moves sp by the high part.
			e.dbg.frameRow(4*len(e.code)-4, CFIDefCFAOffset, 0, int64(hi)+p)
		}
		e.dbg.frameRow(4*len(e.code), CFIDefCFAOffset, 0, int64(e.frame)+p)
	}
	if err := e.saveRestore(false); err != nil {
		return err
	}
	for i, r := range e.saved {
		e.dbg.frameRow(4*len(e.code), CFIOffset, armDwarf(r), int64(e.out+8*i-e.frame)-p)
	}
	if e.fn.C != nil {
		e.cEnter()
	}
	e.dbg.moved = 4 * len(e.code)
	defer func() { e.dbg.prologueEnd = 4 * len(e.code) }()
	var moves []armMove
	var buf [16]int
	locs := armRegFile.argLocs(buf[:0], e.fn.Signature())
	for _, inst := range e.fn.Blocks[0].Insts[:armParamHead(&e.fn.Blocks[0])] {
		dst, err := armOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		loc := locs[inst.B.Imm]
		src := armOperand{kind: armStack, slot: e.frame + 8*(-1-loc)}
		if loc >= 0 {
			src, _ = armOperandOf(regValue(loc))
		}
		moves = append(moves, armMove{dst: dst, src: src})
	}
	return e.parallelMove(moves)
}

// saveRestore stores (or loads) the saved registers at sp+out upwards,
// pairing neighbours of one class with stp/ldp (d registers for FP
// colors).
func (e *armEncoder) saveRestore(load bool) error {
	for i := 0; i < len(e.saved); {
		off := e.out + 8*i
		r := e.saved[i]
		fp := r >= armV0
		if i+1 < len(e.saved) && (e.saved[i+1] >= armV0) == fp {
			r2 := e.saved[i+1]
			if fp {
				r, r2 = r-armV0, r2-armV0
			}
			if err := e.emitPairClass(load, fp, r, r2, armSP, off); err != nil {
				return err
			}
			i += 2
			continue
		}
		if off > armMaxSlotOffset {
			return fmt.Errorf("save offset %d out of range", off)
		}
		var base uint32
		switch {
		case fp && load:
			base, r = 0xfd400000, r-armV0 // ldr d
		case fp:
			base, r = 0xfd000000, r-armV0 // str d
		case load:
			base = 0xf9400000
		default:
			base = 0xf9000000
		}
		e.emitWord(base | uint32(off/8)<<10 | armSP<<5 | uint32(r))
		i++
	}
	return nil
}

type armMove struct{ dst, src armOperand }

func armSameLocation(a, b armOperand) bool {
	if a.kind != b.kind {
		return false
	}
	switch a.kind {
	case armReg, armFP:
		return a.reg == b.reg
	case armSlot, armStack:
		return a.slot == b.slot
	case armImm:
		return a.imm == b.imm
	}
	return false
}

// parallelMove performs all moves as if simultaneously: a move whose
// destination no pending move still reads goes first; a remaining cycle
// is broken by parking one source in x17. Memory and constants pass
// through x16.
func (e *armEncoder) parallelMove(moves []armMove) error {
	pending := make([]armMove, 0, len(moves))
	for _, m := range moves {
		if m.dst.kind != armNone && !armSameLocation(m.dst, m.src) {
			pending = append(pending, m)
		}
	}
	read := func(loc armOperand, skip int) bool {
		for i, m := range pending {
			if i != skip && armSameLocation(m.src, loc) {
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
		parked := pending[0].src
		r, err := e.intoReg(parked, armX17)
		if err != nil {
			return err
		}
		if r != armX17 {
			e.emitMovReg(armX17, r)
		}
		for i := range pending {
			if armSameLocation(pending[i].src, parked) {
				pending[i].src = armRegOperand(armX17)
			}
		}
	}
	return nil
}

// mapArena reserves the arena (see arenaReserve) and leaves its base in
// x28 and its end in x27. Linux system calls preserve every register but
// x0. Freestanding code takes the startup object's arena instead.
func (e *armEncoder) mapArena() {
	if e.freestanding {
		e.emitAddress(armX28, rtArenaStart)
		e.emitAddress(armX27, rtArenaEnd)
		return
	}
	e.emitMovImm(armX1, arenaReserve)
	loop := e.newLocalLabel()
	e.labels[loop] = len(e.code)
	e.emitMovReg(armX0, armXZR)
	e.emitMovImm(armX2, mmapProt)
	e.emitMovImm(3, mmapFlags)
	e.emitMovImm(4, ^uint64(0))
	e.emitMovReg(5, armXZR)
	e.emitMovImm(armX8, 222) // mmap
	e.emitWord(armSVC)
	ok := e.newLocalLabel()
	e.emitWord(0xb140041f) // cmn x0, #4096: carry clear for addresses, set for -4095..-1
	e.emitBCond(0x3, ok)   // b.cc ok
	e.emitWord(0xd341fc21) // lsr x1, x1, #1
	e.emitMovImm(armX9, arenaMinimum)
	e.emitCmp(armX1, armX9)
	e.emitBCond(0x2, loop) // b.hs loop
	e.emitMovImm(armX0, allocTrapCode)
	e.emitMovImm(armX8, genericExitGroup)
	e.emitWord(armSVC)
	e.labels[ok] = len(e.code)
	e.emitMovReg(armX28, armX0)
	e.emitAddReg(armX27, armX0, armX1)
}

func (e *armEncoder) newLocalLabel() string {
	e.localCount++
	return fmt.Sprintf(".Larm64-%s-%d", e.fn.Name, e.localCount)
}

func (e *armEncoder) instruction(inst Inst) error {
	dst, err := armOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	a, err := armOperandOf(inst.A)
	if err != nil {
		return err
	}
	b, err := armOperandOf(inst.B)
	if err != nil {
		return err
	}
	switch inst.Op {
	case OpMov:
		return e.copy(dst, a)
	case OpFAdd, OpFSub, OpFMul, OpFDiv, OpFSqrt, OpFEq, OpFNe, OpFLt, OpFLe, OpIntToFloat, OpFloatToInt:
		return e.float(inst, dst, a, b)
	case OpAdd, OpSub, OpMul, OpMulHi, OpUMulHi, OpAnd, OpOr, OpXor:
		return e.alu(inst.Op, dst, a, b)
	case OpAddChecked, OpSubChecked, OpMulChecked:
		return e.checked(inst.Op, dst, a, b)
	case OpShl:
		return e.shift(false, dst, a, b)
	case OpSar:
		return e.shift(true, dst, a, b)
	case OpPopcnt, OpClz, OpCtz:
		return e.bitCount(inst.Op, dst, a)
	case OpAndNot:
		return e.andNot(dst, a, b)
	case OpDiv:
		return e.divMod(true, dst, a, b)
	case OpMod:
		return e.divMod(false, dst, a, b)
	case OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
		cond, _ := CondOf(inst.Op)
		return e.setcc(cond, dst, a, b)
	case OpSelect:
		c, err := armOperandOf(inst.C)
		if err != nil {
			return err
		}
		d, err := armOperandOf(inst.D)
		if err != nil {
			return err
		}
		return e.selectValue(inst.Cmp, dst, a, b, c, d)
	case OpCall:
		return e.call(inst)
	case OpArgv:
		// The kernel leaves argc at the initial sp; the entry frame and
		// arena (argvBase bytes) sit below it.
		if err := e.emitAddImmediate(armX16, armSP, e.argvBase); err != nil {
			return err
		}
		return e.copy(dst, armRegOperand(armX16))
	case OpLoadParam:
		return fmt.Errorf("parameter load outside the entry block head")
	case OpAlloc:
		return e.alloc(dst, a)
	case OpLoad:
		return e.memory(false, a, b, dst)
	case OpStore:
		c, err := armOperandOf(inst.C)
		if err != nil {
			return err
		}
		return e.memory(true, a, b, c)
	case OpStoreByte:
		c, err := armOperandOf(inst.C)
		if err != nil {
			return err
		}
		rn, err := e.intoReg(a, armX16)
		if err != nil {
			return err
		}
		rm, err := e.intoReg(b, armX17)
		if err != nil {
			return err
		}
		rt, err := e.intoReg(c, armX8)
		if err != nil {
			return err
		}
		e.emitWord(0x38206800 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rt)) // strb wt, [xn, xm]
		return nil
	case OpLoadByte:
		rn, err := e.intoReg(a, armX16)
		if err != nil {
			return err
		}
		rm, err := e.intoReg(b, armX17)
		if err != nil {
			return err
		}
		e.emitWord(0x38606800 | uint32(rm)<<16 | uint32(rn)<<5 | armX16) // ldrb w16, [xn, xm]
		return e.copy(dst, armRegOperand(armX16))
	case OpSys:
		return e.sys(inst, dst)
	case OpProfileBase:
		return e.copy(dst, armRegOperand(armX26))
	case OpDataAddr:
		return e.dataAddr(inst, dst)
	case OpAtomic:
		return e.atomic(inst, dst)
	case OpSpawn:
		return e.spawn(inst)
	case OpJoin:
		return e.join(inst, dst)
	case OpFence:
		if inst.Target == fenceIO {
			e.addPatch(len(e.code), "", armPatchDevice)
			e.emitWord(armDMBSY) // device accesses are outside the inner shareable domain
			return nil
		}
		e.emitWord(armDMBISH)
		return nil
	case OpFuncAddr:
		return e.funcAddr(inst, dst)
	case OpCallIndirect:
		return e.callIndirect(inst, dst, a)
	case OpMMIORead:
		return e.mmioRead(inst, dst, a)
	case OpMMIOWrite:
		c, err := armOperandOf(inst.C)
		if err != nil {
			return err
		}
		return e.mmioWrite(inst, a, c)
	case OpPrefetch:
		return e.prefetch(a, b)
	case OpVector:
		return e.vector(inst)
	case OpHeapMark:
		return e.copy(dst, armRegOperand(armX28))
	case OpHeapReset:
		r, err := e.intoReg(a, armX16)
		if err != nil {
			return err
		}
		e.emitMovReg(armX28, r)
		return nil
	case OpPhi:
		return fmt.Errorf("phi reached the encoder")
	default:
		return fmt.Errorf("unsupported opcode %d", inst.Op)
	}
}

// memory loads word index of the block at base into v, or stores v there.
// Scratch: x16 base, x17 index, x8 value.
func (e *armEncoder) memory(store bool, base, index, v armOperand) error {
	rn, err := e.intoReg(base, armX16)
	if err != nil {
		return err
	}
	// An FP-class value is loaded or stored as d<rt> directly: the
	// SIMD&FP forms set bit 26 of the general ones.
	var fp uint32
	rt := armX8
	switch {
	case v.kind == armFP:
		fp, rt = 1<<26, v.reg
	case store:
		if rt, err = e.intoReg(v, armX8); err != nil {
			return err
		}
	case v.kind == armReg:
		rt = v.reg
	}
	if index.kind == armImm {
		off := int64(index.imm) * 8
		switch {
		case off >= 0 && off <= armMaxSlotOffset:
			op := uint32(0xf9400000) // LDR (unsigned offset)
			if store {
				op = 0xf9000000
			}
			e.emitWord(op | fp | uint32(off/8)<<10 | uint32(rn)<<5 | uint32(rt))
		case off >= -256 && off < 0:
			op := uint32(0xf8400000) // LDUR
			if store {
				op = 0xf8000000
			}
			e.emitWord(op | fp | uint32(off&0x1ff)<<12 | uint32(rn)<<5 | uint32(rt))
		default:
			e.emitMovImm(armX17, index.imm)
			e.registerIndexed(store, fp, rt, rn, armX17)
		}
	} else {
		rm, err := e.intoReg(index, armX17)
		if err != nil {
			return err
		}
		e.registerIndexed(store, fp, rt, rn, rm)
	}
	if !store && v.kind != armReg && v.kind != armFP {
		return e.copy(v, armRegOperand(rt))
	}
	return nil
}

// prefetch emits PRFM PLDL1KEEP for word index of the block at base,
// addressed as a load of that word would be. Scratch: x16 base, x17 index.
func (e *armEncoder) prefetch(base, index armOperand) error {
	rn, err := e.intoReg(base, armX16)
	if err != nil {
		return err
	}
	if index.kind == armImm {
		off := int64(index.imm) * 8
		switch {
		case off >= 0 && off <= armMaxSlotOffset:
			e.emitWord(armPRFMImm | uint32(off/8)<<10 | uint32(rn)<<5) // PRFM PLDL1KEEP, [Xn, #off]
			return nil
		case off >= -256 && off < 0:
			e.emitWord(armPRFUM | uint32(off&0x1ff)<<12 | uint32(rn)<<5) // PRFUM PLDL1KEEP, [Xn, #off]
			return nil
		}
		e.emitMovImm(armX17, index.imm)
		e.emitWord(armPRFMReg | uint32(armX17)<<16 | uint32(rn)<<5)
		return nil
	}
	rm, err := e.intoReg(index, armX17)
	if err != nil {
		return err
	}
	e.emitWord(armPRFMReg | uint32(rm)<<16 | uint32(rn)<<5) // PRFM PLDL1KEEP, [Xn, Xm, LSL #3]
	return nil
}

// The PLDL1KEEP prefetches (Rt = 0): unsigned scaled offset, unscaled
// signed offset, and register offset with LSL #3.
const (
	armPRFMImm = 0xf9800000
	armPRFUM   = 0xf8800000
	armPRFMReg = 0xf8a07800
)

// isARMPrefetch recognizes the encoder's PLDL1KEEP prefetches.
func isARMPrefetch(w uint32) bool {
	return w&0xffc0001f == armPRFMImm || w&0xffe00c1f == armPRFUM || w&0xffe0fc1f == armPRFMReg
}

// registerIndexed emits LDR/STR Xt, [Xn, Xm, LSL #3].
func (e *armEncoder) registerIndexed(store bool, fp uint32, rt, rn, rm int) {
	op := uint32(0xf8607800)
	if store {
		op = 0xf8207800
	}
	e.emitWord(op | fp | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rt))
}

// alloc bumps x28 by words*8 after checking words ≤ (x27 − x28)/8, exiting
// with allocTrapCode otherwise.
func (e *armEncoder) alloc(dst, words armOperand) error {
	w, err := e.intoReg(words, armX17)
	if err != nil {
		return err
	}
	e.emitSubReg(armX16, armX27, armX28)
	e.emitWord(0xd343fc00 | uint32(armX16)<<5 | uint32(armX16)) // lsr x16, x16, #3
	e.emitCmp(armX16, w)
	hs := len(e.code)
	e.emitWord(0) // b.hs past the trap (remaining ≥ words)
	if e.flush {
		e.emitBL(rtFlush)
	}
	e.emitMovImm(armX0, allocTrapCode)
	if e.freestanding {
		e.emitBL(rtHalt)
	} else {
		e.emitMovImm(armX8, genericExitGroup)
		e.emitWord(armSVC)
	}
	e.code[hs] = 0x54000000 | uint32(len(e.code)-hs)<<5 | 2
	e.emitAddShift(armX16, armX28, w, 3) // new pointer
	if err := e.copy(dst, armRegOperand(armX28)); err != nil {
		return err
	}
	e.emitMovReg(armX28, armX16)
	return nil
}

// --- emitting primitives ---

func (e *armEncoder) emitWord(w uint32) { e.code = append(e.code, w) }

func (e *armEncoder) addPatch(at int, target string, kind armPatchKind) {
	e.patches = append(e.patches, armPatch{at: at, target: target, kind: kind})
}

func (e *armEncoder) emitMovReg(rd, rs int) {
	if rd == rs {
		return
	}
	// mov xRd, xRs == orr xRd, xzr, xRs
	e.emitWord(0xaa000000 | uint32(rs)<<16 | uint32(armXZR)<<5 | uint32(rd))
}

func (e *armEncoder) emitAddReg(rd, rn, rm int) {
	e.emitWord(0x8b000000 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

// emitAddShift emits RD = RN + (RM << amount) with an LSL shift.
func (e *armEncoder) emitAddShift(rd, rn, rm, amount int) {
	e.emitWord(0x8b000000 | uint32(rm)<<16 | uint32(amount)<<10 | uint32(rn)<<5 | uint32(rd))
}

// emitOrrShift emits RD = RN | (RM << amount); used as MOV with a shift.
func (e *armEncoder) emitOrrShift(rd, rn, rm, amount int) {
	e.emitWord(0xaa000000 | uint32(rm)<<16 | uint32(amount)<<10 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitSubReg(rd, rn, rm int) {
	e.emitWord(0xcb000000 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitAndReg(rd, rn, rm int) {
	e.emitWord(0x8a000000 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitOrrReg(rd, rn, rm int) {
	e.emitWord(0xaa000000 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitEorReg(rd, rn, rm int) {
	e.emitWord(0xca000000 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitMul(rd, rn, rm int) {
	// MADD with Ra = xzr is the MUL alias.
	e.emitWord(0x9b007c00 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitSDiv(rd, rn, rm int) {
	e.emitWord(0x9ac00c00 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitMSub(rd, rn, rm, ra int) {
	e.emitWord(0x9b008000 | uint32(rm)<<16 | uint32(ra)<<10 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitShiftVar(arithRight bool, rd, rn, rm int) {
	base := uint32(0x9ac02000) // LSLV
	if arithRight {
		base = 0x9ac02800 // ASRV
	}
	e.emitWord(base | uint32(rm)<<16 | uint32(rn)<<5 | uint32(rd))
}

func (e *armEncoder) emitCmp(rn, rm int) {
	// cmp xRn, xRm == subs xzr, xRn, xRm
	e.emitWord(0xeb000000 | uint32(rm)<<16 | uint32(rn)<<5 | uint32(armXZR))
}

// emitCSet emits CSET Wd, cond as CSINC Wd, WZR, WZR, !cond. Writing Wd
// zero-extends into Xd.
func (e *armEncoder) emitCSet(rd int, cond uint32) {
	e.emitWord(0x1a9f07e0 | (cond^1)<<12 | uint32(rd))
}

func (e *armEncoder) emitB(target string) {
	at := len(e.code)
	e.emitWord(0x14000000)
	e.addPatch(at, target, armPatchBranch26)
}

// emitBCond emits B.cond with the AArch64 condition code cond.
func (e *armEncoder) emitBCond(cond uint32, target string) {
	at := len(e.code)
	e.emitWord(0x54000000 | cond)
	e.addPatch(at, target, armPatchCond19)
}

// jumpUnlessNext emits B target unless target is the next block in layout.
func (e *armEncoder) jumpUnlessNext(target string) {
	if target != e.nextLabel {
		e.emitB(target)
	}
}

func (e *armEncoder) emitBL(target string) {
	at := len(e.code)
	e.emitWord(0x94000000)
	e.addPatch(at, target, armPatchBranch26)
}

func (e *armEncoder) emitCBZ(rt int, target string, is64 bool) {
	base := uint32(0x34000000)
	if is64 {
		base = 0xb4000000
	}
	at := len(e.code)
	e.emitWord(base | uint32(rt))
	e.addPatch(at, target, armPatchCond19)
}

func (e *armEncoder) emitCBNZ(rt int, target string, is64 bool) {
	base := uint32(0x35000000)
	if is64 {
		base = 0xb5000000
	}
	at := len(e.code)
	e.emitWord(base | uint32(rt))
	e.addPatch(at, target, armPatchCond19)
}

// emitAddImmediate emits ADD Xd, Xn, #imm using the unscaled form when it fits
// and the lsl #12 form for larger multiples of 16.
// emitAddImmediate emits rd = rn + imm for 0 ≤ imm < 2²⁴ as ADD (imm12)
// with the high part shifted by 12 and the low part unshifted.
func (e *armEncoder) emitAddImmediate(rd, rn, imm int) error {
	if imm < 0 || imm >= 1<<24 {
		return fmt.Errorf("immediate %d out of range", imm)
	}
	hi, lo := imm>>12, imm&0xfff
	if hi != 0 {
		e.emitWord(0x91400000 | uint32(hi)<<10 | uint32(rn)<<5 | uint32(rd))
		rn = rd
	}
	if lo != 0 || hi == 0 {
		e.emitWord(0x91000000 | uint32(lo)<<10 | uint32(rn)<<5 | uint32(rd))
	}
	return nil
}

// emitSubSP emits sp = sp − imm (imm a multiple of 16 below 2²⁴).
func (e *armEncoder) emitSubSP(imm int) error {
	if imm < 0 || imm >= 1<<24 || imm%16 != 0 {
		return fmt.Errorf("frame %d out of range", imm)
	}
	hi, lo := imm>>12, imm&0xfff
	if hi != 0 {
		e.emitWord(0xd1400000 | uint32(hi)<<10 | uint32(armSP)<<5 | uint32(armSP))
	}
	if lo != 0 {
		e.emitWord(0xd1000000 | uint32(lo)<<10 | uint32(armSP)<<5 | uint32(armSP))
	}
	return nil
}

func (e *armEncoder) emitLoadReg(rt, rn, off int) error {
	if off < 0 || off > armMaxSlotOffset || off%8 != 0 {
		return fmt.Errorf("load offset %d out of range", off)
	}
	e.emitWord(0xf9400000 | uint32(off/8)<<10 | uint32(rn)<<5 | uint32(rt))
	return nil
}

func (e *armEncoder) emitStoreReg(rt, rn, off int) error {
	if off < 0 || off > armMaxSlotOffset || off%8 != 0 {
		return fmt.Errorf("store offset %d out of range", off)
	}
	e.emitWord(0xf9000000 | uint32(off/8)<<10 | uint32(rn)<<5 | uint32(rt))
	return nil
}

func (e *armEncoder) emitLoadByte(rt, rn, off int) error {
	if off < 0 || off > 4095 {
		return fmt.Errorf("byte load offset %d out of range", off)
	}
	e.emitWord(0x39400000 | uint32(off)<<10 | uint32(rn)<<5 | uint32(rt))
	return nil
}

func (e *armEncoder) emitPair(load bool, rt, rt2, rn, off int) error {
	return e.emitPairClass(load, false, rt, rt2, rn, off)
}

// emitPairClass emits stp/ldp of x registers, or of d registers (fp).
func (e *armEncoder) emitPairClass(load, fp bool, rt, rt2, rn, off int) error {
	if off < -256*8 || off > 255*8 || off%8 != 0 {
		return fmt.Errorf("pair offset %d out of range", off)
	}
	base := uint32(0xa9000000)
	if fp {
		base = 0x6d000000
	}
	if load {
		base |= 0x00400000
	}
	imm7 := uint32(off/8) & 0x7f
	e.emitWord(base | imm7<<15 | uint32(rt2)<<10 | uint32(rn)<<5 | uint32(rt))
	return nil
}

func (e *armEncoder) slotOffset(slot int) (int, error) {
	if slot < 0 || slot%8 != 0 {
		return 0, fmt.Errorf("invalid stack slot %d", slot)
	}
	off := e.slotBase + slot
	if off > armMaxSlotOffset || off+8 > e.frame {
		return 0, fmt.Errorf("stack slot %d outside frame", slot)
	}
	return off, nil
}

func (e *armEncoder) loadSlot(rt, slot int) error {
	off, err := e.slotOffset(slot)
	if err != nil {
		return err
	}
	return e.emitLoadReg(rt, armSP, off)
}

func (e *armEncoder) storeSlot(rt, slot int) error {
	off, err := e.slotOffset(slot)
	if err != nil {
		return err
	}
	return e.emitStoreReg(rt, armSP, off)
}

// intoReg materialises an operand. Immediates, spill slots and stack
// arguments are built in the caller-provided scratch register.
func (e *armEncoder) intoReg(op armOperand, scratch int) (int, error) {
	switch op.kind {
	case armReg:
		return op.reg, nil
	case armImm:
		e.emitMovImm(scratch, op.imm)
		return scratch, nil
	case armSlot:
		if err := e.loadSlot(scratch, op.slot); err != nil {
			return 0, err
		}
		return scratch, nil
	case armStack:
		if err := e.emitLoadReg(scratch, armSP, op.slot); err != nil {
			return 0, err
		}
		return scratch, nil
	case armFP:
		e.emitWord(0x9e660000 | uint32(op.reg)<<5 | uint32(scratch)) // fmov x, d
		return scratch, nil
	case armNone:
		return 0, fmt.Errorf("missing operand")
	default:
		return 0, fmt.Errorf("unsupported operand")
	}
}

func (e *armEncoder) copy(dst, src armOperand) error {
	if armSameLocation(dst, src) {
		return nil
	}
	if dst.kind == armFP {
		d, err := e.fpIn(src, dst.reg)
		if err != nil {
			return err
		}
		if d != dst.reg {
			e.emitWord(0x1e604000 | uint32(d)<<5 | uint32(dst.reg)) // fmov d, d
		}
		return nil
	}
	if src.kind == armFP && dst.kind == armSlot {
		off, err := e.slotOffset(dst.slot)
		if err != nil {
			return err
		}
		e.emitWord(0xfd000000 | uint32(off/8)<<10 | armSP<<5 | uint32(src.reg)) // str d
		return nil
	}
	if dst.kind == armReg {
		// Built in place: no scratch register.
		r, err := e.intoReg(src, dst.reg)
		if err != nil {
			return err
		}
		if r != dst.reg {
			e.emitMovReg(dst.reg, r)
		}
		return nil
	}
	source, err := e.intoReg(src, armX16)
	if err != nil {
		return err
	}
	switch dst.kind {
	case armSlot:
		return e.storeSlot(source, dst.slot)
	case armStack:
		return e.emitStoreReg(source, armSP, dst.slot)
	default:
		return fmt.Errorf("invalid copy destination")
	}
}

// armAddSubImmBase and armLogicalImmBase hold, per operation with an
// immediate form, the 64-bit add/sub immediate opcodes (a negated
// constant flips to the other) or the logical immediate opcode.
var armAddSubImmBase = map[Opcode][2]uint32{OpAdd: {0x91000000, 0xd1000000}, OpSub: {0xd1000000, 0x91000000}}
var armLogicalImmBase = map[Opcode]uint32{OpAnd: 0x92000000, OpOr: 0xb2000000, OpXor: 0xd2000000}

// destination returns the register an operation writes for dst (x16 for
// a spill slot, stored afterwards by finish).
func (e *armEncoder) destination(dst armOperand) (int, error) {
	switch dst.kind {
	case armReg:
		return dst.reg, nil
	case armSlot:
		return armX16, nil
	}
	return 0, fmt.Errorf("invalid destination")
}

func (e *armEncoder) finish(dst armOperand, result int) error {
	if dst.kind == armSlot {
		return e.storeSlot(result, dst.slot)
	}
	return nil
}

func (e *armEncoder) alu(op Opcode, dst, a, b armOperand) error {
	if a.kind == armImm && b.kind != armImm && isCommutative(op) {
		a, b = b, a
	}
	if b.kind == armImm && a.kind != armImm {
		if bases, ok := armAddSubImmBase[op]; ok {
			base, f, ok := bases[0], uint32(0), false
			if f, ok = armAddSubImm(b.imm); !ok {
				base = bases[1]
				f, ok = armAddSubImm(-b.imm)
			}
			if ok {
				return e.immOp(base|f, dst, a)
			}
		}
		if base, ok := armLogicalImmBase[op]; ok {
			if f, ok := armBitmask(b.imm); ok {
				return e.immOp(base|f<<10, dst, a)
			}
		}
	}
	left, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	right, err := e.intoReg(b, armX17)
	if err != nil {
		return err
	}
	var base uint32
	switch op {
	case OpAdd:
		base = 0x8b000000
	case OpSub:
		base = 0xcb000000
	case OpMul:
		base = 0x9b007c00
	case OpMulHi:
		base = 0x9b407c00 // SMULH
	case OpUMulHi:
		base = 0x9bc07c00 // UMULH
	case OpAnd:
		base = 0x8a000000
	case OpOr:
		base = 0xaa000000
	case OpXor:
		base = 0xca000000
	default:
		return fmt.Errorf("unsupported ALU opcode %d", op)
	}
	result, err := e.destination(dst)
	if err != nil {
		return err
	}
	e.emitWord(base | uint32(right)<<16 | uint32(left)<<5 | uint32(result))
	return e.finish(dst, result)
}

// immOp emits word (an immediate-form instruction without registers)
// with rn = a and rd = dst.
func (e *armEncoder) immOp(word uint32, dst, a armOperand) error {
	left, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	result, err := e.destination(dst)
	if err != nil {
		return err
	}
	e.emitWord(word | uint32(left)<<5 | uint32(result))
	return e.finish(dst, result)
}

// shift by a constant is lsl (ubfm) or asr (sbfm); by a register lslv
// or asrv, which take the count mod 64 as the IR does.
func (e *armEncoder) shift(right bool, dst, value, count armOperand) error {
	if count.kind == armImm && value.kind != armImm {
		s := uint32(count.imm & 63)
		if right {
			return e.immOp(0x9340fc00|s<<16, dst, value) // asr xd, xn, #s
		}
		return e.immOp(0xd3400000|(64-s)&63<<16|(63-s)<<10, dst, value) // lsl xd, xn, #s
	}
	vreg, err := e.intoReg(value, armX16)
	if err != nil {
		return err
	}
	creg, err := e.intoReg(count, armX17)
	if err != nil {
		return err
	}
	result, err := e.destination(dst)
	if err != nil {
		return err
	}
	e.emitShiftVar(right, result, vreg, creg)
	return e.finish(dst, result)
}

// divMod uses x8 for the quotient so the numerator and divisor can stay in the
// encoder's scratch registers while MSUB computes the remainder. OpDiv's
// operands are never a zero divisor or INT64_MIN / -1 (Build's guards or a
// proof exclude them), so SDIV alone is exact.
func (e *armEncoder) divMod(quotient bool, dst, numerator, divisor armOperand) error {
	num, err := e.intoReg(numerator, armX16)
	if err != nil {
		return err
	}
	den, err := e.intoReg(divisor, armX17)
	if err != nil {
		return err
	}
	e.emitSDiv(armX8, num, den)
	result := armX8
	if !quotient {
		// remainder = numerator - quotient * divisor
		e.emitMSub(armX16, armX8, den, num)
		result = armX16
	}
	return e.copy(dst, armRegOperand(result))
}

// overflowLabel returns the function's shared out-of-line overflow exit,
// which is emitted after the last block.
func (e *armEncoder) overflowLabel() string {
	if e.overflow == "" {
		e.overflow = e.newLocalLabel()
	}
	return e.overflow
}

// checked emits dst = a op b for a checked add, sub or mul. ADDS/SUBS set V
// on signed overflow; a product fits exactly when SMULH equals the sign of
// the low word. The check branches to the overflow exit, so the hot path
// falls through.
func (e *armEncoder) checked(op Opcode, dst, a, b armOperand) error {
	if op != OpSubChecked && a.kind == armImm && b.kind != armImm {
		a, b = b, a
	}
	if op != OpMulChecked && b.kind == armImm && a.kind != armImm {
		// adds/subs with an immediate; a negated constant flips the
		// operation, which computes the same exact result and overflows
		// exactly when it does.
		adds, subs := uint32(0xb1000000), uint32(0xf1000000)
		base, flip := adds, subs
		if op == OpSubChecked {
			base, flip = subs, adds
		}
		f, ok := armAddSubImm(b.imm)
		if !ok {
			base = flip
			f, ok = armAddSubImm(-b.imm)
		}
		if ok {
			if err := e.immOp(base|f, dst, a); err != nil {
				return err
			}
			// The store of a slot destination (ldr/str) keeps the flags.
			e.emitBCond(armCondVS, e.overflowLabel())
			return nil
		}
	}
	left, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	right, err := e.intoReg(b, armX17)
	if err != nil {
		return err
	}
	result := armX16
	if dst.kind == armReg {
		result = dst.reg
	} else if dst.kind != armSlot {
		return fmt.Errorf("invalid arithmetic destination")
	}
	switch op {
	case OpAddChecked:
		e.emitWord(0xab000000 | uint32(right)<<16 | uint32(left)<<5 | uint32(result)) // adds
		e.emitBCond(armCondVS, e.overflowLabel())
	case OpSubChecked:
		e.emitWord(0xeb000000 | uint32(right)<<16 | uint32(left)<<5 | uint32(result)) // subs
		e.emitBCond(armCondVS, e.overflowLabel())
	default:
		// The high word first: the low word may overwrite an operand.
		e.emitWord(0x9b407c00 | uint32(right)<<16 | uint32(left)<<5 | armX8) // smulh x8
		e.emitMul(result, left, right)
		e.emitWord(0xeb80fc1f | uint32(result)<<16 | armX8<<5) // cmp x8, result, asr #63
		e.emitBCond(armCondNE, e.overflowLabel())
	}
	if dst.kind == armSlot {
		return e.storeSlot(result, dst.slot)
	}
	return nil
}

// testBits emits TST a, b (ANDS XZR, a, b): the flags of a & b, with b
// a logical immediate when it is one.
func (e *armEncoder) testBits(a, b armOperand) error {
	if a.kind == armImm {
		a, b = b, a
	}
	left, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	if b.kind == armImm {
		if f, ok := armBitmask(b.imm); ok {
			e.emitWord(0xf200001f | f<<10 | uint32(left)<<5) // tst xn, #imm
			return nil
		}
	}
	right, err := e.intoReg(b, armX17)
	if err != nil {
		return err
	}
	e.emitWord(0xea00001f | uint32(right)<<16 | uint32(left)<<5) // tst xn, xm
	return nil
}

func (e *armEncoder) compare(a, b armOperand) error {
	if b.kind == armImm && a.kind != armImm {
		left, err := e.intoReg(a, armX16)
		if err != nil {
			return err
		}
		if f, ok := armAddSubImm(b.imm); ok {
			e.emitWord(0xf100001f | f | uint32(left)<<5) // cmp xn, #imm
			return nil
		}
		if f, ok := armAddSubImm(-b.imm); ok {
			e.emitWord(0xb100001f | f | uint32(left)<<5) // cmn xn, #-imm
			return nil
		}
		right, err := e.intoReg(b, armX17)
		if err != nil {
			return err
		}
		e.emitCmp(left, right)
		return nil
	}
	left, err := e.intoReg(a, armX16)
	if err != nil {
		return err
	}
	right, err := e.intoReg(b, armX17)
	if err != nil {
		return err
	}
	e.emitCmp(left, right)
	return nil
}

// armCondCode maps a signed comparison predicate to its AArch64 condition code.
func armCondCode(c Cond) (uint32, error) {
	switch c {
	case CondEq:
		return 0, nil // EQ
	case CondNe:
		return 1, nil // NE
	case CondLt:
		return 11, nil // LT
	case CondLe:
		return 13, nil // LE
	case CondGt:
		return 12, nil // GT
	case CondGe:
		return 10, nil // GE
	case CondTestZ:
		return 0, nil // EQ after TST
	case CondTestNZ:
		return 1, nil // NE after TST
	default:
		return 0, fmt.Errorf("unsupported comparison predicate %d", c)
	}
}

// setcc emits CMP a, b and CSET dst, cond.
func (e *armEncoder) setcc(cond Cond, dst, a, b armOperand) error {
	code, err := armCondCode(cond)
	if err != nil {
		return err
	}
	if err := e.compare(a, b); err != nil {
		return err
	}
	switch dst.kind {
	case armReg:
		e.emitCSet(dst.reg, code)
		return nil
	case armSlot:
		e.emitCSet(armX16, code)
		return e.storeSlot(armX16, dst.slot)
	default:
		return fmt.Errorf("invalid set destination")
	}
}

// selectValue lowers OpSelect as CMP (CMP #0 for CondNZ, TST for a bit
// test) followed by CSEL. The comparison consumes A and B before x16/x17 are reused for C and D, and
// every input is read before CSEL writes the destination, so Dst may alias
// any operand. MOVZ/MOVK and LDR leave the flags intact.
func (e *armEncoder) selectValue(cond Cond, dst, a, b, c, d armOperand) error {
	var code uint32
	if cond == CondNZ {
		left, err := e.intoReg(a, armX16)
		if err != nil {
			return err
		}
		e.emitWord(0xf100001f | uint32(left)<<5) // cmp xN, #0
		code = 1                                 // NE
	} else {
		var err error
		if code, err = armCondCode(cond); err != nil {
			return err
		}
		test := e.compare
		if cond == CondTestZ || cond == CondTestNZ {
			test = e.testBits
		}
		if err := test(a, b); err != nil {
			return err
		}
	}
	onTrue, err := e.intoReg(c, armX16)
	if err != nil {
		return err
	}
	onFalse, err := e.intoReg(d, armX17)
	if err != nil {
		return err
	}
	rd := armX16
	if dst.kind == armReg {
		rd = dst.reg
	}
	// csel xd, xn, xm, cond
	e.emitWord(0x9a800000 | uint32(onFalse)<<16 | code<<12 | uint32(onTrue)<<5 | uint32(rd))
	switch dst.kind {
	case armReg:
		return nil
	case armSlot:
		return e.storeSlot(armX16, dst.slot)
	default:
		return fmt.Errorf("invalid select destination")
	}
}

// branch lowers a TermIf. Tests against zero use CBZ/CBNZ; other predicates
// use CMP + B.cond. The branch falls through when one target is the next
// block, and a statically known outcome becomes at most one B.
func (e *armEncoder) branch(term Term) error {
	if term.Then == "" || term.Else == "" {
		return fmt.Errorf("conditional branch missing target")
	}
	a, err := armOperandOf(term.A)
	if err != nil {
		return err
	}
	b, err := armOperandOf(term.B)
	if err != nil {
		return err
	}
	cmp := term.Cmp
	if cmp != CondNZ && a.kind == armImm && b.kind == armImm {
		if cmp.Holds(a.imm, b.imm) {
			e.jumpUnlessNext(term.Then)
		} else {
			e.jumpUnlessNext(term.Else)
		}
		return nil
	}
	// Equality against zero is a zero test: CBZ/CBNZ need no CMP.
	if (cmp == CondEq || cmp == CondNe) && a.kind == armImm && a.imm == 0 {
		a, b = b, a
	}
	if (cmp == CondEq || cmp == CondNe) && b.kind == armImm && b.imm == 0 {
		return e.zeroBranch(cmp == CondEq, a, term)
	}
	if cmp == CondNZ {
		return e.zeroBranch(false, a, term)
	}
	code, err := armCondCode(cmp)
	if err != nil {
		return err
	}
	test := e.compare
	if cmp == CondTestZ || cmp == CondTestNZ {
		test = e.testBits
	}
	if err := test(a, b); err != nil {
		return err
	}
	if e.nextLabel == term.Then {
		e.emitBCond(code^1, term.Else)
		return nil
	}
	e.emitBCond(code, term.Then)
	e.jumpUnlessNext(term.Else)
	return nil
}

// zeroBranch goes to term.Then when value is zero (ifZero) or nonzero
// (!ifZero), and to term.Else otherwise.
func (e *armEncoder) zeroBranch(ifZero bool, value armOperand, term Term) error {
	if value.kind == armImm {
		if (value.imm == 0) == ifZero {
			e.jumpUnlessNext(term.Then)
		} else {
			e.jumpUnlessNext(term.Else)
		}
		return nil
	}
	reg, err := e.intoReg(value, armX16)
	if err != nil {
		return err
	}
	toThen, toElse := e.emitCBNZ, e.emitCBZ
	if ifZero {
		toThen, toElse = e.emitCBZ, e.emitCBNZ
	}
	if e.nextLabel == term.Then {
		toElse(reg, term.Else, true)
		return nil
	}
	toThen(reg, term.Then, true)
	e.jumpUnlessNext(term.Else)
	return nil
}

// call passes integer arguments in x0–x7, float ones in d0–d7 and the
// rest in the outgoing area at the bottom of the frame (placeArguments).
func (e *armEncoder) call(inst Inst) error {
	sig, ok := e.sigs[inst.Target]
	if !ok || len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("call to %q does not match its signature", inst.Target)
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	if sig.C != nil {
		e.cCallBefore()
	}
	e.emitBL(inst.Target)
	if sig.C != nil {
		e.cCallAfter(sig)
	}
	if err := e.popped(sig); err != nil {
		return err
	}
	dst, err := armOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	if dst.kind == armNone {
		return nil
	}
	result, _ := armOperandOf(regValue(armRegFile.resultColor(sig)))
	return e.copy(dst, result)
}

// placeArguments places a call's arguments by sig: the stack arguments
// are stored first, then the register arguments move into place as one
// parallel copy.
func (e *armEncoder) placeArguments(inst Inst, sig Signature) error {
	var buf [16]int
	locs := armRegFile.argLocs(buf[:0], sig)
	moves := make([]armMove, 0, len(inst.Args))
	for i, arg := range inst.Args {
		op, err := armOperandOf(arg)
		if err != nil {
			return err
		}
		if loc := locs[i]; loc < 0 {
			if err := e.copy(armOperand{kind: armStack, slot: 8 * (-1 - loc)}, op); err != nil {
				return err
			}
			continue
		}
		dst, _ := armOperandOf(regValue(locs[i]))
		moves = append(moves, armMove{dst: dst, src: op})
	}
	return e.parallelMove(moves)
}

// popped re-reserves the outgoing stack words a callee of signature sig
// popped on its return (regFile.popped): the frame keeps its size between
// calls.
func (e *armEncoder) popped(sig Signature) error {
	pops := 8 * armRegFile.popped(sig)
	if pops == 0 {
		return nil
	}
	cfa := int64(e.frame + e.popBytes)
	e.dbg.frameRow(4*len(e.code), CFIDefCFAOffset, 0, cfa-int64(pops))
	if err := e.emitSubSP(pops); err != nil {
		return err
	}
	if hi := pops &^ 0xfff; hi != 0 && hi != pops {
		e.dbg.frameRow(4*len(e.code)-4, CFIDefCFAOffset, 0, cfa-int64(pops)+int64(hi))
	}
	e.dbg.frameRow(4*len(e.code), CFIDefCFAOffset, 0, cfa)
	return nil
}

// epilogue restores the saved registers and frees the frame and the
// function's stack parameters (callee-pops).
func (e *armEncoder) epilogue() error {
	e.dbg.epilogues = append(e.dbg.epilogues, 4*len(e.code))
	if e.fn.C != nil {
		e.cLeave()
	}
	if err := e.saveRestore(true); err != nil {
		return err
	}
	return e.freeFrame(e.frame+e.popBytes, 0)
}

// freeFrame adds free to sp, after which the CFA lies cfa above it.
func (e *armEncoder) freeFrame(free int, cfa int64) error {
	if free == 0 {
		return nil
	}
	if err := e.emitAddImmediate(armSP, armSP, free); err != nil {
		return err
	}
	if lo := free & 0xfff; lo != 0 && lo != free {
		// Two adds: the first leaves the low part.
		e.dbg.frameRow(4*len(e.code)-4, CFIDefCFAOffset, 0, int64(lo)+cfa)
	}
	e.dbg.frameRow(4*len(e.code), CFIDefCFAOffset, 0, cfa)
	return nil
}

func (e *armEncoder) ret(value armOperand) error {
	if value.kind == armNone {
		value = armImmOperand(0)
	}
	result, _ := armOperandOf(regValue(armRegFile.resultColor(e.fn.Signature())))
	if err := e.copy(result, value); err != nil {
		return err
	}
	unwound := e.frame+e.popBytes > 0
	if unwound {
		e.dbg.frameRow(4*len(e.code), CFIRemember, 0, 0)
	}
	if err := e.epilogue(); err != nil {
		return err
	}
	e.emitWord(armRet)
	if unwound {
		e.dbg.frameRow(4*len(e.code), CFIRestoreState, 0, 0)
	}
	return nil
}

// tailCall makes the tail call inst a branch: the arguments are placed as
// for a call (an indirect callee's address in x17), the saved registers,
// x30 among them, restored, the callee's stack words moved up from the
// outgoing area to end where this function's stack parameters end, the
// frame freed, and b (br x17) enters the callee with this function's
// return address:
//
//	ldp/ldr ...                     ; the saved registers
//	add x8, sp, #shift              ; the callee's sp (with stack words)
//	ldr x16, [sp, #8j]              ; j = words−1 … 0
//	str x16, [x8, #8j]
//	add sp, sp, #shift
//	b callee
//
// with shift = frame + popBytes − pops (pops the bytes the callee pops),
// at least 0 as the frame holds the outgoing area: each word moves up, so
// copying from the top down never overwrites one not yet copied, and
// nothing is written below sp. A shift of 0 leaves the frame, which then
// holds nothing but the callee's stack words, for the callee to pop: the
// words stay where they are and no instruction frees the frame.
func (e *armEncoder) tailCall(inst Inst) error {
	sig, ok := callSig(e.sigs, &inst)
	if !ok || len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("call to %q does not match its signature", inst.Target)
	}
	if sig.Result != e.fn.Result {
		return fmt.Errorf("the tail call of %q returns its result in another register class", inst.Target)
	}
	var code armOperand
	if inst.Op == OpCallIndirect {
		var err error
		if code, err = armOperandOf(inst.A); err != nil {
			return err
		}
		if code.kind != armReg && code.kind != armSlot {
			return fmt.Errorf("indirect tail call through %s", inst.A)
		}
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	if inst.Op == OpCallIndirect {
		// The restored registers and the freed slots may hold the code
		// address: x17 keeps it.
		if err := e.copy(armRegOperand(armX17), code); err != nil {
			return err
		}
	}
	pops := 8 * armRegFile.popped(sig)
	shift := e.frame + e.popBytes - pops
	e.dbg.frameRow(4*len(e.code), CFIRemember, 0, 0)
	e.dbg.epilogues = append(e.dbg.epilogues, 4*len(e.code))
	if err := e.saveRestore(true); err != nil {
		return err
	}
	for _, r := range e.saved {
		e.dbg.frameRow(4*len(e.code), CFISameValue, armDwarf(r), 0)
	}
	words := 0
	if shift > 0 {
		words = armRegFile.stackArgs(sig)
	}
	if words > 0 {
		// x8 = sp + shift, the callee's sp: word j goes to [x8, #8j].
		if err := e.emitAddImmediate(armX8, armSP, shift); err != nil {
			return err
		}
	}
	for j := words - 1; j >= 0; j-- {
		if err := e.emitLoadReg(armX16, armSP, 8*j); err != nil {
			return err
		}
		if err := e.emitStoreReg(armX16, armX8, 8*j); err != nil {
			return err
		}
	}
	if err := e.freeFrame(shift, int64(pops)); err != nil {
		return err
	}
	if inst.Op == OpCallIndirect {
		e.addPatch(len(e.code), inst.Target, armPatchIndirect)
		e.emitWord(armBR | armX17<<5)
	} else {
		e.emitB(inst.Target)
	}
	e.dbg.frameRow(4*len(e.code), CFIRestoreState, 0, 0)
	return nil
}

func (e *armEncoder) exit(value armOperand) error {
	if value.kind == armNone {
		value = armImmOperand(0)
	}
	if value.kind == armImm {
		e.emitMovImm(armX0, value.imm)
	} else {
		source, err := e.intoReg(value, armX16)
		if err != nil {
			return err
		}
		e.emitMovReg(armX0, source)
	}
	e.halt()
	return nil
}

// halt ends the program with the status in x0: exit_group, or in
// freestanding code a call of the startup object's hi_halt. Neither
// returns.
func (e *armEncoder) halt() {
	if e.freestanding {
		e.emitBL(rtHalt)
		return
	}
	e.emitMovImm(armX8, genericExitGroup)
	e.emitWord(armSVC)
	e.emitWord(armBRK) // exit must not return
}

// armVectorArg is the register of a vector instruction's first invariant
// in Args (c1): they are staged in d18–d25 with the bases and broadcast
// there in place.
const armVectorArg = 18

// vector encodes OpVector with NEON, two 64-bit lanes per iteration: x9
// counts the byte offset down from 8·count; x10–x12 hold the bases (x10
// a fold's initial accumulator); v0/v1 the source lanes, v2 the
// broadcast scalar, v18–v25 the other broadcast invariants, v3/v4
// results.
func (e *armEncoder) vector(inst Inst) error {
	kind, steps, err := decodeProgram(inst.Target)
	if err != nil {
		return err
	}
	op := func(v Value) (armOperand, error) { return armOperandOf(v) }
	dstOp, err := op(inst.A)
	if err != nil {
		return err
	}
	countOp, err := op(inst.D)
	if err != nil {
		return err
	}
	// The bases and the count move into x10–x12 and x9 as one parallel
	// copy: any of them may live in another's staging register.
	var moves []armMove
	red := reduction(kind)
	if red == "" {
		moves = append(moves, armMove{dst: armRegOperand(10), src: dstOp})
	}
	usesC, usesY := kind == "fill", false
	for _, st := range steps {
		usesC = usesC || st.a == "c" || st.b == "c"
		usesY = usesY || st.a == "y" || st.b == "y"
	}
	if kind != "fill" {
		srcOp, err := op(inst.B)
		if err != nil {
			return err
		}
		moves = append(moves, armMove{dst: armRegOperand(11), src: srcOp})
	}
	if usesC || usesY {
		cOp, err := op(inst.C)
		if err != nil {
			return err
		}
		moves = append(moves, armMove{dst: armRegOperand(12), src: cOp})
	}
	moves = append(moves, armMove{dst: armRegOperand(armX9), src: countOp})
	for i, a := range inst.Args {
		argOp, err := op(a)
		if err != nil {
			return err
		}
		moves = append(moves, armMove{dst: armOperand{kind: armFP, reg: armVectorArg + i}, src: argOp})
	}
	if err := e.parallelMove(moves); err != nil {
		return err
	}
	e.emitWord(0xd3400000 | 61<<16 | 60<<10 | 9<<5 | 9) // lsl x9, x9, #3
	for i := range inst.Args {
		r := uint32(armVectorArg + i)
		e.emitWord(0x4e080400 | r<<5 | r) // dup v_r.2d, v_r.d[0]
	}
	if fd := fold(kind); fd != "" {
		return e.neonFold(inst, fd, steps, usesC, usesY)
	}
	// A reduction accumulates in v5, starting from its identity.
	neonReduce := map[string]uint32{"add": 0x4ee08400, "xor": 0x6e201c00, "or": 0x4ea01c00, "and": 0x4e201c00}
	switch red {
	case "":
	case "and":
		e.emitWord(0x6f07e7e5) // movi v5.2d, #-1
	default:
		e.emitWord(0x6f00e405) // movi v5.2d, #0
	}
	done, loop := e.newLocalLabel(), e.newLocalLabel()
	e.emitCBZ(9, done, true)
	if usesC {
		e.emitWord(0x4e080c00 | 12<<5 | 2) // dup v2.2d, x12
	}
	e.labels[loop] = len(e.code)
	e.emitWord(0xd1000000 | 16<<10 | 9<<5 | 9) // sub x9, x9, #16
	if kind != "fill" {
		e.emitWord(0x3ce06800 | 9<<16 | 11<<5 | 0) // ldr q0, [x11, x9]
	}
	if usesY {
		e.emitWord(0x3ce06800 | 9<<16 | 12<<5 | 1) // ldr q1, [x12, x9]
	}
	result := 0
	switch kind {
	case "fill":
		result = 2
	case "copy":
	default:
		if result, err = e.neonSteps(steps); err != nil {
			return err
		}
	}
	if red == "" {
		e.emitWord(0x3ca06800 | 9<<16 | 10<<5 | uint32(result)) // str q, [x10, x9]
	} else {
		e.emitWord(neonReduce[red] | uint32(result)<<16 | 5<<5 | 5) // v5 ⊕= result
	}
	e.emitCBNZ(9, loop, true)
	e.labels[done] = len(e.code)
	if red != "" {
		// Combine the two lanes and hand the result over.
		e.emitWord(0x6e0540a6)                         // ext v6.16b, v5.16b, v5.16b, #8
		e.emitWord(neonReduce[red] | 6<<16 | 5<<5 | 5) // v5 ⊕= v6
		e.emitWord(0x9e6600b0)                         // fmov x16, d5
		dst, err := armOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		return e.copy(dst, armRegOperand(armX16))
	}
	return nil
}

// neonMul64 is out.2d = a.2d · b.2d (low 64 bits per lane), which NEON
// lacks; LLVM's v2i64 lowering from 32-bit products, with v7, v16 and v17
// as scratch (unused by the surrounding vector loop):
//
//	xtn    v17.2s, a.2d           low halves of a
//	xtn    v7.2s, b.2d            low halves of b
//	rev64  v16.4s, b.4s           swap the halves of each b lane
//	mul    v16.4s, v16.4s, a.4s   lo(a)·hi(b), hi(a)·lo(b)
//	uaddlp v16.2d, v16.4s         sum the cross products per lane
//	shl    v16.2d, v16.2d, #32
//	umlal  v16.2d, v17.2s, v7.2s  + lo(a)·lo(b)
//	mov    out.16b, v16.16b
func neonMul64(a, b, out uint32) [8]uint32 {
	return [8]uint32{
		0x0ea12800 | a<<5 | 17,
		0x0ea12800 | b<<5 | 7,
		0x4ea00800 | b<<5 | 16,
		0x4ea09c00 | a<<16 | 16<<5 | 16,
		0x6ea02800 | 16<<5 | 16,
		0x4f005400 | 96<<16 | 16<<5 | 16,
		0x2ea08000 | 7<<16 | 17<<5 | 16,
		0x4ea01c00 | 16<<16 | 16<<5 | out,
	}
}
