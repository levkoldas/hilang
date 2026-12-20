package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
)

// This file implements the RV64IM backend encoder. It follows the same IR
// conventions as the x86 encoder: the entry function is emitted first, block
// labels are function-local, arguments 0–7 travel in a0–a7 and results
// come back in a0. Every instruction is one four-byte little-endian word.

// RV64 integer registers used by this encoder. Colors of the RISC-V
// register file (riscvRegFile) are these numbers; t0–t2 are the encoder's
// scratch registers and are never allocated.
const (
	riscvZero = 0
	riscvRA   = 1
	riscvSP   = 2
	riscvTP   = 4
	riscvT0   = 5
	riscvT1   = 6
	riscvT2   = 7
	riscvS0   = 8
	riscvS1   = 9
	riscvA0   = 10
	riscvA1   = 11
	riscvA2   = 12
	riscvA3   = 13
	riscvA7   = 17
	riscvS2   = 18
	riscvS9   = 25 // profile counters (instrumented programs)
	riscvS10  = 26 // arena limit (allocating programs)
	riscvS11  = 27 // arena pointer (allocating programs)
	riscvT3   = 28
	riscvT4   = 29
	riscvT5   = 30
	riscvT6   = 31
)

// Base opcodes.
const (
	riscvOpLoad    = 0x03
	riscvOpOpImm   = 0x13
	riscvOpOpImm32 = 0x1b
	riscvOpAUIPC   = 0x17
	riscvOpLUI     = 0x37
	riscvOpStore   = 0x23
	riscvOpOP      = 0x33
	riscvOpBranch  = 0x63
	riscvOpJALR    = 0x67
	riscvOpJAL     = 0x6f
	riscvOpSystem  = 0x73
)

// funct3 and funct7 selectors.
const (
	riscvF3ADD   = 0x0
	riscvF3SLL   = 0x1
	riscvF3SLT   = 0x2
	riscvF3SLTU  = 0x3
	riscvF3XOR   = 0x4
	riscvF3SRA   = 0x5
	riscvF3OR    = 0x6
	riscvF3AND   = 0x7
	riscvF3BEQ   = 0x0
	riscvF3BNE   = 0x1
	riscvF3BLT   = 0x4
	riscvF3BGE   = 0x5
	riscvF3BLTU  = 0x6
	riscvF3SRL   = 0x5 // srli: funct7 0
	riscvF3LB    = 0x0
	riscvF3LH    = 0x1
	riscvF3LW    = 0x2
	riscvF3LD    = 0x3
	riscvF3LBU   = 0x4
	riscvF3SB    = 0x0
	riscvF3SD    = 0x3
	riscvF3MUL   = 0x0
	riscvF3MULH  = 0x1
	riscvF3MULHU = 0x3
	riscvF3DIV   = 0x4
	riscvF3REM   = 0x6
	riscvF7SUB   = 0x20
	riscvF7SRA   = 0x20
	riscvF7M     = 0x01
)

const (
	riscvEcall  = 0x00000073
	riscvEbreak = 0x00100073
	riscvNop    = 0x00000013
	riscvRet    = 0x00008067 // jalr x0, 0(ra)
)

type riscvOperandKind uint8

const (
	riscvRegOperand riscvOperandKind = iota
	riscvImmOperand
	riscvSlotOperand
	riscvStackOperand // [sp + slot]: an incoming or outgoing stack argument
	riscvFPOperand    // F register f<reg> holding a binary64
)

type riscvOperand struct {
	kind riscvOperandKind
	reg  int
	imm  uint64
	slot int
}

func riscvOperandOf(v Value) (riscvOperand, error) {
	switch v.Kind {
	case VReg:
		if v.ID < 0 || v.ID > 63 || riscvRegFile.avail&(1<<uint(v.ID)) == 0 {
			return riscvOperand{}, fmt.Errorf("backend: color %d is not an allocatable riscv64 register", v.ID)
		}
		if v.ID >= riscvF0 {
			return riscvOperand{kind: riscvFPOperand, reg: v.ID - riscvF0}, nil
		}
		return riscvReg(v.ID), nil
	case Immediate:
		return riscvOperand{kind: riscvImmOperand, imm: v.Imm}, nil
	case StackSlot:
		if v.ID < 0 {
			return riscvOperand{}, fmt.Errorf("backend: invalid stack slot %d", v.ID)
		}
		return riscvOperand{kind: riscvSlotOperand, slot: v.ID}, nil
	default:
		return riscvOperand{}, fmt.Errorf("backend: unsupported operand kind %d", v.Kind)
	}
}

func riscvReg(r int) riscvOperand { return riscvOperand{kind: riscvRegOperand, reg: r} }

type riscvPatchKind uint8

const (
	riscvPatchPCRel  riscvPatchKind = iota // auipc + addi/jalr pair
	riscvPatchJump                         // jal with a 21-bit offset
	riscvPatchBranch                       // beq/bne with a 13-bit offset
	riscvPatchFarJump
)

type riscvPatch struct {
	kind   riscvPatchKind
	at     int // byte offset of the first instruction in the function
	target string
}

type riscvFuncCode struct {
	name     string
	code     []byte
	labels   map[string]int
	patches  []riscvPatch
	slotBase int
	debug    FuncDebug // function-relative offsets
	lines    []LineRow // function-relative offsets
}

// encodeRiscv64Module emits RV64IM machine code for m. The entry function is
// placed first so the result can be used directly as an ELF text segment.
func encodeRiscv64Module(m *Module) ([]byte, []FuncMap, []Reloc, []FuncDebug, []LineRow, error) {
	if m == nil {
		return nil, nil, nil, nil, nil, fmt.Errorf("backend: nil module")
	}
	if len(m.Functions) == 0 {
		return nil, nil, nil, nil, nil, fmt.Errorf("backend: module has no functions")
	}
	if m.Target != "" && m.Target != RISCV64 {
		return nil, nil, nil, nil, nil, fmt.Errorf("backend: module target %q is not riscv64", m.Target)
	}

	funcs := make([]Function, len(m.Functions))
	copy(funcs, m.Functions)
	for i, fn := range funcs {
		if fn.Name == m.Entry {
			if i != 0 {
				funcs[0], funcs[i] = funcs[i], funcs[0]
			}
			break
		}
	}

	encoded := make([]riscvFuncCode, 0, len(funcs))
	env := m.env()
	for _, fn := range funcs {
		code, err := encodeRiscv64Function(fn, fn.Name == m.Entry && m.Entry != "", env)
		if err != nil {
			return nil, nil, nil, nil, nil, err
		}
		encoded = append(encoded, code)
	}

	out := make([]byte, 0)
	starts := make(map[string]int, len(encoded))
	byName := make(map[string]riscvFuncCode, len(encoded))
	maps := make([]FuncMap, 0, len(encoded))
	debug := make([]FuncDebug, 0, len(encoded))
	var lines []LineRow
	for i, ef := range encoded {
		for len(out)%16 != 0 {
			out = append(out, 0x13, 0x00, 0x00, 0x00) // nop
		}
		starts[ef.name] = len(out)
		byName[ef.name] = ef
		fm := FuncMap{Name: ef.name, Start: len(out), End: len(out) + len(ef.code), SlotBase: int32(ef.slotBase),
			Sig: funcs[i].Signature(), Entry: funcs[i].Name == m.Entry && m.Entry != "", Heap: m.Heap}
		for _, b := range funcs[i].Blocks {
			fm.BlockStarts = append(fm.BlockStarts, len(out)+ef.labels[b.Label])
		}
		maps = append(maps, fm)
		dbg := ef.debug
		shiftDebug(&dbg, len(out))
		debug = append(debug, dbg)
		for _, row := range ef.lines {
			lines = append(lines, LineRow{Offset: row.Offset + len(out), Span: row.Span})
		}
		out = append(out, ef.code...)
	}

	var relocs []Reloc
	for fi, ef := range encoded {
		base := starts[ef.name]
		for _, patch := range ef.patches {
			if riscvRecord(&maps[fi], patch, base+patch.at) {
				continue
			}
			if rs, ok := riscvModuleRelocs(m, &maps[fi], patch, base+patch.at); ok {
				relocs = append(relocs, rs...)
				continue
			}
			target, err := resolveRiscvTarget(patch.target, ef, starts, byName)
			if err != nil {
				return nil, nil, nil, nil, nil, fmt.Errorf("backend: function %s: %w", ef.name, err)
			}
			at := base + patch.at
			switch patch.kind {
			case riscvPatchPCRel, riscvPatchFunc, riscvPatchFarJump:
				if at+8 > len(out) {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: malformed relocation in %s", ef.name)
				}
				rel := int64(target) - int64(at)
				if hi := (rel + 0x800) >> 12; hi < -(1<<19) || hi >= 1<<19 {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: branch out of range in %s", ef.name)
				}
				hi := uint32((rel+0x800)>>12) & 0xfffff
				lo := uint32(rel) & 0xfff
				word0 := binary.LittleEndian.Uint32(out[at:])
				word1 := binary.LittleEndian.Uint32(out[at+4:])
				binary.LittleEndian.PutUint32(out[at:], (word0&0xfff)|hi<<12)
				binary.LittleEndian.PutUint32(out[at+4:], (word1&0xfffff)|lo<<20)
			case riscvPatchJump:
				if at+4 > len(out) {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: malformed relocation in %s", ef.name)
				}
				rel := int64(target) - int64(at)
				if !riscvFitsJump(rel) {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: branch out of range in %s", ef.name)
				}
				word := binary.LittleEndian.Uint32(out[at:])
				binary.LittleEndian.PutUint32(out[at:], riscvPatchJumpImm(word, rel))
			case riscvPatchBranch:
				if at+4 > len(out) {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: malformed relocation in %s", ef.name)
				}
				rel := int64(target) - int64(at)
				if !riscvFitsBranch(rel) {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: branch out of range in %s", ef.name)
				}
				word := binary.LittleEndian.Uint32(out[at:])
				binary.LittleEndian.PutUint32(out[at:], riscvPatchBranchImm(word, rel))
			default:
				return nil, nil, nil, nil, nil, fmt.Errorf("backend: unknown relocation kind %d", patch.kind)
			}
		}
	}
	return out, maps, relocs, debug, lines, nil
}

func resolveRiscvTarget(target string, fn riscvFuncCode, starts map[string]int, byName map[string]riscvFuncCode) (int, error) {
	if off, ok := fn.labels[target]; ok {
		return starts[fn.name] + off, nil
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
					return off + local, nil
				}
			}
		}
	}
	return 0, fmt.Errorf("unresolved label %q", target)
}

// riscvFrameFor lays a frame out from sp upwards: outgoing stack
// arguments, the saved callee-saved registers the function writes (and ra
// when a call returns into it: overwritesLink) and extra (a function C
// calls saves the arena registers, cabi_rv64.go), the spill slots. The
// entry never returns and saves nothing.
func riscvFrameFor(fn Function, isEntry, freestanding bool, sigs map[string]Signature, extra []int) (frame, out, slotBase int, saved []int) {
	out = outgoingBytes(&fn, &riscvRegFile, sigs)
	if !isEntry {
		saved = savedCallee(&fn, riscvRegFile.calleeSaved())
		if overwritesLink(&fn, isEntry, freestanding, sigs) {
			saved = append(saved, riscvRA)
		}
		for _, r := range extra {
			if !slices.Contains(saved, r) {
				saved = append(saved, r)
			}
		}
	}
	slotBase = out + 8*len(saved)
	return align16(slotBase + spillBytes(&fn)), out, slotBase, saved
}

type riscvEncoder struct {
	fn      Function
	isEntry bool
	cpu     Features
	frame   int
	// popBytes are the stack parameters the function pops on return
	// (regFile.popped): its CFA is sp + popBytes at entry.
	popBytes  int
	out       int   // outgoing stack-argument bytes at the bottom of the frame
	saved     []int // registers the prologue saves, from sp+out upwards
	slotBase  int   // offset of spill slot 0 from sp
	argvBase  int   // entry only: offset of argc from sp
	code      []byte
	labels    map[string]int
	patches   []riscvPatch
	jumpBytes map[int]uint32
	nextLabel string
	sigs      map[string]Signature // every callee's calling convention
	// freestanding: halt, write and the arena come from the startup
	// object (freestanding.go).
	freestanding bool
	threadAreas  bool // spawn gives the child a TLS area (concurrency.go)
	flush        bool // exits write the pending output first (io.go)
	// heap and profile: the module reserves the arena registers and the
	// profile base, which a C boundary hands over (cabi_rv64.go).
	heap, profile bool
	dbg           funcDebug
}

func encodeRiscv64Function(fn Function, isEntry bool, env moduleEnv) (riscvFuncCode, error) {
	e := &riscvEncoder{fn: fn, isEntry: isEntry, cpu: env.cpu, labels: make(map[string]int), sigs: env.sigs,
		freestanding: env.freestanding, flush: env.flush && !isRuntimeFunction(fn.Name),
		heap: env.heap, profile: env.profileBytes > 0, threadAreas: env.threadAreas}
	var extra []int
	if fn.C != nil {
		extra = e.arenaRegs()
	}
	e.frame, e.out, e.slotBase, e.saved = riscvFrameFor(fn, isEntry, env.freestanding, env.sigs, extra)
	e.argvBase = e.frame
	if !isEntry {
		e.popBytes = 8 * riscvRegFile.popped(fn.Signature())
	}
	for {
		if err := e.emitFunction(env); err != nil {
			return riscvFuncCode{}, err
		}
		if !e.widenBranches() {
			break
		}
		e.code = e.code[:0]
		e.patches = e.patches[:0]
		e.dbg = funcDebug{lines: e.dbg.lines[:0], cfi: e.dbg.cfi[:0], points: e.dbg.points[:0], epilogues: e.dbg.epilogues[:0]}
	}
	e.dbg.point(len(e.code), -1, -1)
	fc := riscvFuncCode{name: fn.Name, code: e.code, labels: e.labels, patches: e.patches, slotBase: e.slotBase}
	fc.debug, fc.lines = e.dbg.finish(&fn, isEntry, env.rf, e.saved, len(e.code), riscvDwarf,
		func(slot int) int64 { return int64(e.slotBase + slot - e.frame - e.popBytes) })
	return fc, nil
}

func (e *riscvEncoder) emitFunction(env moduleEnv) error {
	fn, isEntry := &e.fn, e.isEntry
	if isEntry && !env.freestanding {
		e.installStackGuard()
	}
	if isEntry && env.heap {
		// s11 is the arena pointer and s10 its limit (callee-saved, never
		// allocated); profile counters take the arena's start, which s9
		// keeps.
		e.mapArena()
		if env.profileBytes > 0 {
			e.emitWord(riscvIType(0, riscvS11, riscvF3ADD, riscvS9, riscvOpOpImm))
			e.loadImm(riscvT0, uint64(env.profileBytes))
			e.emitWord(riscvRType(0, riscvT0, riscvS11, riscvF3ADD, riscvS11, riscvOpOP))
		}
	}
	e.dbg.line(0, fn.src.span, 0)
	if err := e.emitPrologue(); err != nil {
		return fmt.Errorf("backend: %s: %w", fn.Name, err)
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
		tail := tailJump(fn, isEntry, e.sigs, blk)
		for ii := first; ii < len(blk.Insts); ii++ {
			inst := blk.Insts[ii]
			e.dbg.point(len(e.code), bi, ii)
			e.dbg.line(len(e.code), inst.pos, inst.scope)
			var err error
			if tail && ii == len(blk.Insts)-1 {
				err = e.tailCall(inst)
			} else {
				err = e.instruction(inst)
			}
			if err != nil {
				return fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
		}
		if tail {
			continue
		}
		e.dbg.point(len(e.code), bi, -1)
		if err := e.terminator(blk.Term); err != nil {
			return fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
		}
	}
	return nil
}

func riscvFitsBranch(rel int64) bool { return rel >= -4096 && rel <= 4094 }
func riscvFitsJump(rel int64) bool   { return rel >= -1048576 && rel <= 1048574 }

func (e *riscvEncoder) widenBranches() bool {
	if len(e.code) < 4096 {
		return false
	}
	changed := false
	for i, p := range e.patches {
		if p.kind != riscvPatchBranch && p.kind != riscvPatchJump {
			continue
		}
		target, ok := e.labels[p.target]
		if !ok {
			continue
		}
		rel := int64(target - p.at)
		if p.kind == riscvPatchBranch {
			if riscvFitsBranch(rel) {
				continue
			}
			rel -= 4
		} else if riscvFitsJump(rel) {
			continue
		}
		if e.jumpBytes == nil {
			e.jumpBytes = make(map[int]uint32)
		}
		e.jumpBytes[i] = 4
		if !riscvFitsJump(rel) {
			e.jumpBytes[i] = 8
		}
		changed = true
	}
	return changed
}

// mapArena reserves the arena (see arenaReserve) and leaves its base in
// s11 and its end in s10. Linux system calls preserve every register but
// a0. Freestanding code takes the startup object's arena instead.
func (e *riscvEncoder) mapArena() {
	if e.freestanding {
		e.emitAddress(riscvS11, rtArenaStart)
		e.emitAddress(riscvS10, rtArenaEnd)
		return
	}
	e.loadImm(riscvA1, arenaReserve)
	loop := len(e.code)
	e.loadImm(riscvA0, 0)
	e.loadImm(riscvA2, mmapProt)
	e.loadImm(riscvA3, mmapFlags)
	e.loadImm(riscvA3+1, ^uint64(0))
	e.loadImm(riscvA3+2, 0)
	e.loadImm(riscvA7, 222) // mmap
	e.emitWord(riscvEcall)
	e.loadImm(riscvT0, ^uint64(4095))
	okAt := len(e.code)
	e.emitWord(riscvBType(0, riscvT0, riscvA0, riscvF3BLTU, riscvOpBranch)) // bltu a0, t0, ok
	e.emitWord(riscvIType(1, riscvA1, riscvF3SRL, riscvA1, riscvOpOpImm))   // srli a1, a1, 1
	e.loadImm(riscvT0, arenaMinimum)
	backAt := len(e.code)
	e.emitWord(riscvBType(0, riscvT0, riscvA1, riscvF3BGEU, riscvOpBranch)) // bgeu a1, t0, loop
	e.loadImm(riscvA0, allocTrapCode)
	e.loadImm(riscvA7, genericExitGroup)
	e.emitWord(riscvEcall)
	e.patchLocalBranch(okAt, len(e.code))
	e.patchLocalBranch(backAt, loop)
	e.emitWord(riscvIType(0, riscvA0, riscvF3ADD, riscvS11, riscvOpOpImm))
	e.emitWord(riscvRType(0, riscvA1, riscvA0, riscvF3ADD, riscvS10, riscvOpOP))
}

func (e *riscvEncoder) terminator(term Term) error {
	switch term.Kind {
	case TermBranch:
		return e.jumpUnlessNext(term.Then)
	case TermIf:
		return e.branch(term)
	case TermReturn:
		return e.ret(term.Value)
	case TermExit:
		return e.exit(term.Value)
	default:
		return fmt.Errorf("backend: unsupported terminator kind %d", term.Kind)
	}
}

func (e *riscvEncoder) instruction(inst Inst) error {
	switch inst.Op {
	case OpFAdd, OpFSub, OpFMul, OpFDiv, OpFSqrt, OpFEq, OpFNe, OpFLt, OpFLe, OpIntToFloat, OpFloatToInt:
		return e.float(inst)
	case OpMov:
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		return e.copy(dst, inst.A)
	case OpPopcnt, OpClz, OpCtz, OpAndNot:
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		a, err := riscvOperandOf(inst.A)
		if err != nil {
			return err
		}
		if inst.Op == OpAndNot {
			b, err := riscvOperandOf(inst.B)
			if err != nil {
				return err
			}
			return e.andNot(dst, a, b)
		}
		return e.bitCount(inst.Op, dst, a)
	case OpAdd, OpSub, OpMul, OpMulHi, OpUMulHi, OpDiv, OpMod, OpAnd, OpOr, OpXor, OpShl, OpSar:
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		a, err := riscvOperandOf(inst.A)
		if err != nil {
			return err
		}
		b, err := riscvOperandOf(inst.B)
		if err != nil {
			return err
		}
		return e.arithmetic(inst.Op, dst, a, b)
	case OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
		cond, _ := CondOf(inst.Op)
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		a, err := riscvOperandOf(inst.A)
		if err != nil {
			return err
		}
		b, err := riscvOperandOf(inst.B)
		if err != nil {
			return err
		}
		return e.set(cond, dst, a, b)
	case OpSelect:
		return e.selectValue(inst)
	case OpCall:
		return e.call(inst)
	case OpArgv:
		// The kernel leaves argc at the initial sp; the entry frame and
		// arena (argvBase bytes) sit below it.
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		e.loadImm(riscvT0, uint64(e.argvBase))
		e.emitWord(riscvRType(0, riscvT0, riscvSP, riscvF3ADD, riscvT0, riscvOpOP))
		return e.store(dst, riscvT0, riscvT1)
	case OpLoadParam:
		return fmt.Errorf("backend: parameter load outside the entry block head")
	case OpAlloc, OpLoad, OpStore, OpHeapMark, OpHeapReset:
		return e.memoryOp(inst)
	case OpFence:
		if inst.Target == fenceIO {
			e.patches = append(e.patches, riscvPatch{kind: riscvPatchDevice, at: len(e.code)})
			e.emitWord(riscvFenceIORW) // device accesses are I/O to the fence
			return nil
		}
		e.emitWord(riscvFenceRWRW)
		return nil
	case OpFuncAddr:
		return e.funcAddr(inst)
	case OpCallIndirect:
		return e.callIndirect(inst)
	case OpMMIORead:
		return e.mmioRead(inst)
	case OpMMIOWrite:
		return e.mmioWrite(inst)
	case OpPrefetch:
		return e.prefetch(inst)
	case OpVector:
		if !e.cpu.Has(FeatureV) {
			return fmt.Errorf("backend: vector instruction for a RISC-V CPU without the V extension")
		}
		return e.rvvVector(inst)
	case OpSys:
		return e.sys(inst)
	case OpAtomic:
		return e.atomic(inst)
	case OpSpawn:
		return e.spawn(inst)
	case OpJoin:
		return e.join(inst)
	case OpProfileBase:
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		return e.store(dst, riscvS9, riscvT1)
	case OpDataAddr:
		return e.dataAddr(inst)
	case OpLoadByte:
		a, err := riscvOperandOf(inst.A)
		if err != nil {
			return err
		}
		b, err := riscvOperandOf(inst.B)
		if err != nil {
			return err
		}
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		if err := e.intoReg(a, riscvT0); err != nil {
			return err
		}
		if err := e.intoReg(b, riscvT1); err != nil {
			return err
		}
		e.emitWord(riscvRType(0, riscvT1, riscvT0, riscvF3ADD, riscvT0, riscvOpOP))
		e.emitWord(riscvIType(0, riscvT0, riscvF3LBU, riscvT0, riscvOpLoad)) // lbu t0, 0(t0)
		return e.store(dst, riscvT0, riscvT1)
	case OpStoreByte:
		a, err := riscvOperandOf(inst.A)
		if err != nil {
			return err
		}
		b, err := riscvOperandOf(inst.B)
		if err != nil {
			return err
		}
		c, err := riscvOperandOf(inst.C)
		if err != nil {
			return err
		}
		if err := e.intoReg(a, riscvT0); err != nil {
			return err
		}
		if err := e.intoReg(b, riscvT1); err != nil {
			return err
		}
		e.emitWord(riscvRType(0, riscvT1, riscvT0, riscvF3ADD, riscvT0, riscvOpOP))
		if err := e.intoReg(c, riscvT2); err != nil {
			return err
		}
		e.emitWord(riscvSType(0, riscvT2, riscvT0, 0, riscvOpStore)) // sb t2, 0(t0)
		return nil
	case OpPhi:
		return fmt.Errorf("backend: phi instruction reached the riscv64 encoder")
	default:
		return fmt.Errorf("backend: unsupported opcode %d", inst.Op)
	}
}

// --- instruction emission ---

func (e *riscvEncoder) arithmetic(op Opcode, dst, a, b riscvOperand) error {
	var funct7, funct3 uint32
	immOK := true // an OP-IMM form exists
	switch op {
	case OpAdd:
		funct3 = riscvF3ADD
	case OpSub:
		funct7, funct3, immOK = riscvF7SUB, riscvF3ADD, false
	case OpMul:
		funct7, funct3, immOK = riscvF7M, riscvF3MUL, false
	case OpMulHi:
		funct7, funct3, immOK = riscvF7M, riscvF3MULH, false
	case OpUMulHi:
		funct7, funct3, immOK = riscvF7M, riscvF3MULHU, false
	case OpDiv:
		funct7, funct3, immOK = riscvF7M, riscvF3DIV, false
	case OpMod:
		funct7, funct3, immOK = riscvF7M, riscvF3REM, false
	case OpAnd:
		funct3 = riscvF3AND
	case OpOr:
		funct3 = riscvF3OR
	case OpXor:
		funct3 = riscvF3XOR
	case OpShl:
		funct3 = riscvF3SLL
	case OpSar:
		funct7, funct3 = riscvF7SRA, riscvF3SRA
	default:
		return fmt.Errorf("backend: unsupported arithmetic opcode %d", op)
	}
	left, err := e.operandReg(a, riscvT0)
	if err != nil {
		return err
	}
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	switch {
	case op == OpShl || op == OpSar:
		if b.kind == riscvImmOperand {
			// slli / srai: shamt in the low six immediate bits, srai's
			// funct6 above them.
			e.emitWord(riscvIType(funct7<<5|uint32(b.imm&63), uint32(left), funct3, uint32(rd), riscvOpOpImm))
			return e.store(dst, rd, riscvT1)
		}
	case op == OpSub && b.kind == riscvImmOperand && riscvFitsImm12(-int(int64(b.imm))) && int64(b.imm) != -2048:
		e.emitWord(riscvIType(uint32(-int64(b.imm)), uint32(left), riscvF3ADD, uint32(rd), riscvOpOpImm)) // addi rd, a, -b
		return e.store(dst, rd, riscvT1)
	case immOK && b.kind == riscvImmOperand && int64(b.imm) >= -2048 && int64(b.imm) <= 2047:
		e.emitWord(riscvIType(uint32(b.imm), uint32(left), funct3, uint32(rd), riscvOpOpImm))
		return e.store(dst, rd, riscvT1)
	}
	right, err := e.operandReg(b, riscvT2)
	if err != nil {
		return err
	}
	e.emitWord(riscvRType(funct7, uint32(right), uint32(left), funct3, uint32(rd), riscvOpOP))
	return e.store(dst, rd, riscvT1)
}

// operandReg returns a register holding op for a comparison: allocated
// registers are read in place, zero is read from x0, and anything else is
// materialised in fallback.
func (e *riscvEncoder) operandReg(op riscvOperand, fallback int) (int, error) {
	switch {
	case op.kind == riscvRegOperand:
		return op.reg, nil
	case op.kind == riscvImmOperand && op.imm == 0:
		return riscvZero, nil
	}
	if err := e.intoReg(op, fallback); err != nil {
		return 0, err
	}
	return fallback, nil
}

// set materialises (a cond b) ? 1 : 0. A register destination receives the
// result directly because every sequence reads both sources before its first
// write; other destinations go through t0.
func (e *riscvEncoder) set(cond Cond, dst, a, b riscvOperand) error {
	left, err := e.operandReg(a, riscvT1)
	if err != nil {
		return err
	}
	right, err := e.operandReg(b, riscvT2)
	if err != nil {
		return err
	}
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	inverted, err := e.condBit(cond, rd, left, right)
	if err != nil {
		return err
	}
	if inverted {
		e.emitWord(riscvIType(1, uint32(rd), riscvF3XOR, uint32(rd), riscvOpOpImm))
	}
	return e.store(dst, rd, riscvT1)
}

// condBit writes into rd either (left cond right) as 0/1 or, when inverted is
// reported, its negation, so callers pick the cheapest fix-up. CondNZ tests
// left != 0 and ignores right. Both sources are read before rd is written.
func (e *riscvEncoder) condBit(cond Cond, rd, left, right int) (inverted bool, err error) {
	r, l, d := uint32(right), uint32(left), uint32(rd)
	switch cond {
	case CondNZ:
		e.emitWord(riscvRType(0, l, riscvZero, riscvF3SLTU, d, riscvOpOP)) // snez
	case CondEq, CondNe:
		diff := l
		if right != riscvZero {
			e.emitWord(riscvRType(0, r, l, riscvF3XOR, d, riscvOpOP))
			diff = d
		}
		if cond == CondEq {
			e.emitWord(riscvIType(1, diff, riscvF3SLTU, d, riscvOpOpImm)) // seqz
		} else {
			e.emitWord(riscvRType(0, diff, riscvZero, riscvF3SLTU, d, riscvOpOP)) // snez
		}
	case CondLt:
		e.emitWord(riscvRType(0, r, l, riscvF3SLT, d, riscvOpOP))
	case CondGt:
		e.emitWord(riscvRType(0, l, r, riscvF3SLT, d, riscvOpOP))
	case CondLe:
		e.emitWord(riscvRType(0, l, r, riscvF3SLT, d, riscvOpOP)) // a > b
		return true, nil
	case CondGe:
		e.emitWord(riscvRType(0, r, l, riscvF3SLT, d, riscvOpOP)) // a < b
		return true, nil
	default:
		return false, fmt.Errorf("backend: unsupported predicate %d", cond)
	}
	return false, nil
}

// selectValue lowers dst = (a cond b) ? c : d without branches: t0 becomes an
// all-ones mask when the predicate holds, and the result is
// d ^ ((c ^ d) & mask). Every write before the last instruction targets a
// scratch register and the last one reads its sources in the same
// instruction, so dst may alias any operand.
func (e *riscvEncoder) selectValue(inst Inst) error {
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	a, err := riscvOperandOf(inst.A)
	if err != nil {
		return err
	}
	c, err := riscvOperandOf(inst.C)
	if err != nil {
		return err
	}
	d, err := riscvOperandOf(inst.D)
	if err != nil {
		return err
	}
	left, err := e.operandReg(a, riscvT1)
	if err != nil {
		return err
	}
	if e.cpu.Has(FeatureZicond) {
		return e.selectZicond(inst, dst, left, c, d)
	}
	right := riscvZero
	if inst.Cmp != CondNZ {
		b, err := riscvOperandOf(inst.B)
		if err != nil {
			return err
		}
		if right, err = e.operandReg(b, riscvT2); err != nil {
			return err
		}
	}
	inverted, err := e.condBit(inst.Cmp, riscvT0, left, right)
	if err != nil {
		return err
	}
	if inverted {
		e.emitWord(riscvIType(0xfff, riscvT0, riscvF3ADD, riscvT0, riscvOpOpImm)) // addi t0,t0,-1
	} else {
		e.emitWord(riscvRType(riscvF7SUB, riscvT0, riscvZero, riscvF3ADD, riscvT0, riscvOpOP)) // neg t0,t0
	}
	onTrue, err := e.operandReg(c, riscvT1)
	if err != nil {
		return err
	}
	onFalse, err := e.operandReg(d, riscvT2)
	if err != nil {
		return err
	}
	e.emitWord(riscvRType(0, uint32(onFalse), uint32(onTrue), riscvF3XOR, riscvT1, riscvOpOP))
	e.emitWord(riscvRType(0, riscvT0, riscvT1, riscvF3AND, riscvT1, riscvOpOP))
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	e.emitWord(riscvRType(0, uint32(onFalse), riscvT1, riscvF3XOR, uint32(rd), riscvOpOP))
	return e.store(dst, rd, riscvT1)
}

// selectZicond is selectValue with Zicond: the predicate becomes a 0/1 bit
// in t0 (or, for CondNZ, is the operand itself), czero.eqz keeps the true
// value only when it holds, czero.nez the false value only when it does
// not, and an or joins them. As in selectValue only the last instruction
// writes dst.
func (e *riscvEncoder) selectZicond(inst Inst, dst riscvOperand, left int, c, d riscvOperand) error {
	cond, inverted := left, false
	if inst.Cmp == CondNZ && left == riscvT1 { // t1 is about to hold the true value
		e.emitWord(riscvIType(0, riscvT1, riscvF3ADD, riscvT0, riscvOpOpImm)) // mv t0, t1
		cond = riscvT0
	}
	if inst.Cmp != CondNZ {
		b, err := riscvOperandOf(inst.B)
		if err != nil {
			return err
		}
		right, err := e.operandReg(b, riscvT2)
		if err != nil {
			return err
		}
		if inverted, err = e.condBit(inst.Cmp, riscvT0, left, right); err != nil {
			return err
		}
		cond = riscvT0
	}
	onTrue, err := e.operandReg(c, riscvT1)
	if err != nil {
		return err
	}
	onFalse, err := e.operandReg(d, riscvT2)
	if err != nil {
		return err
	}
	if inverted { // cond holds when the predicate does not
		onTrue, onFalse = onFalse, onTrue
	}
	e.czero(false, riscvT1, onTrue, cond)
	e.czero(true, riscvT2, onFalse, cond)
	rd := riscvT0
	if dst.kind == riscvRegOperand {
		rd = dst.reg
	}
	e.emitWord(riscvRType(0, riscvT2, riscvT1, riscvF3OR, uint32(rd), riscvOpOP))
	return e.store(dst, rd, riscvT1)
}

// call passes integer arguments in a0–a7, float ones in fa0–fa7 and the
// rest in the outgoing area at the bottom of the frame (placeArguments).
func (e *riscvEncoder) call(inst Inst) error {
	sig, ok := e.sigs[inst.Target]
	if !ok || len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("backend: call to %q does not match its signature", inst.Target)
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	if sig.C != nil {
		e.cCallBefore()
	}
	e.callSymbol(inst.Target)
	if sig.C != nil {
		if err := e.cCallAfter(sig); err != nil {
			return err
		}
	}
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

// placeArguments places a call's arguments by sig: the stack arguments
// are stored first, then the register arguments move into place as one
// parallel copy.
func (e *riscvEncoder) placeArguments(inst Inst, sig Signature) error {
	var buf [16]int
	locs := riscvRegFile.argLocs(buf[:0], sig)
	moves := make([]riscvMove, 0, len(inst.Args))
	for i, v := range inst.Args {
		arg, err := riscvOperandOf(v)
		if err != nil {
			return err
		}
		if loc := locs[i]; loc < 0 {
			if err := e.move(riscvOperand{kind: riscvStackOperand, slot: 8 * (-1 - loc)}, arg); err != nil {
				return err
			}
			continue
		}
		dst, _ := riscvOperandOf(regValue(locs[i]))
		moves = append(moves, riscvMove{dst: dst, src: arg})
	}
	return e.parallelMove(moves)
}

type riscvMove struct{ dst, src riscvOperand }

func riscvSameLocation(a, b riscvOperand) bool {
	if a.kind != b.kind {
		return false
	}
	switch a.kind {
	case riscvRegOperand, riscvFPOperand:
		return a.reg == b.reg
	case riscvSlotOperand, riscvStackOperand:
		return a.slot == b.slot
	}
	return a.imm == b.imm
}

// move copies src to dst; memory and constants pass through t0.
func (e *riscvEncoder) move(dst, src riscvOperand) error {
	if riscvSameLocation(dst, src) {
		return nil
	}
	if dst.kind == riscvFPOperand {
		f, err := e.fpIn(src, dst.reg, riscvT0)
		if err != nil {
			return err
		}
		if f != dst.reg {
			e.emitWord(riscvFPType(0x11, uint32(f), uint32(f), 0, uint32(dst.reg))) // fmv.d (fsgnj.d)
		}
		return nil
	}
	if src.kind == riscvFPOperand && dst.kind == riscvSlotOperand {
		if disp, err := e.stackDisp(dst.slot); err == nil && riscvFitsImm12(disp) {
			e.emitWord(riscvSType(uint32(disp), uint32(src.reg), riscvSP, riscvF3D, riscvOpStoreFP)) // fsd
			return nil
		}
	}
	if dst.kind == riscvRegOperand {
		return e.intoReg(src, dst.reg)
	}
	r, err := e.operandReg(src, riscvT0)
	if err != nil {
		return err
	}
	return e.store(dst, r, riscvT1)
}

// parallelMove performs all moves as if simultaneously: a move whose
// destination no pending move still reads goes first; a remaining cycle
// is broken by parking one source in t2.
func (e *riscvEncoder) parallelMove(moves []riscvMove) error {
	pending := make([]riscvMove, 0, len(moves))
	for _, m := range moves {
		if !riscvSameLocation(m.dst, m.src) {
			pending = append(pending, m)
		}
	}
	read := func(loc riscvOperand, skip int) bool {
		for i, m := range pending {
			if i != skip && riscvSameLocation(m.src, loc) {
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
			if err := e.move(pending[i].dst, pending[i].src); err != nil {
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
		if err := e.intoReg(parked, riscvT2); err != nil {
			return err
		}
		for i := range pending {
			if riscvSameLocation(pending[i].src, parked) {
				pending[i].src = riscvReg(riscvT2)
			}
		}
	}
	return nil
}

// ret returns value in a0 (fa0 for a float result); a function without a
// result returns with a0 unchanged.
func (e *riscvEncoder) ret(value Value) error {
	if value.Kind != NoValue {
		op, err := riscvOperandOf(value)
		if err != nil {
			return err
		}
		result, _ := riscvOperandOf(regValue(riscvRegFile.resultColor(e.fn.Signature())))
		if err := e.move(result, op); err != nil {
			return err
		}
	}
	return e.emitEpilogue()
}

func (e *riscvEncoder) exit(status Value) error {
	if status.Kind == NoValue {
		return fmt.Errorf("backend: exit without a status value")
	}
	op, err := riscvOperandOf(status)
	if err != nil {
		return err
	}
	if err := e.intoReg(op, riscvA0); err != nil {
		return err
	}
	e.halt()
	return nil
}

// halt ends the program with the status in a0: exit_group, or in
// freestanding code a call of the startup object's hi_halt. Neither
// returns.
func (e *riscvEncoder) halt() {
	if e.freestanding {
		e.callSymbol(rtHalt)
		return
	}
	e.loadImm(riscvA7, genericExitGroup)
	e.emitWord(riscvEcall)
	e.emitWord(riscvEbreak)
}

// callSymbol calls target: auipc ra + jalr ra, resolved by the module
// encoder or left to the linker as R_RISCV_CALL_PLT.
func (e *riscvEncoder) callSymbol(target string) {
	at := len(e.code)
	e.emitWord(riscvUType(0, riscvRA, riscvOpAUIPC))
	e.emitWord(riscvIType(0, riscvRA, 0, riscvRA, riscvOpJALR))
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchPCRel, at: at, target: target})
}

// branch lowers a TermIf. CondNZ is treated as "A != 0" so every predicate
// has an inverse; both-immediate conditions are resolved statically.
func (e *riscvEncoder) branch(term Term) error {
	if term.Then == "" || term.Else == "" {
		return fmt.Errorf("backend: conditional branch without both targets")
	}
	a, err := riscvOperandOf(term.A)
	if err != nil {
		return err
	}
	cond := term.Cmp
	b := riscvOperand{kind: riscvImmOperand}
	if cond == CondNZ {
		cond = CondNe
	} else if b, err = riscvOperandOf(term.B); err != nil {
		return err
	}
	if a.kind == riscvImmOperand && b.kind == riscvImmOperand {
		if cond.Holds(a.imm, b.imm) {
			return e.jumpUnlessNext(term.Then)
		}
		return e.jumpUnlessNext(term.Else)
	}
	target, next := term.Then, term.Else
	if term.Then == e.nextLabel {
		inverse, ok := cond.Inverse()
		if !ok {
			return fmt.Errorf("backend: predicate %d has no inverse", cond)
		}
		cond, target, next = inverse, term.Else, term.Then
	}
	if err := e.branchIf(cond, a, b, target); err != nil {
		return err
	}
	return e.jumpUnlessNext(next)
}

// branchIf emits one compare-and-branch to target. Greater-than and
// less-or-equal swap their operands onto blt and bge.
func (e *riscvEncoder) branchIf(cond Cond, a, b riscvOperand, target string) error {
	left, err := e.operandReg(a, riscvT0)
	if err != nil {
		return err
	}
	right, err := e.operandReg(b, riscvT1)
	if err != nil {
		return err
	}
	var funct3 uint32
	switch cond {
	case CondEq:
		funct3 = riscvF3BEQ
	case CondNe:
		funct3 = riscvF3BNE
	case CondLt:
		funct3 = riscvF3BLT
	case CondGe:
		funct3 = riscvF3BGE
	case CondGt:
		funct3, left, right = riscvF3BLT, right, left
	case CondLe:
		funct3, left, right = riscvF3BGE, right, left
	default:
		return fmt.Errorf("backend: unsupported branch predicate %d", cond)
	}
	if size := e.jumpBytes[len(e.patches)]; size != 0 {
		e.emitWord(riscvBType(4+size, uint32(right), uint32(left), funct3^1, riscvOpBranch))
		return e.jump(target)
	}
	at := len(e.code)
	e.emitWord(riscvBType(0, uint32(right), uint32(left), funct3, riscvOpBranch))
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchBranch, at: at, target: target})
	return nil
}

// jumpUnlessNext jumps to target unless it is the block laid out next.
func (e *riscvEncoder) jumpUnlessNext(target string) error {
	if target == "" {
		return fmt.Errorf("backend: missing jump target")
	}
	if target == e.nextLabel {
		return nil
	}
	return e.jump(target)
}

func (e *riscvEncoder) jump(target string) error {
	if target == "" {
		return fmt.Errorf("backend: missing jump target")
	}
	at := len(e.code)
	if e.jumpBytes[len(e.patches)] == 8 {
		e.emitWord(riscvUType(0, riscvT0, riscvOpAUIPC))
		e.emitWord(riscvIType(0, riscvT0, 0, riscvZero, riscvOpJALR))
		e.patches = append(e.patches, riscvPatch{kind: riscvPatchFarJump, at: at, target: target})
		return nil
	}
	e.emitWord(riscvJType(0, riscvZero, riscvOpJAL))
	e.patches = append(e.patches, riscvPatch{kind: riscvPatchJump, at: at, target: target})
	return nil
}

// --- prologue, epilogue and operand materialisation ---

// emitPrologue reserves the frame, saves the callee-saved registers the
// function writes, and moves the parameters (integers in a0–a7, floats in
// fa0–fa7, the rest above the frame) into their allocated locations as
// one parallel copy.
func (e *riscvEncoder) emitPrologue() error {
	p := int64(e.popBytes)
	if p > 0 {
		// The CFA is the caller's sp after the return, which pops the
		// stack parameters.
		e.dbg.frameRow(len(e.code), CFIDefCFAOffset, 0, p)
	}
	if e.frame > 0 {
		e.adjustSP(-e.frame) // one instruction writes sp
		e.dbg.frameRow(len(e.code), CFIDefCFAOffset, 0, int64(e.frame)+p)
	}
	for i, r := range e.saved {
		if err := e.saveRestore(false, r, e.out+8*i); err != nil {
			return err
		}
		e.dbg.frameRow(len(e.code), CFIOffset, riscvDwarf(r), int64(e.out+8*i-e.frame)-p)
	}
	if e.fn.C != nil {
		e.cEnter()
	}
	e.dbg.moved = len(e.code)
	defer func() { e.dbg.prologueEnd = len(e.code) }()
	var moves []riscvMove
	var buf [16]int
	locs := riscvRegFile.argLocs(buf[:0], e.fn.Signature())
	entry := &e.fn.Blocks[0]
	for _, inst := range entry.Insts[:armParamHead(entry)] {
		dst, err := riscvOperandOf(inst.Dst)
		if err != nil {
			return err
		}
		loc := locs[inst.B.Imm]
		src := riscvOperand{kind: riscvStackOperand, slot: e.frame + 8*(-1-loc)}
		if loc >= 0 {
			src, _ = riscvOperandOf(regValue(loc))
		}
		moves = append(moves, riscvMove{dst: dst, src: src})
	}
	return e.parallelMove(moves)
}

// emitEpilogue restores the saved registers, frees the frame and the
// function's stack parameters (callee-pops) and returns.
func (e *riscvEncoder) emitEpilogue() error {
	e.dbg.epilogues = append(e.dbg.epilogues, len(e.code))
	if e.fn.C != nil {
		e.cLeave()
	}
	free := e.frame + e.popBytes
	if free > 0 {
		e.dbg.frameRow(len(e.code), CFIRemember, 0, 0)
	}
	for i, r := range e.saved {
		if err := e.saveRestore(true, r, e.out+8*i); err != nil {
			return err
		}
	}
	if free > 0 {
		e.adjustSP(free) // one instruction writes sp
		e.dbg.frameRow(len(e.code), CFIDefCFAOffset, 0, 0)
	}
	e.emitWord(riscvRet)
	if free > 0 {
		e.dbg.frameRow(len(e.code), CFIRestoreState, 0, 0)
	}
	return nil
}

// popped re-reserves the outgoing stack words a callee of signature sig
// popped on its return (regFile.popped): the frame keeps its size between
// calls.
func (e *riscvEncoder) popped(sig Signature) {
	pops := 8 * riscvRegFile.popped(sig)
	if pops == 0 {
		return
	}
	cfa := int64(e.frame + e.popBytes)
	e.dbg.frameRow(len(e.code), CFIDefCFAOffset, 0, cfa-int64(pops))
	e.adjustSP(-pops) // one instruction writes sp
	e.dbg.frameRow(len(e.code), CFIDefCFAOffset, 0, cfa)
}

// tailCall makes the tail call inst a jump: the arguments are placed as
// for a call (an indirect callee's address in t1), the saved registers,
// ra among them, restored, the callee's stack words moved up from the
// outgoing area to end where this function's stack parameters end, the
// frame freed, and the jump enters the callee with this function's
// return address in ra:
//
//	ld ...                         ; the saved registers
//	addi t0, sp, shift             ; the callee's sp (with stack words)
//	ld t2, 8j(sp)                  ; j = words−1 … 0
//	sd t2, 8j(t0)
//	addi sp, sp, shift             ; (li t0, shift; add sp, sp, t0)
//	auipc t1, %hi(callee); jalr zero, %lo(callee)(t1)   ; (jalr zero, 0(t1))
//
// with shift = frame + popBytes − pops (pops the bytes the callee pops),
// at least 0 as the frame holds the outgoing area: each word moves up, so
// copying from the top down never overwrites one not yet copied, and
// nothing is written below sp. A shift of 0 leaves the frame, which then
// holds nothing but the callee's stack words, for the callee to pop: the
// words stay where they are and no instruction frees the frame.
func (e *riscvEncoder) tailCall(inst Inst) error {
	sig, ok := callSig(e.sigs, &inst)
	if !ok || len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("backend: call to %q does not match its signature", inst.Target)
	}
	if sig.Result != e.fn.Result {
		return fmt.Errorf("backend: the tail call of %q returns its result in another register class", inst.Target)
	}
	var code riscvOperand
	if inst.Op == OpCallIndirect {
		var err error
		if code, err = riscvOperandOf(inst.A); err != nil {
			return err
		}
		if code.kind != riscvRegOperand && code.kind != riscvSlotOperand {
			return fmt.Errorf("backend: indirect tail call through %s", inst.A)
		}
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	if inst.Op == OpCallIndirect {
		// The restored registers and the freed slots may hold the code
		// address: t1 keeps it.
		if err := e.intoReg(code, riscvT1); err != nil {
			return err
		}
	}
	pops := 8 * riscvRegFile.popped(sig)
	shift := e.frame + e.popBytes - pops
	e.dbg.frameRow(len(e.code), CFIRemember, 0, 0)
	e.dbg.epilogues = append(e.dbg.epilogues, len(e.code))
	for i, r := range e.saved {
		if err := e.saveRestore(true, r, e.out+8*i); err != nil {
			return err
		}
		e.dbg.frameRow(len(e.code), CFISameValue, riscvDwarf(r), 0)
	}
	words := 0
	if shift > 0 {
		words = riscvRegFile.stackArgs(sig)
	}
	if words > 0 {
		// t0 = sp + shift, the callee's sp: word j goes to 8j(t0).
		if riscvFitsImm12(shift) {
			e.emitWord(riscvIType(uint32(shift), riscvSP, riscvF3ADD, riscvT0, riscvOpOpImm))
		} else {
			e.loadImm(riscvT0, uint64(shift))
			e.emitWord(riscvRType(0, riscvT0, riscvSP, riscvF3ADD, riscvT0, riscvOpOP))
		}
	}
	for j := words - 1; j >= 0; j-- {
		if !riscvFitsImm12(8 * j) {
			return fmt.Errorf("backend: stack argument %d out of range", j)
		}
		e.emitWord(riscvIType(uint32(8*j), riscvSP, riscvF3LD, riscvT2, riscvOpLoad))
		e.emitWord(riscvSType(uint32(8*j), riscvT2, riscvT0, riscvF3SD, riscvOpStore))
	}
	if shift > 0 {
		e.adjustSP(shift) // one instruction writes sp
		e.dbg.frameRow(len(e.code), CFIDefCFAOffset, 0, int64(pops))
	}
	if inst.Op == OpCallIndirect {
		e.patches = append(e.patches, riscvPatch{kind: riscvPatchIndirect, at: len(e.code), target: inst.Target})
		e.emitWord(riscvIType(0, riscvT1, 0, riscvZero, riscvOpJALR))
	} else {
		at := len(e.code)
		e.emitWord(riscvUType(0, riscvT1, riscvOpAUIPC))
		e.emitWord(riscvIType(0, riscvT1, 0, riscvZero, riscvOpJALR))
		e.patches = append(e.patches, riscvPatch{kind: riscvPatchPCRel, at: at, target: inst.Target})
	}
	e.dbg.frameRow(len(e.code), CFIRestoreState, 0, 0)
	return nil
}

// saveRestore stores (or loads) saved register color r at sp+offset: sd/ld
// for integer registers, fsd/fld for F registers.
func (e *riscvEncoder) saveRestore(load bool, r, offset int) error {
	if r < riscvF0 {
		if load {
			return e.loadSP(r, offset)
		}
		return e.storeSP(r, offset)
	}
	if !riscvFitsImm12(offset) {
		return fmt.Errorf("backend: stack offset %d out of range", offset)
	}
	if load {
		e.emitWord(riscvIType(uint32(offset), riscvSP, riscvF3D, uint32(r-riscvF0), riscvOpLoadFP))
	} else {
		e.emitWord(riscvSType(uint32(offset), uint32(r-riscvF0), riscvSP, riscvF3D, riscvOpStoreFP))
	}
	return nil
}

func (e *riscvEncoder) adjustSP(delta int) {
	if delta >= -2048 && delta <= 2047 {
		e.emitWord(riscvIType(uint32(delta), riscvSP, riscvF3ADD, riscvSP, riscvOpOpImm))
		return
	}
	magnitude := delta
	if magnitude < 0 {
		magnitude = -magnitude
	}
	e.loadImm(riscvT0, uint64(magnitude))
	if delta < 0 {
		e.emitWord(riscvRType(riscvF7SUB, riscvT0, riscvSP, riscvF3ADD, riscvSP, riscvOpOP))
	} else {
		e.emitWord(riscvRType(0, riscvT0, riscvSP, riscvF3ADD, riscvSP, riscvOpOP))
	}
}

func (e *riscvEncoder) stackDisp(slot int) (int, error) {
	disp := e.slotBase + slot
	if slot < 0 || slot%8 != 0 || disp+8 > e.frame {
		return 0, fmt.Errorf("backend: stack slot %d outside frame", slot)
	}
	return disp, nil
}

func riscvFitsImm12(v int) bool { return v >= -2048 && v <= 2047 }

// loadSP loads rd from sp+offset.
func (e *riscvEncoder) loadSP(rd, offset int) error {
	if !riscvFitsImm12(offset) {
		return fmt.Errorf("backend: stack offset %d out of range", offset)
	}
	e.emitWord(riscvIType(uint32(offset), riscvSP, riscvF3LD, uint32(rd), riscvOpLoad))
	return nil
}

// storeSP stores rs2 at sp+offset.
func (e *riscvEncoder) storeSP(rs2, offset int) error {
	if !riscvFitsImm12(offset) {
		return fmt.Errorf("backend: stack offset %d out of range", offset)
	}
	e.emitWord(riscvSType(uint32(offset), uint32(rs2), riscvSP, riscvF3SD, riscvOpStore))
	return nil
}

// loadSlot forms out-of-range slot addresses in rd itself, so loads never
// need a second register.
func (e *riscvEncoder) loadSlot(rd, slot int) error {
	disp, err := e.stackDisp(slot)
	if err != nil {
		return err
	}
	if riscvFitsImm12(disp) {
		e.emitWord(riscvIType(uint32(disp), riscvSP, riscvF3LD, uint32(rd), riscvOpLoad))
		return nil
	}
	e.loadImm(rd, uint64(disp))
	e.emitWord(riscvRType(0, riscvSP, uint32(rd), riscvF3ADD, uint32(rd), riscvOpOP))
	e.emitWord(riscvIType(0, uint32(rd), riscvF3LD, uint32(rd), riscvOpLoad))
	return nil
}

func (e *riscvEncoder) storeSlot(rs2, slot, scratch int) error {
	disp, err := e.stackDisp(slot)
	if err != nil {
		return err
	}
	if riscvFitsImm12(disp) {
		e.emitWord(riscvSType(uint32(disp), uint32(rs2), riscvSP, riscvF3SD, riscvOpStore))
		return nil
	}
	addr := scratch
	if addr == rs2 {
		addr = riscvT2
		if addr == rs2 {
			addr = riscvT1
		}
	}
	e.loadImm(addr, uint64(disp))
	e.emitWord(riscvRType(0, riscvSP, uint32(addr), riscvF3ADD, uint32(addr), riscvOpOP))
	e.emitWord(riscvSType(0, uint32(rs2), uint32(addr), riscvF3SD, riscvOpStore))
	return nil
}

func (e *riscvEncoder) intoReg(op riscvOperand, rd int) error {
	switch op.kind {
	case riscvRegOperand:
		if op.reg != rd {
			e.emitWord(riscvIType(0, uint32(op.reg), riscvF3ADD, uint32(rd), riscvOpOpImm))
		}
		return nil
	case riscvImmOperand:
		e.loadImm(rd, op.imm)
		return nil
	case riscvSlotOperand:
		return e.loadSlot(rd, op.slot)
	case riscvStackOperand:
		return e.loadSP(rd, op.slot)
	case riscvFPOperand:
		e.emitWord(riscvFPType(0x71, 0, uint32(op.reg), 0, uint32(rd))) // fmv.x.d
		return nil
	default:
		return fmt.Errorf("backend: unsupported operand")
	}
}

func (e *riscvEncoder) store(dst riscvOperand, src, scratch int) error {
	switch dst.kind {
	case riscvRegOperand:
		if dst.reg != src {
			e.emitWord(riscvIType(0, uint32(src), riscvF3ADD, uint32(dst.reg), riscvOpOpImm))
		}
		return nil
	case riscvSlotOperand:
		return e.storeSlot(src, dst.slot, scratch)
	case riscvStackOperand:
		return e.storeSP(src, dst.slot)
	default:
		return fmt.Errorf("backend: invalid assignment destination")
	}
}

func (e *riscvEncoder) copy(dst riscvOperand, src Value) error {
	source, err := riscvOperandOf(src)
	if err != nil {
		return err
	}
	return e.move(dst, source)
}

// loadImm materialises an arbitrary 64-bit value in rd. Twelve-bit values
// take one addi and sign-extended 32-bit values lui/addiw (addiw wraps the
// rounding carry at bit 31). Wider values recursively load the part above the
// sign-extended low twelve bits with its trailing zeros stripped, then shift
// it back into place and add the low bits.
func (e *riscvEncoder) loadImm(rd int, value uint64) {
	v := int64(value)
	if v >= -2048 && v <= 2047 {
		e.emitWord(riscvIType(uint32(value), riscvZero, riscvF3ADD, uint32(rd), riscvOpOpImm))
		return
	}
	if v == int64(int32(v)) {
		hi := uint32((v+0x800)>>12) & 0xfffff
		lo := uint32(value) & 0xfff
		e.emitWord(riscvUType(hi, uint32(rd), riscvOpLUI))
		if lo != 0 {
			e.emitWord(riscvIType(lo, uint32(rd), riscvF3ADD, uint32(rd), riscvOpOpImm32))
		}
		return
	}
	lo := v << 52 >> 52
	upper := (v - lo) >> 12
	shift := uint32(12)
	for upper&1 == 0 {
		upper >>= 1
		shift++
	}
	e.loadImm(rd, uint64(upper))
	e.emitWord(riscvIType(shift, uint32(rd), riscvF3SLL, uint32(rd), riscvOpOpImm))
	if lo != 0 {
		e.emitWord(riscvIType(uint32(lo), uint32(rd), riscvF3ADD, uint32(rd), riscvOpOpImm))
	}
}

func (e *riscvEncoder) emitWord(word uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], word)
	e.code = append(e.code, b[:]...)
}

func (e *riscvEncoder) patchLocalBranch(at, target int) {
	word := binary.LittleEndian.Uint32(e.code[at:])
	binary.LittleEndian.PutUint32(e.code[at:], riscvPatchBranchImm(word, int64(target-at)))
}

func (e *riscvEncoder) patchLocalJump(at, target int) {
	word := binary.LittleEndian.Uint32(e.code[at:])
	binary.LittleEndian.PutUint32(e.code[at:], riscvPatchJumpImm(word, int64(target-at)))
}

// --- raw instruction formats ---

func riscvRType(funct7, rs2, rs1, funct3, rd, opcode uint32) uint32 {
	return (funct7&0x7f)<<25 | (rs2&31)<<20 | (rs1&31)<<15 | (funct3&7)<<12 | (rd&31)<<7 | opcode
}

func riscvIType(imm uint32, rs1, funct3, rd, opcode uint32) uint32 {
	return (imm&0xfff)<<20 | (rs1&31)<<15 | (funct3&7)<<12 | (rd&31)<<7 | opcode
}

func riscvSType(imm uint32, rs2, rs1, funct3, opcode uint32) uint32 {
	return ((imm>>5)&0x7f)<<25 | (rs2&31)<<20 | (rs1&31)<<15 | (funct3&7)<<12 | (imm&0x1f)<<7 | opcode
}

func riscvUType(imm uint32, rd, opcode uint32) uint32 {
	return (imm&0xfffff)<<12 | (rd&31)<<7 | opcode
}

func riscvBType(imm uint32, rs2, rs1, funct3, opcode uint32) uint32 {
	word := (rs2&31)<<20 | (rs1&31)<<15 | (funct3&7)<<12 | opcode
	return riscvPatchBranchImm(word, int64(int32(imm)))
}

func riscvJType(imm uint32, rd, opcode uint32) uint32 {
	word := (rd&31)<<7 | opcode
	return riscvPatchJumpImm(word, int64(int32(imm)))
}

func riscvPatchBranchImm(word uint32, rel int64) uint32 {
	u := uint32(rel)
	word &^= 0xfe000f80
	word |= ((u >> 12) & 1) << 31
	word |= ((u >> 5) & 0x3f) << 25
	word |= ((u >> 1) & 0xf) << 8
	word |= ((u >> 11) & 1) << 7
	return word
}

func riscvPatchJumpImm(word uint32, rel int64) uint32 {
	u := uint32(rel)
	word &^= 0xfffff000
	word |= ((u >> 20) & 1) << 31
	word |= ((u >> 1) & 0x3ff) << 21
	word |= ((u >> 11) & 1) << 20
	word |= ((u >> 12) & 0xff) << 12
	return word
}

const riscvF3BGEU = 0x7

// memoryOp encodes the arena operations: t0 holds addresses, t1 indexes and
// word counts, t3 stored values.
func (e *riscvEncoder) memoryOp(inst Inst) error {
	operand := func(v Value) (riscvOperand, error) { return riscvOperandOf(v) }
	var dst riscvOperand
	var err error
	if inst.Dst.Kind != NoValue {
		if dst, err = operand(inst.Dst); err != nil {
			return err
		}
	}
	if inst.Op == OpHeapMark {
		return e.store(dst, riscvS11, riscvT1)
	}
	a, err := operand(inst.A)
	if err != nil {
		return err
	}
	switch inst.Op {
	case OpHeapReset:
		return e.intoReg(a, riscvS11)
	case OpAlloc:
		// t0 = (limit − pointer) >> 3; trap unless t0 ≥ words.
		e.emitWord(riscvRType(riscvF7SUB, riscvS11, riscvS10, riscvF3ADD, riscvT0, riscvOpOP))
		e.emitWord(riscvIType(3, riscvT0, riscvF3SRA, riscvT0, riscvOpOpImm)) // srli t0, t0, 3
		if err := e.intoReg(a, riscvT1); err != nil {
			return err
		}
		bgeu := len(e.code)
		e.emitWord(0) // bgeu t0, t1, past the trap
		if e.flush {
			e.callSymbol(rtFlush)
		}
		e.emitWord(riscvIType(allocTrapCode, riscvZero, riscvF3ADD, riscvA0, riscvOpOpImm))
		if e.freestanding {
			e.callSymbol(rtHalt)
		} else {
			e.emitWord(riscvIType(genericExitGroup, riscvZero, riscvF3ADD, riscvA7, riscvOpOpImm))
			e.emitWord(riscvEcall)
		}
		binary.LittleEndian.PutUint32(e.code[bgeu:], riscvBType(uint32(len(e.code)-bgeu), riscvT1, riscvT0, riscvF3BGEU, riscvOpBranch))
		e.emitWord(riscvIType(0, riscvT1, riscvF3ADD, riscvT2, riscvOpOpImm)) // mv t2, t1
		e.addScaled(riscvT2, riscvS11, riscvT2)                               // t2 = s11 + words·8
		if err := e.store(dst, riscvS11, riscvT1); err != nil {
			return err
		}
		e.emitWord(riscvIType(0, riscvT2, riscvF3ADD, riscvS11, riscvOpOpImm))
		return nil
	}
	b, err := operand(inst.B)
	if err != nil {
		return err
	}
	if err := e.intoReg(a, riscvT0); err != nil {
		return err
	}
	off := int64(0)
	if b.kind == riscvImmOperand && int64(b.imm)*8 >= -2048 && int64(b.imm)*8 <= 2047 {
		off = int64(b.imm) * 8
	} else {
		if err := e.intoReg(b, riscvT1); err != nil {
			return err
		}
		e.addScaled(riscvT0, riscvT0, riscvT1)
	}
	if inst.Op == OpLoad && dst.kind == riscvFPOperand {
		e.emitWord(riscvIType(uint32(off), riscvT0, riscvF3D, uint32(dst.reg), riscvOpLoadFP)) // fld
		return nil
	}
	if inst.Op == OpLoad {
		rd := riscvT2
		if dst.kind == riscvRegOperand {
			rd = dst.reg
		}
		e.emitWord(riscvIType(uint32(off), riscvT0, riscvF3LD, uint32(rd), riscvOpLoad))
		return e.store(dst, rd, riscvT1)
	}
	c, err := operand(inst.C)
	if err != nil {
		return err
	}
	if c.kind == riscvFPOperand {
		e.emitWord(riscvSType(uint32(off), uint32(c.reg), riscvT0, riscvF3D, riscvOpStoreFP)) // fsd
		return nil
	}
	src := riscvT2
	if c.kind == riscvRegOperand {
		src = c.reg
	} else if c.kind == riscvImmOperand && c.imm == 0 {
		src = riscvZero
	} else if err := e.intoReg(c, riscvT2); err != nil {
		return err
	}
	e.emitWord(riscvSType(uint32(off), uint32(src), riscvT0, riscvF3SD, riscvOpStore))
	return nil
}
