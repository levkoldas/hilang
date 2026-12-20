package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
	"strconv"
)

// x86-64 hardware register numbers. Colors of the x86 register file are these
// numbers. RSP is the stack pointer; R10 and R11 are the encoder's scratch
// registers and are never allocated.
const (
	x86RAX = 0
	x86RCX = 1
	x86RDX = 2
	x86RBX = 3
	x86RSP = 4
	x86RBP = 5
	x86RSI = 6
	x86RDI = 7
	x86R8  = 8
	x86R9  = 9
	x86R10 = 10
	x86R11 = 11
	x86R12 = 12
	x86R13 = 13
	x86R14 = 14
	x86R15 = 15
)

// x86 condition-code nibbles for Jcc/SETcc/CMOVcc.
func x86CondCode(c Cond) byte {
	switch c {
	case CondEq:
		return 0x4
	case CondNe, CondNZ:
		return 0x5
	case CondLt:
		return 0xc
	case CondGe:
		return 0xd
	case CondLe:
		return 0xe
	case CondGt:
		return 0xf
	case CondTestZ:
		return 0x4
	case CondTestNZ:
		return 0x5
	}
	return 0x5
}

// align16 rounds v up to a multiple of 16.
func align16(v int) int { return (v + 15) &^ 15 }

type x86OperandKind uint8

const (
	x86None x86OperandKind = iota
	x86Reg
	x86Imm
	x86Mem // [rsp + disp]
	x86XMM // xmm<reg> holding a binary64
)

type x86Operand struct {
	kind x86OperandKind
	reg  int
	imm  uint64
	disp int32
}

func xreg(r int) x86Operand           { return x86Operand{kind: x86Reg, reg: r} }
func ximm(v uint64) x86Operand        { return x86Operand{kind: x86Imm, imm: v} }
func (o x86Operand) isReg(r int) bool { return o.kind == x86Reg && o.reg == r }

func fitsInt8(v uint64) bool  { return int64(v) >= -128 && int64(v) <= 127 }
func fitsInt32(v uint64) bool { return int64(v) == int64(int32(v)) }

// x86Jump is a symbolic intra-function branch whose size is chosen by
// relaxation. cc is a condition nibble, or 0xff for an unconditional jump.
type x86Jump struct {
	cc     byte
	target string
	long   bool
}

type x86Fragment struct {
	label string
	align bool // pad to 16 bytes before the fragment (hot loop target)
	body  []byte
	calls []x86Patch // rel32 call sites, offsets within body
	jumps []x86Jump  // trailing terminator branches
}

// x86Patch is a rel32 field at byte at: a call or jump to function target,
// (data) the rip-relative displacement of the constant target, or (addr)
// that of function target's code (OpFuncAddr). An indirect or device
// patch is no field: the instruction at byte at is an OpCallIndirect's
// call, with signature target, or a device access (FuncMap.MMIO).
type x86Patch struct {
	at       int
	target   string
	data     bool
	addr     bool
	indirect bool
	device   bool
}

type x86FuncCode struct {
	name        string
	code        []byte
	patches     []x86Patch
	blockStarts []int // byte offset of each block's fragment
	slotBase    int32
	debug       FuncDebug // function-relative offsets
	lines       []LineRow // function-relative offsets
}

// FuncMap locates one function in encoded machine code: its byte range
// [Start, End), the byte offset of each of its blocks (in block order;
// a block that encodes to nothing starts where the next one does), the
// displacement of spill slot 0 from the stack pointer after the prologue,
// its signature, whether it is the program entry (which has no
// return address), whether the module allocates (reserving the arena
// registers), the constants its code addresses (Data: the text offset
// of each reference's relocated field → the constant's symbol) and its
// calls into other objects (Calls, keyed the same way).
type FuncMap struct {
	Name        string
	Start, End  int
	BlockStarts []int
	SlotBase    int32
	Sig         Signature
	Entry       bool
	Heap        bool
	Data        map[int]string
	Calls       map[int]ExternCall
	// Funcs maps the field of each function address the code takes
	// (OpFuncAddr) to the function, Indirect the start of each indirect
	// call (OpCallIndirect) to its signature text.
	Funcs    map[int]string
	Indirect map[int]string
	// MMIO marks the start of each device access instruction (OpMMIORead,
	// OpMMIOWrite and an OpFence ordering them): on some targets the
	// same load, store or fence as ordinary memory's, which the lifters
	// read as the device operation where it is marked. Either reading is
	// the instruction's semantics, and the lifted operation is proved
	// equal to the MIR's, so a wrong mark only fails the proof.
	MMIO map[int]bool
	// Vectors are the function's OpVector instructions (validateMachine
	// sets them from its MIR): the candidates whose encodings the
	// lifters' vector axioms match exactly.
	Vectors []Inst
	// bpf lists an eBPF function's std::bpf runtime calls in code order
	// (encodeBPFModule): the candidates whose expansions the eBPF
	// lifter's helper axioms match exactly (mclift_bpf.go).
	bpf *bpfLiftContext
}

// ExternCall is a call to a function another object defines.
type ExternCall struct {
	Symbol string
	Sig    Signature
}

// Encode emits machine code for m. The entry function is placed first so the
// bytes can be used directly as the text segment of an ELF image.
func Encode(m *Module) ([]byte, error) {
	obj, err := EncodeObject(m)
	if err != nil {
		return nil, err
	}
	return obj.Text, nil
}

// EncodeObject encodes m into a relocatable object: the code, the map of
// every function and block in it, the constant pool and the relocations
// left for the linker.
func EncodeObject(m *Module) (*Object, error) {
	if m == nil {
		return nil, fmt.Errorf("backend: nil module")
	}
	if len(m.Functions) == 0 {
		return nil, fmt.Errorf("backend: module has no functions")
	}
	obj := &Object{Target: m.Target, Entry: m.Entry, Exports: m.Exports, Interrupts: m.Interrupts}
	if obj.Target == "" {
		obj.Target = X86_64
	}
	if m.rodata != nil {
		obj.Rodata, obj.DataSyms = m.rodata.bytes, m.rodata.syms
		obj.Bss, obj.BssSyms = m.rodata.bssSize, m.rodata.bss
	}
	if m.data != nil {
		obj.Spans = m.data.spans.list
	}
	var err error
	switch m.Target {
	case AArch64:
		obj.Text, obj.Funcs, obj.Relocs, obj.Debug, obj.Lines, err = encodeArm64Module(m)
	case RISCV64:
		obj.Text, obj.Funcs, obj.Relocs, obj.Debug, obj.Lines, err = encodeRiscv64Module(m)
	case BPF:
		obj.BPF = m.BPF
		obj.Text, obj.Funcs, obj.Relocs, obj.Debug, obj.Lines, err = encodeBPFModule(m)
	case WASM32:
		obj.Text, err = encodeWasmModule(m, false)
	case WASM64:
		obj.Text, err = encodeWasmModule(m, true)
	case X86_64, "":
		obj.Text, obj.Funcs, obj.Relocs, obj.Debug, obj.Lines, err = encodeX86Module(m)
	default:
		err = fmt.Errorf("backend: unsupported target %q", m.Target)
	}
	if err != nil {
		return nil, err
	}
	return obj, nil
}

// encodeX86Module lays the functions out entry first, resolves the calls
// between them and returns the relocations of the rest: constant
// addresses and calls to external functions.
func encodeX86Module(m *Module) ([]byte, []FuncMap, []Reloc, []FuncDebug, []LineRow, error) {
	var debug []FuncDebug
	var lines []LineRow
	order := make([]int, 0, len(m.Functions))
	for i := range m.Functions {
		if m.Functions[i].Name == m.Entry {
			order = append([]int{i}, order...)
		} else {
			order = append(order, i)
		}
	}
	out := make([]byte, 0, 256)
	starts := make(map[string]int, len(m.Functions))
	encoded := make([]x86FuncCode, 0, len(order))
	maps := make([]FuncMap, 0, len(order))
	env := m.env()
	for _, i := range order {
		fn := &m.Functions[i]
		code, err := encodeX86Function(fn, fn.Name == m.Entry, env)
		if err != nil {
			return nil, nil, nil, nil, nil, err
		}
		for len(out)%16 != 0 {
			out = append(out, 0xcc)
		}
		starts[fn.Name] = len(out)
		fm := FuncMap{Name: fn.Name, Start: len(out), End: len(out) + len(code.code), SlotBase: code.slotBase, Sig: fn.Signature(),
			Entry: fn.Name == m.Entry, Heap: m.Heap}
		for _, b := range code.blockStarts {
			fm.BlockStarts = append(fm.BlockStarts, len(out)+b)
		}
		maps = append(maps, fm)
		dbg := code.debug
		shiftDebug(&dbg, len(out))
		debug = append(debug, dbg)
		for _, row := range code.lines {
			lines = append(lines, LineRow{Offset: row.Offset + len(out), Span: row.Span})
		}
		out = append(out, code.code...)
		encoded = append(encoded, code)
	}
	var relocs []Reloc
	for fi, f := range encoded {
		base := starts[f.name]
		for _, p := range f.patches {
			at := base + p.at
			if p.indirect {
				maps[fi].markIndirect(at, p.target)
				continue
			}
			if p.device {
				maps[fi].markMMIO(at)
				continue
			}
			if p.data {
				if !m.linkData(p.target) {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: %s: unknown constant %q", f.name, p.target)
				}
				// disp32 is relative to the end of the instruction, which
				// the field ends.
				relocs = append(relocs, Reloc{Offset: at, Kind: RelocX86PC32, Symbol: p.target, Addend: -4})
				if maps[fi].Data == nil {
					maps[fi].Data = map[int]string{}
				}
				maps[fi].Data[at] = p.target
				continue
			}
			if p.addr {
				if maps[fi].Funcs == nil {
					maps[fi].Funcs = map[int]string{}
				}
				maps[fi].Funcs[at] = p.target
			}
			target, ok := starts[p.target]
			if !ok {
				sig, ok := m.External[p.target]
				if !ok {
					return nil, nil, nil, nil, nil, fmt.Errorf("backend: %s: call to unknown function %q", f.name, p.target)
				}
				if p.addr {
					relocs = append(relocs, Reloc{Offset: at, Kind: RelocX86PC32, Symbol: sig.linkSymbol(p.target), Addend: -4})
					continue
				}
				relocs = append(relocs, Reloc{Offset: at, Kind: RelocX86PLT32, Symbol: sig.linkSymbol(p.target), Addend: -4})
				if maps[fi].Calls == nil {
					maps[fi].Calls = map[int]ExternCall{}
				}
				maps[fi].Calls[at] = ExternCall{Symbol: p.target, Sig: sig}
				continue
			}
			rel := int64(target) - int64(at+4)
			if rel != int64(int32(rel)) {
				return nil, nil, nil, nil, nil, fmt.Errorf("backend: %s: call out of range", f.name)
			}
			binary.LittleEndian.PutUint32(out[at:], uint32(int32(rel)))
		}
	}
	return out, maps, relocs, debug, lines, nil
}

type x86Encoder struct {
	fn      *Function
	isEntry bool
	cpu     Features
	heap    bool
	// profileBytes is the profile counter area the entry takes from the
	// arena's start (R13 points at it).
	profileBytes int
	freestanding bool // no operating system (sys.go)
	threadAreas  bool // spawn gives the child a TLS area (concurrency.go)
	// flush: the function's exits write the pending output first.
	flush bool
	// landingPad: the function is exported, so foreign code may branch to
	// it indirectly; under IBT it starts with endbr64.
	landingPad bool
	sigs       map[string]Signature // every callee's calling convention
	saved      []int                // callee-saved registers pushed by the prologue
	frame      int                  // bytes reserved below the pushes
	// popBytes are the stack parameters the function pops on return
	// (regFile.popped): its CFA is rsp + 8 + popBytes at entry, the
	// caller's rsp once it has returned.
	popBytes  int
	slotBase  int32 // displacement of spill slot 0 from rsp
	code      []byte
	calls     []x86Patch
	nextLabel string
	// frags holds the finished fragments of the function and frag the
	// one being emitted; a checked operation ends a fragment with its jo.
	frags        []x86Fragment
	frag         x86Fragment
	overflowTrap bool // some jo targets the overflow exit
	dbg          x86Debug
}

// tailJump reports whether b ends in a tail call (TailCall) fn makes as a
// jump: every one but a call of C code, or by a function C calls, whose
// arena handover runs around the call, and the entry's, which never
// returns.
func tailJump(fn *Function, isEntry bool, sigs map[string]Signature, b *Block) bool {
	t := TailCall(b)
	if t == nil || isEntry || fn.C != nil {
		return false
	}
	sig, _ := callSig(sigs, t)
	return sig.C == nil
}

// overwritesLink reports whether fn makes a call that returns into it,
// overwriting the link register (AArch64 x30, RISC-V ra) its own return
// needs: every call but a tail jump, which leaves the register to the
// callee, and in freestanding code the startup object's write
// (freestanding.go). The calls of the trap exits (output flush, halt)
// never return.
func overwritesLink(fn *Function, isEntry, freestanding bool, sigs map[string]Signature) bool {
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			switch op := b.Insts[ii].Op; {
			case isCall(op):
				if ii != len(b.Insts)-1 || !tailJump(fn, isEntry, sigs, b) {
					return true
				}
			case op == OpSys && freestanding:
				return true
			}
		}
	}
	return false
}

func functionHasCalls(fn *Function) bool {
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			if isCall(inst.Op) || inst.Op == OpSpawn || inst.Op == OpJoin {
				return true // no red zone: these push or call
			}
		}
	}
	return false
}

// outgoingBytes is the outgoing stack-argument area fn's calls need: the
// most stack words any callee's signature takes (regFile.argLocs), the
// even count a HILANG callee pops (regFile.popped) included, so a tail
// call's stack arguments fit below the frame's top.
func outgoingBytes(fn *Function, rf *regFile, sigs map[string]Signature) int {
	n := 0
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			if !isCall(inst.Op) {
				continue
			}
			if sig, ok := callSig(sigs, &inst); ok {
				n = max(n, rf.stackArgs(sig), rf.popped(sig))
			}
		}
	}
	return 8 * n
}

func spillBytes(fn *Function) int {
	max := -8
	visit := func(v *Value) {
		if v.Kind == StackSlot && v.ID > max {
			max = v.ID
		}
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			visit(&b.Insts[ii].Dst)
			forEachUse(&b.Insts[ii], visit)
		}
		forEachTermUse(&b.Term, visit)
	}
	return max + 8
}

// frameFor reports the bytes the function reserves below its saved
// registers; the backend report uses it as the stack bound.
func frameFor(fn *Function, sigs map[string]Signature) int {
	return align16(outgoingBytes(fn, &x86RegFile, sigs) + spillBytes(fn))
}

func encodeX86Function(fn *Function, isEntry bool, env moduleEnv) (x86FuncCode, error) {
	e := &x86Encoder{fn: fn, isEntry: isEntry, cpu: env.cpu, heap: env.heap, profileBytes: env.profileBytes,
		freestanding: env.freestanding, sigs: env.sigs, landingPad: env.cpu.Has(FeatureIBT) && env.indirect[fn.Name],
		flush: env.flush && !isRuntimeFunction(fn.Name), threadAreas: env.threadAreas}
	if !isEntry {
		e.popBytes = 8 * x86RegFile.popped(fn.Signature())
		if e.popBytes > 0xffff {
			return x86FuncCode{}, fmt.Errorf("backend: %s: %d bytes of stack parameters exceed what ret pops (65535)", fn.Name, e.popBytes)
		}
	}
	spill := spillBytes(fn)
	calls := functionHasCalls(fn)
	if !isEntry {
		used := uint64(0)
		note := func(v *Value) {
			if v.Kind == VReg {
				used |= 1 << uint(v.ID)
			}
		}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			for ii := range b.Insts {
				note(&b.Insts[ii].Dst)
			}
		}
		for _, r := range []int{x86RBX, x86RBP, x86R12, x86R13, x86R14, x86R15} {
			if used&(1<<uint(r)) != 0 {
				e.saved = append(e.saved, r)
			}
		}
		if fn.C != nil {
			// C's caller keeps its values in the registers HILANG
			// reserves for the arena (cabi_x86.go).
			for _, r := range e.arenaRegs() {
				if !slices.Contains(e.saved, r) {
					e.saved = append(e.saved, r)
				}
			}
		}
	}
	// Outgoing stack arguments sit at the bottom of the frame, so at a call
	// they lie directly above the return address; spill slots start above
	// them.
	out := outgoingBytes(fn, &x86RegFile, env.sigs)
	switch {
	case isEntry && env.freestanding:
		// hi_main, called by the startup code: the return address
		// leaves rsp 8 below a 16-byte boundary.
		e.slotBase = int32(out)
		e.frame = align16(out+spill+8) - 8
	case isEntry:
		// _start: rsp is 16-byte aligned and nothing is pushed.
		e.slotBase = int32(out)
		e.frame = align16(out + spill)
	case !calls && spill <= 128 && !e.freestanding:
		// A leaf keeps its spills in the System V red zone below rsp.
		// Freestanding code has none: an interrupt pushes its frame on
		// the interrupted stack, below rsp.
		e.frame = 0
		e.slotBase = int32(-spill)
	default:
		pushed := 8 + 8*len(e.saved)
		e.slotBase = int32(out)
		e.frame = out + spill
		if calls {
			for (pushed+e.frame)%16 != 0 {
				e.frame += 8
			}
		}
	}

	e.frags = make([]x86Fragment, 0, len(fn.Blocks))
	blockFrag := make([]int, len(fn.Blocks))
	var prologueEnd x86Mark
	c := analyzeCFG(fn)
	for bi := range fn.Blocks {
		blk := &fn.Blocks[bi]
		e.code = nil
		e.calls = nil
		e.nextLabel = ""
		if bi+1 < len(fn.Blocks) {
			e.nextLabel = fn.Blocks[bi+1].Label
		}
		if bi == 0 {
			e.line(fn.src.span, 0)
			if err := e.prologue(); err != nil {
				return x86FuncCode{}, err
			}
			prologueEnd = e.mark()
		}
		blockFrag[bi] = len(e.frags)
		e.frag = x86Fragment{label: blk.Label}
		// A block a back edge of its loop reaches by a backward branch starts
		// a hot loop iteration: align it for the decoder, unless a block of
		// the loop falls through into it, which would execute the padding
		// every iteration.
		if l := c.loopOf[bi]; l >= 0 && !blk.Cold && !(bi > 0 && c.inLoop(l, bi-1) && slices.Contains(c.pred[bi], bi-1)) {
			for _, p := range c.pred[bi] {
				if p >= bi && c.inLoop(l, p) {
					e.frag.align = true
				}
			}
		}
		tail := tailJump(e.fn, e.isEntry, e.sigs, blk)
		for ii := 0; ii < len(blk.Insts); ii++ {
			inst := &blk.Insts[ii]
			if bi == 0 && inst.Op == OpLoadParam {
				continue
			}
			e.point(bi, ii)
			if ii+1 < len(blk.Insts) && !(tail && ii+1 == len(blk.Insts)-1) && e.scaledAdd(inst, &blk.Insts[ii+1]) {
				ii++
				continue
			}
			e.line(inst.pos, inst.scope)
			var err error
			if tail && ii == len(blk.Insts)-1 {
				err = e.tailCall(inst)
			} else {
				err = e.instruction(inst)
			}
			if err != nil {
				return x86FuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
		}
		var jumps []x86Jump
		if !tail {
			e.point(bi, -1)
			var err error
			if jumps, err = e.terminator(&blk.Term); err != nil {
				return x86FuncCode{}, fmt.Errorf("backend: %s/%s: %w", fn.Name, blk.Label, err)
			}
		}
		e.frag.body, e.frag.calls, e.frag.jumps = e.code, e.calls, jumps
		e.frags = append(e.frags, e.frag)
	}
	e.code = nil
	e.point(-1, -1)
	if e.overflowTrap {
		// The shared out-of-line exit of the function's checked
		// arithmetic: every jo targets it, so the hot path falls through.
		e.code, e.calls = nil, nil
		e.flushOutput()
		e.loadImm(x86RDI, overflowExitCode)
		e.halt()
		e.frags = append(e.frags, x86Fragment{label: x86OverflowLabel, body: e.code, calls: e.calls})
	}
	code, patches, fragStarts, err := relaxAndLink(e.frags)
	if err != nil {
		return x86FuncCode{}, fmt.Errorf("backend: %s: %w", fn.Name, err)
	}
	blockStarts := make([]int, len(fn.Blocks))
	for bi, f := range blockFrag {
		blockStarts[bi] = fragStarts[f]
	}
	fc := x86FuncCode{name: fn.Name, code: code, patches: patches, blockStarts: blockStarts, slotBase: e.slotBase}
	fc.debug, fc.lines = e.debugInfo(fn, isEntry, env.rf, fragStarts, len(code), prologueEnd)
	return fc, nil
}

// x86Endbr64 is endbr64, the landing pad indirect-branch tracking (CET
// IBT) requires at every indirect-branch target; a no-op otherwise.
var x86Endbr64 = []byte{0xf3, 0x0f, 0x1e, 0xfa}

// x86OverflowLabel names a function's overflow exit; no block label
// contains a NUL byte.
const x86OverflowLabel = "\x00overflow"

// x86CondOverflow is the condition nibble of jo.
const x86CondOverflow = 0x0

// branchOut ends the current fragment with a conditional jump (condition
// nibble cc) to target; code continues in a fresh fragment that the jump
// falls through to.
func (e *x86Encoder) branchOut(cc byte, target string) {
	e.frag.body, e.frag.calls, e.frag.jumps = e.code, e.calls, []x86Jump{{cc: cc, target: target}}
	e.frags = append(e.frags, e.frag)
	e.code, e.calls = nil, nil
	e.frag = x86Fragment{label: "\x00" + strconv.Itoa(len(e.frags))}
}

// checked emits dst = a op b for a checked add, sub or mul: the flag
// setting instruction (never lea) followed by jo to the overflow exit.
func (e *x86Encoder) checked(op Opcode, dst, a, b x86Operand) {
	if op != OpSubChecked && a.kind == x86Imm && b.kind != x86Imm {
		a, b = b, a
	}
	r := x86R11
	if dst.kind == x86Reg {
		r = dst.reg
	}
	switch {
	case sameLocation(xreg(r), a):
	case op != OpSubChecked && sameLocation(xreg(r), b):
		a, b = b, a
	case sameLocation(xreg(r), b):
		r = x86R11 // a - r: compute in the scratch register
		e.move(xreg(r), a)
	case op == OpMulChecked && imm32(b) && a.kind != x86Imm:
		// imul r, r/m, imm: three operands, no copy.
	default:
		e.move(xreg(r), a)
		a = xreg(r)
	}
	switch op {
	case OpAddChecked:
		e.alu(aluAdd, xreg(r), b)
	case OpSubChecked:
		e.alu(aluSub, xreg(r), b)
	default:
		if imm32(b) {
			if fitsInt8(b.imm) {
				e.rm(true, []byte{0x6b}, r, a)
				e.emit(byte(b.imm))
			} else {
				e.rm(true, []byte{0x69}, r, a)
				e.emit32(uint32(b.imm))
			}
		} else {
			e.imulRM(r, b)
		}
	}
	e.branchOut(x86CondOverflow, x86OverflowLabel)
	e.overflowTrap = true
	e.move(dst, xreg(r))
}

// relaxAndLink lays out fragments, choosing the shortest encoding for every
// branch. Jumps start short and only ever grow, so the iteration reaches a
// fixpoint (Szymanski, "Assembling code for machines with span-dependent
// instructions", CACM 1978). It also returns each fragment's start.
func relaxAndLink(frags []x86Fragment) ([]byte, []x86Patch, []int, error) {
	jumpSize := func(j *x86Jump) int {
		switch {
		case !j.long:
			return 2
		case j.cc == 0xff:
			return 5
		default:
			return 6
		}
	}
	starts := make(map[string]int, len(frags))
	ends := make([][]int, len(frags)) // end offset of each jump
	var total int
	layout := func() {
		off := 0
		for i := range frags {
			f := &frags[i]
			if f.align && off%16 != 0 {
				off = (off + 15) &^ 15
			}
			starts[f.label] = off
			off += len(f.body)
			ends[i] = ends[i][:0]
			for j := range f.jumps {
				off += jumpSize(&f.jumps[j])
				ends[i] = append(ends[i], off)
			}
		}
		total = off
	}
	for {
		layout()
		grew := false
		for i := range frags {
			for j := range frags[i].jumps {
				jp := &frags[i].jumps[j]
				target, ok := starts[jp.target]
				if !ok {
					return nil, nil, nil, fmt.Errorf("unresolved label %q", jp.target)
				}
				if rel := target - ends[i][j]; !jp.long && (rel < -128 || rel > 127) {
					jp.long = true
					grew = true
				}
			}
		}
		if !grew {
			break
		}
	}
	out := make([]byte, 0, total)
	var patches []x86Patch
	fragStarts := make([]int, len(frags))
	for i := range frags {
		f := &frags[i]
		if f.align {
			out = appendNops(out, ((len(out)+15)&^15)-len(out))
		}
		base := len(out)
		fragStarts[i] = base
		out = append(out, f.body...)
		for _, p := range f.calls {
			p.at += base
			patches = append(patches, p)
		}
		for j := range f.jumps {
			jp := &f.jumps[j]
			end := len(out) + jumpSize(jp)
			rel := starts[jp.target] - end
			switch {
			case !jp.long && jp.cc == 0xff:
				out = append(out, 0xeb, byte(int8(rel)))
			case !jp.long:
				out = append(out, 0x70|jp.cc, byte(int8(rel)))
			case jp.cc == 0xff:
				out = append(out, 0xe9)
				out = binary.LittleEndian.AppendUint32(out, uint32(int32(rel)))
			default:
				out = append(out, 0x0f, 0x80|jp.cc)
				out = binary.LittleEndian.AppendUint32(out, uint32(int32(rel)))
			}
		}
	}
	return out, patches, fragStarts, nil
}

// appendNops pads with the recommended multi-byte NOP forms (Intel SDM,
// table 4-12) so the padding decodes as few instructions as possible.
func appendNops(out []byte, n int) []byte {
	forms := [][]byte{
		{0x90},
		{0x66, 0x90},
		{0x0f, 0x1f, 0x00},
		{0x0f, 0x1f, 0x40, 0x00},
		{0x0f, 0x1f, 0x44, 0x00, 0x00},
		{0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00},
		{0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00},
		{0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
		{0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
	}
	for n > 0 {
		k := min(n, len(forms))
		out = append(out, forms[k-1]...)
		n -= k
	}
	return out
}

// --- operands -------------------------------------------------------------

func (e *x86Encoder) operand(v Value) (x86Operand, error) {
	switch v.Kind {
	case NoValue:
		return x86Operand{}, nil
	case VReg:
		if v.ID < 0 || v.ID > 63 || x86RegFile.avail&(1<<uint(v.ID)) == 0 {
			return x86Operand{}, fmt.Errorf("invalid register color %d", v.ID)
		}
		if v.ID >= x86XMM0 {
			return x86Operand{kind: x86XMM, reg: v.ID - x86XMM0}, nil
		}
		return xreg(v.ID), nil
	case Immediate:
		return ximm(v.Imm), nil
	case StackSlot:
		if v.ID < 0 || v.ID%8 != 0 {
			return x86Operand{}, fmt.Errorf("invalid stack slot %d", v.ID)
		}
		return x86Operand{kind: x86Mem, disp: e.slotBase + int32(v.ID)}, nil
	}
	return x86Operand{}, fmt.Errorf("unsupported operand kind %d", v.Kind)
}

func (e *x86Encoder) emit(b ...byte) { e.code = append(e.code, b...) }

func (e *x86Encoder) emit32(v uint32) { e.code = binary.LittleEndian.AppendUint32(e.code, v) }

func rexByte(w bool, reg, index, base int) byte {
	b := byte(0x40)
	if w {
		b |= 8
	}
	if reg >= 8 {
		b |= 4
	}
	if index >= 8 {
		b |= 2
	}
	if base >= 8 {
		b |= 1
	}
	return b
}

// rm emits REX.W + opcode + ModRM (+SIB/disp) for `reg` and a register or
// [rsp+disp] r/m operand. ext is the /digit when the opcode uses one.
func (e *x86Encoder) rm(w bool, opcode []byte, reg int, rm x86Operand) {
	switch rm.kind {
	case x86Reg:
		rex := rexByte(w, reg, 0, rm.reg)
		if rex != 0x40 {
			e.emit(rex)
		}
		e.emit(opcode...)
		e.emit(0xc0 | byte(reg&7)<<3 | byte(rm.reg&7))
	case x86Mem:
		rex := rexByte(w, reg, 0, x86RSP)
		if rex != 0x40 {
			e.emit(rex)
		}
		e.emit(opcode...)
		switch {
		case rm.disp == 0:
			e.emit(0x04|byte(reg&7)<<3, 0x24)
		case rm.disp >= -128 && rm.disp <= 127:
			e.emit(0x44|byte(reg&7)<<3, 0x24, byte(int8(rm.disp)))
		default:
			e.emit(0x84|byte(reg&7)<<3, 0x24)
			e.emit32(uint32(rm.disp))
		}
	}
}

// byteRM is rm for byte-register forms: registers 4–7 need a REX prefix to
// mean SPL/BPL/SIL/DIL instead of AH/CH/DH/BH.
func (e *x86Encoder) byteRM(opcode []byte, reg int, rm x86Operand) {
	if rm.kind == x86Reg && rexByte(false, reg, 0, rm.reg) == 0x40 && (rm.reg >= 4 || reg >= 4) {
		e.emit(0x40)
	}
	e.rm(false, opcode, reg, rm)
}

// loadImm materializes a constant in a register with the shortest form.
// Zero uses xor, which clobbers the flags; see loadImmKeepFlags.
func (e *x86Encoder) loadImm(r int, v uint64) {
	if v == 0 {
		e.rm(false, []byte{0x31}, r, xreg(r)) // xor r32, r32
		return
	}
	e.loadImmKeepFlags(r, v)
}

// loadImmKeepFlags materializes a constant without touching the flags.
func (e *x86Encoder) loadImmKeepFlags(r int, v uint64) {
	switch {
	case v <= 0xffffffff:
		if r >= 8 {
			e.emit(0x41)
		}
		e.emit(0xb8 | byte(r&7))
		e.emit32(uint32(v))
	case fitsInt32(v):
		e.rm(true, []byte{0xc7}, 0, xreg(r))
		e.emit32(uint32(v))
	default:
		e.emit(rexByte(true, 0, 0, r), 0xb8|byte(r&7))
		e.code = binary.LittleEndian.AppendUint64(e.code, v)
	}
}

// inReg returns a register holding op, loading it into scratch if needed.
func (e *x86Encoder) inReg(op x86Operand, scratch int) int {
	switch op.kind {
	case x86Reg:
		return op.reg
	case x86Imm:
		e.loadImm(scratch, op.imm)
	case x86Mem:
		e.rm(true, []byte{0x8b}, scratch, op)
	case x86XMM:
		e.xmmStore(xreg(scratch), op.reg)
	}
	return scratch
}

// move copies src into dst.
func (e *x86Encoder) move(dst, src x86Operand) {
	switch {
	case dst.kind == x86None:
	case dst == src:
	case dst.kind == x86XMM:
		e.xmmLoad(dst.reg, src)
	case src.kind == x86XMM:
		e.xmmStore(dst, src.reg)
	case dst.kind == x86Reg:
		switch src.kind {
		case x86Reg:
			e.rm(true, []byte{0x89}, src.reg, dst)
		case x86Imm:
			e.loadImm(dst.reg, src.imm)
		case x86Mem:
			e.rm(true, []byte{0x8b}, dst.reg, src)
		}
	case dst.kind == x86Mem:
		if src.kind == x86Imm && fitsInt32(src.imm) {
			e.rm(true, []byte{0xc7}, 0, dst)
			e.emit32(uint32(src.imm))
			return
		}
		r := e.inReg(src, x86R11)
		e.rm(true, []byte{0x89}, r, dst)
	}
}

// alu emits a group-1 operation `dst op= src` (add/or/and/sub/xor/cmp) using
// immediate forms where possible. dst is a register or memory operand.
func (e *x86Encoder) alu(digit int, dst, src x86Operand) {
	switch {
	case src.kind == x86Imm && fitsInt8(src.imm):
		e.rm(true, []byte{0x83}, digit, dst)
		e.emit(byte(src.imm))
	case src.kind == x86Imm && fitsInt32(src.imm):
		e.rm(true, []byte{0x81}, digit, dst)
		e.emit32(uint32(src.imm))
	case src.kind == x86Reg:
		e.rm(true, []byte{byte(digit<<3 | 1)}, src.reg, dst)
	case dst.kind == x86Reg && src.kind == x86Mem:
		e.rm(true, []byte{byte(digit<<3 | 3)}, dst.reg, src)
	default:
		scratch := x86R11
		if dst.isReg(x86R11) {
			scratch = x86R10
		}
		r := e.inReg(src, scratch)
		e.rm(true, []byte{byte(digit<<3 | 1)}, r, dst)
	}
}

const (
	aluAdd = 0
	aluOr  = 1
	aluAnd = 4
	aluSub = 5
	aluXor = 6
	aluCmp = 7
)

// lea emits dst = base + index*scale + disp for register operands.
func (e *x86Encoder) lea(dst, base, index int, scale byte, disp int32) {
	e.memInst(0x8d, dst, base, index, scale, disp)
}

// memInst emits a 64-bit instruction with one opcode byte op (after a
// 0x0f escape when op > 0xff) whose ModRM reg field is reg and whose
// memory operand is [base + scale·index + disp] (no index when index < 0).
func (e *x86Encoder) memInst(op uint16, reg, base, index int, scale byte, disp int32) {
	rexIndex := 0
	if index >= 0 {
		rexIndex = index
	}
	e.emit(rexByte(true, reg, rexIndex, base))
	if op > 0xff {
		e.emit(byte(op >> 8))
	}
	e.emit(byte(op))
	mod := byte(0x80)
	switch {
	case disp == 0 && base&7 != x86RBP:
		mod = 0x00
	case disp >= -128 && disp <= 127:
		mod = 0x40
	}
	if index < 0 && base&7 != x86RSP {
		e.emit(mod | byte(reg&7)<<3 | byte(base&7))
	} else {
		idx := byte(4) // no index
		if index >= 0 {
			idx = byte(index & 7)
		}
		e.emit(mod|byte(reg&7)<<3|4, scaleBits(scale)<<6|idx<<3|byte(base&7))
	}
	switch mod {
	case 0x40:
		e.emit(byte(int8(disp)))
	case 0x80:
		e.emit32(uint32(disp))
	}
}

func scaleBits(s byte) byte {
	switch s {
	case 2:
		return 1
	case 4:
		return 2
	case 8:
		return 3
	}
	return 0
}

// compare emits `cmp a, b` (flags of a - b), preferring `test a, a` for a
// comparison with zero. a must not be an immediate.
func (e *x86Encoder) compare(a, b x86Operand) {
	if a.kind == x86Reg && b.kind == x86Imm && b.imm == 0 {
		e.rm(true, []byte{0x85}, a.reg, a)
		return
	}
	if a.kind == x86Mem && b.kind == x86Mem {
		r := e.inReg(b, x86R11)
		e.alu(aluCmp, a, xreg(r))
		return
	}
	e.alu(aluCmp, a, b)
}

// testBits emits `test a, b`: the flags of a & b, which it does not
// write. a must not be an immediate.
func (e *x86Encoder) testBits(a, b x86Operand) {
	switch {
	case b.kind == x86Imm && fitsInt32(b.imm):
		e.rm(true, []byte{0xf7}, 0, a)
		e.emit32(uint32(b.imm))
	case b.kind == x86Reg:
		e.rm(true, []byte{0x85}, b.reg, a)
	case a.kind == x86Reg && b.kind == x86Mem:
		e.rm(true, []byte{0x85}, a.reg, b)
	default:
		e.rm(true, []byte{0x85}, e.inReg(b, x86R11), a)
	}
}

// --- instructions -----------------------------------------------------------

func (e *x86Encoder) prologue() error {
	p := int64(e.popBytes)
	if p > 0 {
		// The CFA is the caller's rsp after the return, which pops the
		// stack parameters: the return address lies p below it.
		e.cfi(CFIDefCFAOffset, 0, 8+p)
		e.cfi(CFIOffset, x86DwarfRA, -(8 + p))
	}
	if e.landingPad {
		e.emit(x86Endbr64...)
	}
	for i, r := range e.saved {
		if r >= 8 {
			e.emit(0x41)
		}
		e.emit(0x50 | byte(r&7))
		if !e.isEntry {
			e.cfi(CFIDefCFAOffset, 0, int64(16+8*i)+p)
			e.cfi(CFIOffset, x86DwarfReg[r], -int64(16+8*i)-p)
		}
	}
	if e.frame > 0 {
		e.alu(aluSub, xreg(x86RSP), ximm(uint64(e.frame)))
		if !e.isEntry {
			e.cfi(CFIDefCFAOffset, 0, e.cfaOffset())
		}
	}
	if e.fn.C != nil {
		e.cEnter()
	}
	if e.isEntry && !e.freestanding {
		e.installStackGuard()
	}
	if e.isEntry && e.heap {
		e.mapArena()
		if e.profileBytes > 0 {
			e.move(xreg(x86R13), xreg(x86R15))
			e.alu(aluAdd, xreg(x86R15), ximm(uint64(e.profileBytes)))
		}
	}
	// Integer parameters arrive in RDI, RSI, RDX, RCX, R8 and R9, float
	// ones in XMM0–XMM7, the rest on the stack above the return address;
	// all move to their allocated locations as one parallel copy.
	var moves []x86Move
	var buf [16]int
	locs := x86RegFile.argLocs(buf[:0], e.fn.Signature())
	for _, inst := range e.fn.Blocks[0].Insts {
		if inst.Op != OpLoadParam {
			break
		}
		dst, err := e.operand(inst.Dst)
		if err != nil {
			return err
		}
		loc := locs[inst.B.Imm]
		src := x86Operand{kind: x86Mem, disp: int32(e.frame + 8*len(e.saved) + 8 + 8*(-1-loc))}
		if loc >= 0 {
			src, _ = e.operand(regValue(loc))
		}
		moves = append(moves, x86Move{dst: dst, src: src})
	}
	e.dbg.argsMoved = e.mark()
	e.parallelMove(moves)
	return nil
}

func (e *x86Encoder) epilogue() {
	e.dbg.epilogues = append(e.dbg.epilogues, e.mark())
	if e.fn.C != nil {
		e.cLeave()
	}
	unwound := !e.isEntry && (e.frame > 0 || len(e.saved) > 0)
	if unwound {
		e.cfi(CFIRemember, 0, 0)
	}
	p := int64(e.popBytes)
	if e.frame > 0 {
		e.alu(aluAdd, xreg(x86RSP), ximm(uint64(e.frame)))
		if unwound {
			e.cfi(CFIDefCFAOffset, 0, int64(8+8*len(e.saved))+p)
		}
	}
	for i := len(e.saved) - 1; i >= 0; i-- {
		r := e.saved[i]
		if r >= 8 {
			e.emit(0x41)
		}
		e.emit(0x58 | byte(r&7))
		if unwound {
			e.cfi(CFIDefCFAOffset, 0, int64(8+8*i)+p)
		}
	}
}

// leave ends an epilogue with ret or a tail jump: the code after it has the
// frame again.
func (e *x86Encoder) leave() {
	if !e.isEntry && (e.frame > 0 || len(e.saved) > 0) {
		e.cfi(CFIRestoreState, 0, 0)
	}
}

// cfaOffset is the CFA's distance above rsp in the function's body.
func (e *x86Encoder) cfaOffset() int64 {
	return int64(8 + 8*len(e.saved) + e.frame + e.popBytes)
}

// ret returns, popping the function's stack parameters.
func (e *x86Encoder) ret() {
	if e.popBytes == 0 {
		e.emit(0xc3)
		return
	}
	e.emit(0xc2) // ret imm16
	e.code = binary.LittleEndian.AppendUint16(e.code, uint16(e.popBytes))
}

// popped re-reserves the outgoing stack words a callee of signature sig
// popped on its return: the frame keeps its size between calls.
func (e *x86Encoder) popped(sig Signature) {
	pops := 8 * x86RegFile.popped(sig)
	if pops == 0 {
		return
	}
	if !e.isEntry {
		e.cfi(CFIDefCFAOffset, 0, e.cfaOffset()-int64(pops))
	}
	e.alu(aluSub, xreg(x86RSP), ximm(uint64(pops)))
	if !e.isEntry {
		e.cfi(CFIDefCFAOffset, 0, e.cfaOffset())
	}
}

type x86Move struct {
	dst, src x86Operand
}

func sameLocation(a, b x86Operand) bool {
	return a.kind == b.kind && ((a.kind == x86Reg || a.kind == x86XMM) && a.reg == b.reg || a.kind == x86Mem && a.disp == b.disp)
}

// parallelMove performs all moves as if simultaneously: a move whose
// destination no pending move still reads goes first; a remaining cycle is
// broken by parking one source in R11.
func (e *x86Encoder) parallelMove(moves []x86Move) {
	pending := moves[:0]
	for _, m := range moves {
		if m.dst.kind != x86None && !sameLocation(m.dst, m.src) && m.dst != m.src {
			pending = append(pending, m)
		}
	}
	read := func(loc x86Operand, skip int) bool {
		for i, m := range pending {
			if i != skip && sameLocation(m.src, loc) {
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
			e.moveVia(pending[i].dst, pending[i].src)
			pending = append(pending[:i], pending[i+1:]...)
			i--
			progress = true
		}
		if progress {
			continue
		}
		parked := pending[0].src
		e.move(xreg(x86R11), parked)
		for i := range pending {
			if sameLocation(pending[i].src, parked) {
				pending[i].src = xreg(x86R11)
			}
		}
	}
}

// moveVia is move with a memory-to-memory transfer through R10, so R11 can
// hold a parked cycle value meanwhile.
func (e *x86Encoder) moveVia(dst, src x86Operand) {
	if dst.kind == x86Mem && (src.kind == x86Mem || src.kind == x86Imm && !fitsInt32(src.imm)) {
		r := e.inReg(src, x86R10)
		e.rm(true, []byte{0x89}, r, dst)
		return
	}
	e.move(dst, src)
}

func (e *x86Encoder) instruction(inst *Inst) error {
	dst, err := e.operand(inst.Dst)
	if err != nil {
		return err
	}
	a, err := e.operand(inst.A)
	if err != nil {
		return err
	}
	b, err := e.operand(inst.B)
	if err != nil {
		return err
	}
	switch inst.Op {
	case OpMov:
		e.move(dst, a)
	case OpFAdd, OpFSub, OpFMul, OpFDiv, OpFSqrt, OpFEq, OpFNe, OpFLt, OpFLe, OpIntToFloat, OpFloatToInt:
		e.float(inst, dst, a, b)
	case OpAdd:
		e.add(dst, a, b)
	case OpSub:
		e.sub(dst, a, b)
	case OpAnd:
		e.bitwise(aluAnd, dst, a, b)
	case OpOr:
		e.bitwise(aluOr, dst, a, b)
	case OpXor:
		e.bitwise(aluXor, dst, a, b)
	case OpMul:
		e.mul(dst, a, b)
	case OpMulHi:
		e.mulHi(5, dst, a, b)
	case OpUMulHi:
		e.mulHi(4, dst, a, b)
	case OpAddChecked, OpSubChecked, OpMulChecked:
		e.checked(inst.Op, dst, a, b)
	case OpDiv, OpMod:
		e.divMod(inst.Op == OpDiv, dst, a, b)
	case OpShl:
		e.shift(4, dst, a, b)
	case OpSar:
		e.shift(7, dst, a, b)
	case OpPopcnt, OpClz, OpCtz:
		e.bitCount(inst.Op, dst, a)
	case OpAndNot:
		e.andNot(dst, a, b)
	case OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe:
		cond, _ := CondOf(inst.Op)
		e.set(cond, dst, a, b)
	case OpSelect:
		c, err := e.operand(inst.C)
		if err != nil {
			return err
		}
		d, err := e.operand(inst.D)
		if err != nil {
			return err
		}
		e.selectValue(inst.Cmp, dst, a, b, c, d)
	case OpCall:
		return e.call(inst, dst)
	case OpArgv:
		// The kernel leaves argc at the initial rsp, the entry frame below.
		if dst.kind == x86Reg {
			e.lea(dst.reg, x86RSP, -1, 1, int32(e.frame))
		} else {
			e.lea(x86R10, x86RSP, -1, 1, int32(e.frame))
			e.move(dst, xreg(x86R10))
		}
	case OpAlloc:
		return e.alloc(dst, a)
	case OpLoad:
		base, index, disp, err := e.element(a, b)
		if err != nil {
			return err
		}
		switch dst.kind {
		case x86Reg:
			e.memInst(0x8b, dst.reg, base, index, 8, disp) // mov r, [elem]
		case x86XMM:
			e.emit(0x66)
			e.memInst(0x0f6e, dst.reg, base, index, 8, disp) // movq xmm, [elem]
		default:
			e.memInst(0x8b, x86R11, base, index, 8, disp)
			e.move(dst, xreg(x86R11))
		}
	case OpStore:
		c, err := e.operand(inst.C)
		if err != nil {
			return err
		}
		if b.kind == x86Mem {
			// The index and a non-register value would both need R11.
			if err := e.memAddr(a, b); err != nil {
				return err
			}
			e.storeR10(c)
			break
		}
		base, index, disp, err := e.element(a, b)
		if err != nil {
			return err
		}
		switch {
		case c.kind == x86XMM:
			e.emit(0x66)
			e.memInst(0x0f7e, c.reg, base, index, 8, disp) // movq [elem], xmm
		case c.kind == x86Imm && fitsInt32(c.imm):
			e.memInst(0xc7, 0, base, index, 8, disp) // mov qword [elem], imm32
			e.emit32(uint32(c.imm))
		default:
			e.memInst(0x89, e.inReg(c, x86R11), base, index, 8, disp) // mov [elem], r
		}
	case OpStoreByte:
		c, err := e.operand(inst.C)
		if err != nil {
			return err
		}
		base := e.inReg(a, x86R10)
		if b.kind == x86Imm {
			e.lea(x86R10, base, -1, 1, int32(b.imm))
		} else {
			e.lea(x86R10, base, e.inReg(b, x86R11), 1, 0)
		}
		v := e.inReg(c, x86R11)
		e.emit(rexByte(false, v, 0, x86R10)|0x40, 0x88, byte(v&7)<<3|byte(x86R10&7)) // mov byte [r10], v8
	case OpLoadByte:
		base := e.inReg(a, x86R10)
		if b.kind == x86Imm {
			e.lea(x86R10, base, -1, 1, int32(b.imm))
		} else {
			e.lea(x86R10, base, e.inReg(b, x86R11), 1, 0)
		}
		e.emit(0x45, 0x0f, 0xb6, 0x12) // movzx r10d, byte [r10]
		e.move(dst, xreg(x86R10))
	case OpSys:
		return e.sys(inst, dst)
	case OpProfileBase:
		e.move(dst, xreg(x86R13))
	case OpDataAddr:
		e.dataAddr(inst, dst)
	case OpAtomic:
		return e.atomic(inst, dst)
	case OpSpawn:
		return e.spawn(inst)
	case OpJoin:
		return e.join(inst, dst)
	case OpFence:
		if inst.Target == fenceIO {
			e.calls = append(e.calls, x86Patch{at: len(e.code), device: true})
		}
		e.emit(0x0f, 0xae, 0xf0) // mfence (device accesses too: x86 orders uncached memory)
	case OpFuncAddr:
		e.funcAddr(inst, dst)
	case OpCallIndirect:
		return e.callIndirect(inst, dst)
	case OpMMIORead:
		e.mmioRead(inst, dst, a)
	case OpMMIOWrite:
		c, err := e.operand(inst.C)
		if err != nil {
			return err
		}
		e.mmioWrite(inst, a, c)
	case OpPrefetch:
		if b.kind == x86Imm && int64(b.imm)*8 != int64(int32(int64(b.imm)*8)) {
			return nil // a constant address past any array: nothing to fetch
		}
		if err := e.memAddr(a, b); err != nil {
			return err
		}
		e.emit(0x41, 0x0f, 0x18, 0x0a) // prefetcht0 [r10]
	case OpVector:
		return e.vector(inst)
	case OpHeapMark:
		e.move(dst, xreg(x86R15))
	case OpHeapReset:
		e.move(xreg(x86R15), a)
	case OpLoadParam:
		return fmt.Errorf("parameter load outside the entry block head")
	case OpPhi:
		return fmt.Errorf("phi reached the encoder")
	default:
		return fmt.Errorf("unsupported opcode %d", inst.Op)
	}
	return nil
}

// immOperand reports whether op is an immediate usable as a sign-extended
// 32-bit instruction field.
func imm32(op x86Operand) bool { return op.kind == x86Imm && fitsInt32(op.imm) }

func (e *x86Encoder) add(dst, a, b x86Operand) {
	if a.kind == x86Imm && b.kind != x86Imm {
		a, b = b, a
	}
	switch {
	case dst.kind == x86Reg && sameLocation(a, dst):
		e.alu(aluAdd, dst, b)
	case dst.kind == x86Reg && sameLocation(b, dst):
		e.alu(aluAdd, dst, a)
	case dst.kind == x86Reg && a.kind == x86Reg && b.kind == x86Reg:
		e.lea(dst.reg, a.reg, b.reg, 1, 0)
	case dst.kind == x86Reg && a.kind == x86Reg && imm32(b):
		e.lea(dst.reg, a.reg, -1, 1, int32(b.imm))
	case dst.kind == x86Mem && sameLocation(a, dst) && (b.kind == x86Reg || imm32(b)):
		e.alu(aluAdd, dst, b)
	case dst.kind == x86Reg:
		e.move(dst, a)
		e.alu(aluAdd, dst, b)
	default:
		r := e.inReg(a, x86R11)
		if r != x86R11 {
			e.move(xreg(x86R11), a)
		}
		e.alu(aluAdd, xreg(x86R11), b)
		e.move(dst, xreg(x86R11))
	}
}

func (e *x86Encoder) sub(dst, a, b x86Operand) {
	switch {
	case dst.kind == x86Reg && sameLocation(a, dst):
		e.alu(aluSub, dst, b)
	case dst.kind == x86Reg && sameLocation(b, dst):
		// dst = a - dst  ==  -(dst) + a
		e.rm(true, []byte{0xf7}, 3, dst)
		if !(a.kind == x86Imm && a.imm == 0) {
			e.alu(aluAdd, dst, a)
		}
	case dst.kind == x86Reg && a.kind == x86Reg && imm32(b) && fitsInt32(-b.imm):
		e.lea(dst.reg, a.reg, -1, 1, int32(-b.imm))
	case dst.kind == x86Reg:
		e.move(dst, a)
		e.alu(aluSub, dst, b)
	case dst.kind == x86Mem && sameLocation(a, dst) && (b.kind == x86Reg || imm32(b)):
		e.alu(aluSub, dst, b)
	default:
		e.move(xreg(x86R11), a)
		e.alu(aluSub, xreg(x86R11), b)
		e.move(dst, xreg(x86R11))
	}
}

func (e *x86Encoder) bitwise(digit int, dst, a, b x86Operand) {
	if a.kind == x86Imm && b.kind != x86Imm {
		a, b = b, a
	}
	switch {
	case sameLocation(a, dst) && (dst.kind == x86Reg || b.kind == x86Reg || imm32(b)):
		e.alu(digit, dst, b)
	case dst.kind == x86Reg && sameLocation(b, dst):
		e.alu(digit, dst, a)
	case dst.kind == x86Reg:
		e.move(dst, a)
		e.alu(digit, dst, b)
	default:
		e.move(xreg(x86R11), a)
		e.alu(digit, xreg(x86R11), b)
		e.move(dst, xreg(x86R11))
	}
}

func (e *x86Encoder) mul(dst, a, b x86Operand) {
	if a.kind == x86Imm && b.kind != x86Imm {
		a, b = b, a
	}
	r := x86R11
	if dst.kind == x86Reg {
		r = dst.reg
	}
	switch {
	case imm32(b) && a.kind != x86Imm:
		// imul r, r/m, imm (three-address)
		if fitsInt8(b.imm) {
			e.rm(true, []byte{0x6b}, r, a)
			e.emit(byte(b.imm))
		} else {
			e.rm(true, []byte{0x69}, r, a)
			e.emit32(uint32(b.imm))
		}
	case sameLocation(xreg(r), a):
		e.imulRM(r, b)
	case sameLocation(xreg(r), b):
		e.imulRM(r, a)
	default:
		e.move(xreg(r), a)
		e.imulRM(r, b)
	}
	e.move(dst, xreg(r))
}

func (e *x86Encoder) imulRM(r int, src x86Operand) {
	if src.kind == x86Imm {
		s := x86R11
		if r == x86R11 {
			s = x86R10
		}
		e.loadImm(s, src.imm)
		src = xreg(s)
	}
	e.rm(true, []byte{0x0f, 0xaf}, r, src)
}

// mulHi emits the one-operand imul (digit 5) or mul (digit 4), which
// leave the signed or unsigned 128-bit product in RDX:RAX, and takes RDX.
func (e *x86Encoder) mulHi(digit int, dst, a, b x86Operand) {
	if b.isReg(x86RAX) {
		a, b = b, a
	}
	if b.kind == x86Imm {
		e.loadImm(x86R11, b.imm)
		b = xreg(x86R11)
	}
	e.move(xreg(x86RAX), a)
	e.rm(true, []byte{0xf7}, digit, b) // (i)mul r/m: RDX:RAX = RAX * r/m
	e.move(dst, xreg(x86RDX))
}

func (e *x86Encoder) divMod(quotient bool, dst, a, b x86Operand) {
	if b.kind == x86Imm || b.isReg(x86RAX) || b.isReg(x86RDX) {
		e.move(xreg(x86R11), b)
		b = xreg(x86R11)
	}
	e.move(xreg(x86RAX), a)
	e.emit(0x48, 0x99)             // cqo
	e.rm(true, []byte{0xf7}, 7, b) // idiv r/m
	if quotient {
		e.move(dst, xreg(x86RAX))
	} else {
		e.move(dst, xreg(x86RDX))
	}
}

// shift emits shl (digit 4) or sar (digit 7).
func (e *x86Encoder) shift(digit int, dst, a, b x86Operand) {
	if b.kind == x86Imm {
		count := byte(b.imm & 63)
		if a.kind == x86Imm {
			op := OpShl
			if digit == 7 {
				op = OpSar
			}
			v, _ := evalOp(op, a.imm, b.imm)
			e.move(dst, ximm(v))
			return
		}
		if count == 0 {
			e.move(dst, a)
			return
		}
		if digit == 4 && count == 1 && dst.kind == x86Reg && a.kind == x86Reg && a.reg != dst.reg {
			e.lea(dst.reg, a.reg, a.reg, 1, 0)
			return
		}
		target := dst
		if dst.kind == x86Mem && !sameLocation(a, dst) {
			target = xreg(x86R11)
		}
		e.move(target, a)
		if count == 1 {
			e.rm(true, []byte{0xd1}, digit, target)
		} else {
			e.rm(true, []byte{0xc1}, digit, target)
			e.emit(count)
		}
		e.move(dst, target)
		return
	}
	if e.cpu.Has(FeatureBMI2) {
		e.shiftBMI2(digit, dst, a, b)
		return
	}
	// Variable count: the count must be in CL. The allocator keeps no value
	// that lives across this instruction in RCX.
	if dst.kind == x86Reg && dst.reg != x86RCX && !b.isReg(dst.reg) {
		e.move(dst, a)
		e.move(xreg(x86RCX), b)
		e.rm(true, []byte{0xd3}, digit, dst)
		return
	}
	e.move(xreg(x86R11), a)
	e.move(xreg(x86RCX), b)
	e.rm(true, []byte{0xd3}, digit, xreg(x86R11))
	e.move(dst, xreg(x86R11))
}

func (e *x86Encoder) set(cond Cond, dst, a, b x86Operand) {
	if a.kind == x86Imm && b.kind == x86Imm {
		v := uint64(0)
		if cond.Holds(a.imm, b.imm) {
			v = 1
		}
		e.move(dst, ximm(v))
		return
	}
	if a.kind == x86Imm {
		a, b, cond = b, a, cond.Swapped()
	}
	// R10, not R11: the compare may need R11 for an operand.
	r := x86R10
	if dst.kind == x86Reg {
		r = dst.reg
	}
	clearFirst := !sameLocation(xreg(r), a) && !sameLocation(xreg(r), b)
	if clearFirst {
		e.loadImm(r, 0) // xor r, r before the compare: no partial-register merge
	}
	e.compare(a, b)
	e.byteRM([]byte{0x0f, 0x90 | x86CondCode(cond)}, 0, xreg(r))
	if !clearFirst {
		e.byteRM([]byte{0x0f, 0xb6}, r, xreg(r)) // movzx r32, r8
	}
	e.move(dst, xreg(r))
}

// scaledAdd fuses `r = shl a, k; r = add r, b` (k in 1..3, all registers)
// into `lea r, [b + a*2^k]`. Writing r over the shifted value proves the
// allocator considers it dead after the add, so the fusion is exact.
func (e *x86Encoder) scaledAdd(shl, add *Inst) bool {
	if shl.Op != OpShl || add.Op != OpAdd || shl.B.Kind != Immediate ||
		shl.B.Imm < 1 || shl.B.Imm > 3 || shl.Dst.Kind != VReg || shl.A.Kind != VReg || add.Dst != shl.Dst {
		return false
	}
	other := add.B
	if add.A != shl.Dst {
		if add.B != shl.Dst {
			return false
		}
		other = add.A
	}
	if other.Kind != VReg || other == shl.Dst {
		return false
	}
	e.lea(shl.Dst.ID, other.ID, shl.A.ID, byte(1)<<shl.B.Imm, 0)
	return true
}

// tailCall makes the tail call inst a jump: the arguments are placed as
// for a call, the frame is torn down and the callee entered with this
// function's return address, so it returns to this function's caller.
// Without stack arguments on either side that is the epilogue and jmp.
// Otherwise tailShuffle moves the callee's stack arguments to end where
// this function's stack parameters end (both pop theirs: the caller
// finds rsp where it expects it), the return address below them.
func (e *x86Encoder) tailCall(inst *Inst) error {
	sig, ok := callSig(e.sigs, inst)
	if !ok || len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("call to %q does not match its signature", inst.Target)
	}
	if sig.Result != e.fn.Result {
		return fmt.Errorf("the tail call of %q returns its result in another register class", inst.Target)
	}
	var code x86Operand
	if inst.Op == OpCallIndirect {
		var err error
		if code, err = e.operand(inst.A); err != nil {
			return err
		}
		if code.kind != x86Reg && code.kind != x86Mem {
			return fmt.Errorf("indirect tail call through %s", inst.A)
		}
	}
	if err := e.placeArguments(inst, sig); err != nil {
		return err
	}
	if inst.Op == OpCallIndirect {
		// The epilogue restores the callee-saved registers and frees
		// the spill slots, either of which may hold the code address:
		// RAX, neither an argument register nor saved, keeps it.
		e.move(xreg(x86RAX), code)
	}
	pops := 8 * x86RegFile.popped(sig)
	shuffled := e.popBytes != 0 || pops != 0
	if shuffled {
		e.tailShuffle(x86RegFile.stackArgs(sig), pops)
	} else {
		e.epilogue()
	}
	if inst.Op == OpCallIndirect {
		e.calls = append(e.calls, x86Patch{at: len(e.code), target: inst.Target, indirect: true})
		e.rm(false, []byte{0xff}, 4, xreg(x86RAX)) // jmp rax
	} else {
		e.emit(0xe9)
		e.calls = append(e.calls, x86Patch{at: len(e.code), target: inst.Target})
		e.emit32(0)
	}
	if shuffled {
		e.cfi(CFIRestoreState, 0, 0)
	} else {
		e.leave()
	}
	return nil
}

// tailShuffle tears the frame down for a tail call whose callee pops
// pops bytes of stack arguments, words of them its parameters, which
// placeArguments stored in the outgoing area; this function pops
// popBytes. The callee's rsp lies shift above rsp, so its return address
// is at [rsp + shift] and its stack word j at [rsp + shift + 8 + 8j]:
//
//	mov r11, [rsp + s]                    ; the return address
//	mov reg, [rsp + frame + 8k]           ; each saved register
//	mov r10, [rsp + 8j]                   ; j = words−1 … 0
//	mov [rsp + shift + 8 + 8j], r10
//	mov [rsp + shift], r11
//	add rsp, shift
//
// with s = frame + 8·saved and shift = s + popBytes − pops, at least 8
// more than its stack arguments reach: the frame's outgoing area holds
// pops bytes. Each word moves up, so copying from the top down never
// overwrites one not yet copied, and nothing is written below rsp.
func (e *x86Encoder) tailShuffle(words, pops int) {
	e.dbg.epilogues = append(e.dbg.epilogues, e.mark())
	s := e.frame + 8*len(e.saved)
	shift := s + e.popBytes - pops
	mem := func(disp int) x86Operand { return x86Operand{kind: x86Mem, disp: int32(disp)} }
	e.cfi(CFIRemember, 0, 0)
	e.rm(true, []byte{0x8b}, x86R11, mem(s))
	e.cfi(CFIRegister, x86DwarfRA, int64(x86DwarfReg[x86R11]))
	for i, r := range e.saved {
		e.rm(true, []byte{0x8b}, r, mem(e.frame+8*(len(e.saved)-1-i)))
		e.cfi(CFISameValue, x86DwarfReg[r], 0)
	}
	for j := words - 1; j >= 0; j-- {
		e.rm(true, []byte{0x8b}, x86R10, mem(8*j))
		e.rm(true, []byte{0x89}, x86R10, mem(shift+8+8*j))
	}
	e.rm(true, []byte{0x89}, x86R11, mem(shift))
	e.cfi(CFIOffset, x86DwarfRA, -int64(8+pops))
	e.alu(aluAdd, xreg(x86RSP), ximm(uint64(shift)))
	e.cfi(CFIDefCFAOffset, 0, int64(8+pops))
}

// selectValue emits dst = (a cond b) ? c : d with CMP (TEST for a bit test)
// and CMOVcc. The compare comes first (it may use R11); immediates are then
// loaded with flag-safe moves, and the result is built in dst's register (or
// R10 for a spill slot) so that every input is read before dst is written.
func (e *x86Encoder) selectValue(cond Cond, dst, a, b, c, d x86Operand) {
	if cond == CondNZ {
		b = ximm(0)
	}
	if a.kind == x86Imm && b.kind == x86Imm {
		if cond.Holds(a.imm, b.imm) {
			e.move(dst, c)
		} else {
			e.move(dst, d)
		}
		return
	}
	if a.kind == x86Imm {
		a, b, cond = b, a, cond.Swapped()
	}
	switch {
	case cond == CondTestZ || cond == CondTestNZ:
		e.testBits(a, b)
	case a.kind == x86Mem && b.kind == x86Imm && b.imm == 0:
		e.alu(aluCmp, a, b)
	default:
		e.compare(a, b)
	}
	r := x86R10
	if dst.kind == x86Reg {
		r = dst.reg
	}
	source := func(op x86Operand) x86Operand {
		if op.kind == x86Imm {
			e.loadImmKeepFlags(x86R11, op.imm)
			return xreg(x86R11)
		}
		return op
	}
	cmov := func(cc byte, src x86Operand) { e.rm(true, []byte{0x0f, 0x40 | cc}, r, src) }
	cc := x86CondCode(cond)
	switch {
	case c.isReg(r):
		cmov(cc^1, source(d))
	case d.isReg(r):
		cmov(cc, source(c))
	default:
		switch d.kind {
		case x86Imm:
			e.loadImmKeepFlags(r, d.imm)
		default:
			e.move(xreg(r), d)
		}
		cmov(cc, source(c))
	}
	if dst.kind == x86Mem {
		e.move(dst, xreg(r))
	}
}

func (e *x86Encoder) call(inst *Inst, dst x86Operand) error {
	if err := e.callArguments(inst); err != nil {
		return err
	}
	sig := e.sigs[inst.Target]
	if sig.C != nil {
		e.cCallBefore(sig)
	}
	e.emit(0xe8)
	e.calls = append(e.calls, x86Patch{at: len(e.code), target: inst.Target})
	e.emit32(0)
	if sig.C != nil {
		e.cCallAfter(sig)
	}
	e.popped(sig)
	result, _ := e.operand(regValue(x86RegFile.resultColor(sig)))
	e.move(dst, result)
	return nil
}

func (e *x86Encoder) callArguments(inst *Inst) error {
	if inst.Target == "" {
		return fmt.Errorf("call without target")
	}
	sig, ok := e.sigs[inst.Target]
	if !ok {
		return fmt.Errorf("call to %q does not match its signature", inst.Target)
	}
	return e.placeArguments(inst, sig)
}

// placeArguments moves inst's arguments where signature sig takes them.
func (e *x86Encoder) placeArguments(inst *Inst, sig Signature) error {
	if len(sig.Params) != len(inst.Args) {
		return fmt.Errorf("call to %q does not match its signature", inst.Target)
	}
	var buf [16]int
	locs := x86RegFile.argLocs(buf[:0], sig)
	// Stack arguments go to the outgoing area first: storing them reads
	// only their sources and the R10 scratch register.
	for i, loc := range locs {
		if loc >= 0 {
			continue
		}
		src, err := e.operand(inst.Args[i])
		if err != nil {
			return err
		}
		e.moveVia(x86Operand{kind: x86Mem, disp: int32(8 * (-1 - loc))}, src)
	}
	moves := make([]x86Move, 0, len(locs))
	for i, loc := range locs {
		if loc < 0 {
			continue
		}
		src, err := e.operand(inst.Args[i])
		if err != nil {
			return err
		}
		dst, _ := e.operand(regValue(loc))
		moves = append(moves, x86Move{dst: dst, src: src})
	}
	e.parallelMove(moves)
	return nil
}

// terminator emits the block's exit and returns the symbolic branches that
// follow its body.
func (e *x86Encoder) terminator(t *Term) ([]x86Jump, error) {
	jump := func(cc byte, target string) x86Jump { return x86Jump{cc: cc, target: target} }
	switch t.Kind {
	case TermBranch:
		if t.Then == e.nextLabel {
			return nil, nil
		}
		return []x86Jump{jump(0xff, t.Then)}, nil
	case TermReturn:
		v, err := e.operand(t.Value)
		if err != nil {
			return nil, err
		}
		result, _ := e.operand(regValue(x86RegFile.resultColor(e.fn.Signature())))
		e.move(result, v)
		e.epilogue()
		e.ret()
		e.leave()
		return nil, nil
	case TermExit:
		v, err := e.operand(t.Value)
		if err != nil {
			return nil, err
		}
		if v.kind == x86Imm {
			e.loadImm(x86RDI, v.imm&0xffffffff)
		} else {
			e.move(xreg(x86RDI), v)
		}
		e.halt()
		return nil, nil
	case TermIf:
		a, err := e.operand(t.A)
		if err != nil {
			return nil, err
		}
		b, err := e.operand(t.B)
		if err != nil {
			return nil, err
		}
		cond := t.Cmp
		if cond == CondNZ {
			b = ximm(0)
		}
		if a.kind == x86Imm && b.kind == x86Imm {
			target := t.Else
			if cond.Holds(a.imm, b.imm) {
				target = t.Then
			}
			if target == e.nextLabel {
				return nil, nil
			}
			return []x86Jump{jump(0xff, target)}, nil
		}
		if a.kind == x86Imm {
			a, b, cond = b, a, cond.Swapped()
		}
		switch {
		case cond == CondTestZ || cond == CondTestNZ:
			e.testBits(a, b)
		case a.kind == x86Mem && b.kind == x86Imm && b.imm == 0:
			e.alu(aluCmp, a, b)
		default:
			e.compare(a, b)
		}
		cc := x86CondCode(cond)
		switch {
		case t.Then == e.nextLabel:
			return []x86Jump{jump(cc^1, t.Else)}, nil
		case t.Else == e.nextLabel:
			return []x86Jump{jump(cc, t.Then)}, nil
		default:
			return []x86Jump{jump(cc, t.Then), jump(0xff, t.Else)}, nil
		}
	}
	return nil, fmt.Errorf("unknown terminator %d", t.Kind)
}

// The arena of an allocating program is one anonymous mapping reserved at
// startup with MAP_NORESERVE: the kernel commits its pages when they are
// first touched, so the arena grows on demand while allocation stays a
// pointer bump against a fixed limit and release a region reset. The
// reservation starts at arenaReserve bytes and halves while the kernel
// refuses it (strict overcommit), down to arenaMinimum; below that the
// program exits with allocTrapCode. Wasm grows its memory instead and
// starts with arenaBytes.
const (
	arenaReserve = 1 << 36
	arenaMinimum = 4 << 20
	arenaBytes   = 4 << 20
	// mmap arguments: PROT_READ|PROT_WRITE and
	// MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE.
	mmapProt  = 0x3
	mmapFlags = 0x4022
)

// flushOutput calls hi%flush on an exit path of a function whose module
// buffers standard output. Nothing is live: the program ends next.
func (e *x86Encoder) flushOutput() {
	if !e.flush {
		return
	}
	e.emit(0xe8) // call hi%flush
	e.calls = append(e.calls, x86Patch{at: len(e.code), target: rtFlush})
	e.emit32(0)
}

// halt ends the program with the status in RDI: exit_group, or in
// freestanding code a jump to the startup object's hi_halt.
func (e *x86Encoder) halt() {
	if e.freestanding {
		e.emit(0xe9) // jmp hi_halt
		e.calls = append(e.calls, x86Patch{at: len(e.code), target: rtHalt})
		e.emit32(0)
		return
	}
	e.loadImm(x86RAX, x86ExitGroup)
	e.emit(0x0f, 0x05) // syscall
}

// mapArena reserves the arena and leaves its base in R15 and its end in R14.
// It runs before anything is live, so the system call's clobbers do not
// matter. Freestanding code takes the startup object's arena instead.
func (e *x86Encoder) mapArena() {
	if e.freestanding {
		e.dataAddr(&Inst{Target: rtArenaStart}, xreg(x86R15))
		e.dataAddr(&Inst{Target: rtArenaEnd}, xreg(x86R14))
		return
	}
	e.loadImm(x86RSI, arenaReserve)
	loop := len(e.code)
	e.loadImm(x86RDI, 0)
	e.loadImm(x86RDX, mmapProt)
	e.loadImm(x86R10, mmapFlags)
	e.loadImm(x86R8, ^uint64(0))
	e.loadImm(x86R9, 0)
	e.loadImm(x86RAX, 9) // mmap
	e.emit(0x0f, 0x05)
	e.alu(aluCmp, xreg(x86RAX), ximm(^uint64(4095))) // errors are -4095..-1
	jb := len(e.code)
	e.emit(0x72, 0)                           // jb ok
	e.rm(true, []byte{0xd1}, 5, xreg(x86RSI)) // shr rsi, 1
	e.alu(aluCmp, xreg(x86RSI), ximm(arenaMinimum))
	back := len(e.code)
	e.emit(0x73, byte(int8(loop-(back+2)))) // jae loop
	e.loadImm(x86RDI, allocTrapCode)
	e.loadImm(x86RAX, x86ExitGroup)
	e.emit(0x0f, 0x05)
	ok := len(e.code)
	e.code[jb+1] = byte(ok - (jb + 2))
	e.move(xreg(x86R15), xreg(x86RAX))
	e.lea(x86R14, x86RAX, x86RSI, 1, 0)
}

// The stack guard: Linux keeps a guard gap below the main thread's stack
// (and the arena is mapped below the stack's rlimit gap), so running off
// the stack faults. The entry installs a SIGSEGV and SIGBUS handler that
// exits with stackOverflowExitCode; it runs on an alternate signal stack
// of altStackBytes, mapped at startup, because the overflowed stack has no
// room for a signal frame.
const (
	altStackBytes     = 64 << 10
	x86Sigaltstack    = 131
	x86RtSigaction    = 13
	sigSEGV           = 11
	sigBUS            = 7
	saOnStackRestorer = 0x0c000000 // SA_ONSTACK | SA_RESTORER (x86-64 requires a restorer)
	mmapAnonFlags     = 0x22       // MAP_PRIVATE | MAP_ANONYMOUS
)

// installStackGuard emits the entry's stack guard: the handler (skipped),
// the alternate stack's mapping (exit 71 when refused), sigaltstack, and
// rt_sigaction for SIGSEGV and SIGBUS with the structures built on the
// stack and popped again. Nothing is live yet; it clobbers the system
// call registers.
func (e *x86Encoder) installStackGuard() {
	ibt := e.cpu.Has(FeatureIBT)
	skip := byte(12)
	if ibt {
		skip += byte(len(x86Endbr64))
	}
	e.emit(0xeb, skip) // jmp over the handler
	handler := len(e.code)
	if ibt {
		// The kernel enters the handler like an indirect call.
		e.emit(x86Endbr64...)
	}
	e.loadImm(x86RDI, stackOverflowExitCode)
	e.loadImm(x86RAX, x86ExitGroup)
	e.emit(0x0f, 0x05) // syscall
	e.loadImm(x86RDI, 0)
	e.loadImm(x86RSI, altStackBytes)
	e.loadImm(x86RDX, mmapProt)
	e.loadImm(x86R10, mmapAnonFlags)
	e.loadImm(x86R8, ^uint64(0))
	e.loadImm(x86R9, 0)
	e.loadImm(x86RAX, 9) // mmap
	e.emit(0x0f, 0x05)
	e.alu(aluCmp, xreg(x86RAX), ximm(^uint64(4095))) // errors are -4095..-1
	e.emit(0x72, 12)                                 // jb mapped
	e.loadImm(x86RDI, allocTrapCode)
	e.loadImm(x86RAX, x86ExitGroup)
	e.emit(0x0f, 0x05)
	// stack_t {ss_sp, ss_flags, ss_size}
	e.emit(0x68)
	e.emit32(altStackBytes) // push ss_size
	e.emit(0x6a, 0)         // push ss_flags
	e.emit(0x50)            // push ss_sp (rax)
	e.move(xreg(x86RDI), xreg(x86RSP))
	e.loadImm(x86RSI, 0)
	e.loadImm(x86RAX, x86Sigaltstack)
	e.emit(0x0f, 0x05)
	// struct sigaction {handler, flags, restorer, mask}
	e.emit(0x6a, 0) // push sa_mask
	e.emit(0x48, 0x8d, 0x0d)
	e.emit32(uint32(int32(handler - (len(e.code) + 4)))) // lea rcx, [rip + handler]
	e.emit(0x51)                                         // push sa_restorer
	e.emit(0x68)
	e.emit32(saOnStackRestorer) // push sa_flags
	e.emit(0x51)                // push sa_handler
	e.move(xreg(x86RSI), xreg(x86RSP))
	e.loadImm(x86RDX, 0)
	e.loadImm(x86R10, 8) // sizeof(sigset_t)
	for _, sig := range []uint64{sigSEGV, sigBUS} {
		e.loadImm(x86RDI, sig)
		e.loadImm(x86RAX, x86RtSigaction)
		e.emit(0x0f, 0x05)
	}
	e.alu(aluAdd, xreg(x86RSP), ximm(56))
}

// allocTrapCode is the exit status when the arena is exhausted.
const allocTrapCode = 71

// memAddr leaves base + index*8 in R10.
func (e *x86Encoder) memAddr(base, index x86Operand) error {
	b := e.inReg(base, x86R10)
	if index.kind == x86Imm {
		d := int64(index.imm) * 8
		if d != int64(int32(d)) {
			return fmt.Errorf("array offset %d out of range", int64(index.imm))
		}
		e.lea(x86R10, b, -1, 1, int32(d))
		return nil
	}
	i := e.inReg(index, x86R11)
	e.lea(x86R10, b, i, 8, 0)
	return nil
}

// element puts the operands of the word index of the block at base in
// registers for a memory operand [base + 8·index + disp]: base in R10 and
// index in R11 unless they are registers; a constant index is the
// displacement (index −1).
func (e *x86Encoder) element(base, index x86Operand) (b, i int, disp int32, err error) {
	b = e.inReg(base, x86R10)
	if index.kind == x86Imm {
		d := int64(index.imm) * 8
		if d != int64(int32(d)) {
			return 0, 0, 0, fmt.Errorf("array offset %d out of range", int64(index.imm))
		}
		return b, -1, int32(d), nil
	}
	return b, e.inReg(index, x86R11), 0, nil
}

// storeR10 emits mov [r10], v.
func (e *x86Encoder) storeR10(v x86Operand) {
	if v.kind == x86XMM {
		e.emit(0x66, rexByte(true, v.reg, 0, x86R10), 0x0f, 0x7e, byte(v.reg&7)<<3|byte(x86R10&7)) // movq [r10], xmm
		return
	}
	if v.kind == x86Imm && fitsInt32(v.imm) {
		e.emit(rexByte(true, 0, 0, x86R10), 0xc7, byte(x86R10&7))
		e.emit32(uint32(v.imm))
		return
	}
	r := e.inReg(v, x86R11)
	e.emit(rexByte(true, r, 0, x86R10), 0x89, byte(r&7)<<3|byte(x86R10&7))
}

// alloc bumps the arena pointer by words*8 after checking, without
// overflow, that words ≤ (limit − pointer)/8; it exits with
// allocTrapCode otherwise.
func (e *x86Encoder) alloc(dst, words x86Operand) error {
	e.move(xreg(x86R11), xreg(x86R14))
	e.rm(true, []byte{0x29}, x86R15, xreg(x86R11)) // sub r11, r15
	e.rm(true, []byte{0xc1}, 5, xreg(x86R11))      // shr r11, 3
	e.emit(3)
	w := words
	if w.kind == x86Mem || (w.kind == x86Imm && (w.imm > 1<<27)) {
		e.move(xreg(x86R10), w)
		w = xreg(x86R10)
	}
	if w.kind == x86Imm {
		e.alu(aluCmp, xreg(x86R11), w) // cmp r11, imm
	} else {
		e.rm(true, []byte{0x39}, w.reg, xreg(x86R11)) // cmp r11, w
	}
	jae := len(e.code)
	e.emit(0x73, 0) // jae ok (remaining ≥ words)
	e.flushOutput()
	e.emit(0xbf)
	e.emit32(allocTrapCode) // mov edi, 71
	e.halt()
	e.code[jae+1] = byte(len(e.code) - (jae + 2))
	// The new pointer goes through R11 so dst may share w's register.
	if w.kind == x86Imm {
		e.lea(x86R11, x86R15, -1, 1, int32(int64(w.imm)*8))
	} else {
		e.lea(x86R11, x86R15, w.reg, 8, 0)
	}
	e.move(dst, xreg(x86R15))
	e.move(xreg(x86R15), xreg(x86R11))
	return nil
}

// vector encodes OpVector with SSE2, two 64-bit lanes per iteration,
// counting the byte offset in R10 down from 8·count to 0; bases that are
// not in registers are reloaded into R11 for each access. XMM0/XMM1 hold
// the source lanes, XMM2 the broadcast scalar, XMM8–XMM15 the other
// broadcast invariants (vectorArgs), XMM3/XMM4 results. An ordered fold
// runs forward instead (vectorFold).
func (e *x86Encoder) vector(inst *Inst) error {
	kind, steps, strides, err := decodeStridedProgram(inst.Target)
	if err != nil {
		return err
	}
	operand := func(v Value) (x86Operand, error) { return e.operand(v) }
	dst, err := operand(inst.A)
	if err != nil {
		return err
	}
	src1, err := operand(inst.B)
	if err != nil {
		return err
	}
	src2, err := operand(inst.C)
	if err != nil {
		return err
	}
	count, err := operand(inst.D)
	if err != nil {
		return err
	}
	others := []x86Operand{dst, src2}
	if strides != unitStrides {
		// ymm15 holds a strided source's lane offsets (vectorAVX2).
		others = append(others, x86Operand{kind: x86XMM, reg: 15})
	}
	args, err := e.vectorArgs(inst.Args, others...)
	if err != nil {
		return err
	}
	usesC := kind == "fill"
	usesY := false
	for _, st := range steps {
		usesC = usesC || st.a == "c" || st.b == "c"
		usesY = usesY || st.a == "y" || st.b == "y"
	}
	if fd := fold(kind); fd != "" {
		return e.vectorFold(inst, fd, steps, args, dst, src1, src2, count, usesC, usesY)
	}
	if e.cpu.Has(FeatureAVX2) {
		return e.vectorAVX2(inst, kind, steps, strides, args, dst, src1, src2, count, usesC, usesY)
	}
	if strides != unitStrides {
		return fmt.Errorf("vector %q: strided sources need AVX2 gathers", inst.Target)
	}
	// A reduction accumulates in XMM5, starting from its identity.
	red := reduction(kind)
	sseReduce := map[string]byte{"add": 0xd4, "xor": 0xef, "or": 0xeb, "and": 0xdb}
	switch red {
	case "":
	case "and":
		e.emit(0x66, 0x0f, 0x76, 0xed) // pcmpeqd xmm5, xmm5: all ones
	default:
		e.emit(0x66, 0x0f, 0xef, 0xed) // pxor xmm5, xmm5
	}
	// R10 = count·8; nothing to do when it is zero.
	e.move(xreg(x86R10), count)
	e.rm(true, []byte{0xc1}, 4, xreg(x86R10)) // shl r10, 3
	e.emit(3)
	jz := len(e.code)
	e.emit(0x74, 0) // jz done
	if usesC {
		c := e.inReg(src2, x86R11)
		e.emit(0x66, rexByte(true, 2, 0, c), 0x0f, 0x6e, 0xc0|2<<3|byte(c&7)) // movq xmm2, c
		e.emit(0x66, 0x0f, 0x6c, 0xd2)                                        // punpcklqdq xmm2, xmm2
	}
	loop := len(e.code)
	e.alu(aluSub, xreg(x86R10), ximm(16))
	mem := func(op byte, xmm int, base x86Operand) {
		b := e.inReg(base, x86R11)
		e.emit(0xf3)
		rex := byte(0x42) // X: R10 as the index
		if b >= 8 {
			rex |= 1
		}
		e.emit(rex, 0x0f, op)
		if b&7 == 5 { // RBP/R13 base: an explicit zero displacement
			e.emit(0x44|byte(xmm)<<3, 0x10|byte(b&7), 0)
		} else {
			e.emit(0x04|byte(xmm)<<3, 0x10|byte(b&7))
		}
	}
	if kind != "fill" {
		mem(0x6f, 0, src1) // movdqu xmm0, [x + r10]
	}
	if usesY {
		mem(0x6f, 1, src2) // movdqu xmm1, [y + r10]
	}
	result := 0
	switch kind {
	case "fill":
		result = 2
	case "copy":
		result = 0
	default:
		if result, err = e.sseSteps(steps, args); err != nil {
			return err
		}
	}
	if red == "" {
		mem(0x7f, result, dst) // movdqu [d + r10], result
	} else {
		e.emit(0x66, 0x0f, sseReduce[red], 0xc0|5<<3|byte(result)) // xmm5 ⊕= result
	}
	e.rm(true, []byte{0x85}, x86R10, xreg(x86R10)) // test r10, r10
	back := len(e.code)
	e.emit(0x75, byte(int8(loop-(back+2)))) // jnz loop
	e.code[jz+1] = byte(len(e.code) - (jz + 2))
	if red != "" {
		// Combine the two lanes and hand the result over.
		e.emit(0x66, 0x0f, 0x70, 0xf5, 0x4e)            // pshufd xmm6, xmm5, 0x4e: swap halves
		e.emit(0x66, 0x0f, sseReduce[red], 0xc0|5<<3|6) // xmm5 ⊕= xmm6
		out, err := operand(inst.Dst)
		if err != nil {
			return err
		}
		e.xmmStore(out, 5)
	}
	return nil
}
