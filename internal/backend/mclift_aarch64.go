package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
	"sort"
	"sync"
)

// AArch64 lifting (mclift.go). Instructions are recognized by their
// architectural encodings (Arm ARM, A64 base instructions) after
// arm64asm has decoded them (level 1); fields come from the encoding.

// armLifter lifts one function's AArch64 code. Machine register x<n> is
// lifted as color n (colors are hardware register numbers).
type armLifter struct {
	fm      FuncMap
	rf      *regFile
	locs    []int // each parameter's location (regFile.argLocs)
	byStart map[int]*FuncMap
	frame   int64 // bytes the prologue reserves
	// restore is the epilogue's register reloads (ldp/ldr words), the
	// mirror of the prologue's saves.
	restore []uint32
	// linkSaved: the prologue saved x30, which the epilogue before every
	// return reloads; linked: the block being lifted overwrote x30 (a
	// call that returns, a write).
	linkSaved, linked bool
	temp              int
	liftOutput
	// Per-block facts, as in x86Lifter: the operands of the last cmp
	// (copied to temporaries), of the last fcmp, known constants, and
	// the registers holding an element address base + 8·index (the
	// atomics' x8), operands copied.
	flags  *[2]Value
	fflags *[2]Value
	konst  map[int]uint64
	elem   map[int][2]Value
	// out is the outgoing area's words ([sp, #8k] below the spill
	// slots) stored in this block.
	out outgoingArea
	// tail is what the frame teardown before a tail branch left its
	// callee, and unwound whether the block freed the frame (epilogue).
	tail    *liftTail
	unwound bool
	// ovf indexes the lifted add or sub whose overflow flag is current
	// (-1 when none): a b.vs to an overflow exit right after it makes it
	// the checked operation.
	ovf int
	all []machineInst // the function's instructions, by offset
	// arena: the entry mapped the arena before its first lifted block,
	// which then starts by defining the registers mapArena leaves.
	arena  bool
	bodyAt int // offset of the first instruction after the prologue
	// vectors are the NEON loops of fm.Vectors' programs and
	// vectorInsts their OpVectors (armVectorLoops), made on first use.
	vectors     [][]uint32
	vectorInsts []Inst
}

// armWordsAt reports whether insts start with words.
func armWordsAt(insts []machineInst, words []uint32) bool {
	if len(insts) < len(words) {
		return false
	}
	for i, w := range words {
		if insts[i].arm.Enc != w {
			return false
		}
	}
	return true
}

// armArenaWords is the entry's mapArena sequence: its branches are local
// and PC-relative, so the words do not depend on where it is placed.
var armArenaWords = sync.OnceValue(func() []uint32 {
	e := &armEncoder{labels: map[string]int{}}
	e.mapArena()
	out := make([]byte, 0, 4*len(e.code))
	for _, w := range e.code {
		out = appendWordLE(out, w)
	}
	for _, p := range e.patches {
		if err := patchArm64Word(out, 4*p.at, 4*e.labels[p.target], p.kind); err != nil {
			panic(err)
		}
	}
	words := make([]uint32, len(e.code))
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(out[4*i:])
	}
	return words
})

func liftArm64(insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	l := &armLifter{fm: fm, rf: rf, byStart: starts, temp: liftTemp0}
	if !fm.Entry {
		l.locs = rf.argLocs(nil, fm.Sig)
	}
	if fm.Entry {
		// The stack guard is a fixed runtime sequence (sys.go), lifted
		// as an axiom like the x86-64 one: it changes no register the
		// program reads and leaves sp as it was.
		guard := armStackGuardWords()
		if len(insts) >= len(guard) {
			match := true
			for i, w := range guard {
				if insts[i].arm.Enc != w {
					match = false
					break
				}
			}
			if match {
				insts = insts[len(guard):]
			}
		}
		// The arena's mapping (mapArena), likewise an axiom: it leaves
		// its base in x28, its end in x27 and the system call registers
		// unknown.
		if fm.Heap && armWordsAt(insts, armArenaWords()) {
			insts = insts[len(armArenaWords()):]
			l.arena = true
		}
	}
	l.all = insts
	body := 0
	for body < len(insts) {
		imm, ok := armSPAdjust(insts[body].arm.Enc, 0xd1000000)
		if !ok {
			break
		}
		l.frame += imm
		body++
	}
	// Saves: stp/str of callee-saved registers (and x30) and of the
	// callee-saved d registers at consecutive offsets from sp upwards.
	callee := rf.calleeSaved() | 1<<armX30
	next := int64(-1)
	for body < len(insts) {
		w := insts[body].arm.Enc
		var regs []int
		var off int64
		switch {
		case w&0xffc00000 == 0xa9000000 && w>>5&31 == armSP: // stp
			regs, off = []int{int(w & 31), int(w >> 10 & 31)}, int64(int32(w<<10)>>25)*8
		case w&0xffc00000 == 0xf9000000 && w>>5&31 == armSP: // str
			regs, off = []int{int(w & 31)}, int64(w>>10&0xfff)*8
		case w&0xffc00000 == 0x6d000000 && w>>5&31 == armSP: // stp d
			regs, off = []int{armV0 + int(w&31), armV0 + int(w>>10&31)}, int64(int32(w<<10)>>25)*8
		case w&0xffc00000 == 0xfd000000 && w>>5&31 == armSP: // str d
			regs, off = []int{armV0 + int(w&31)}, int64(w>>10&0xfff)*8
		}
		if regs == nil || next >= 0 && off != next || off < 0 || off >= int64(fm.SlotBase) {
			break
		}
		ok := true
		for _, r := range regs {
			ok = ok && callee&(1<<r) != 0
		}
		if !ok {
			break
		}
		l.linkSaved = l.linkSaved || slices.Contains(regs, armX30)
		l.restore = append(l.restore, w|0x00400000) // the load form
		next = off + 8*int64(len(regs))
		body++
	}
	if next >= 0 && next != int64(fm.SlotBase) {
		return nil, fmt.Errorf("saved registers end at sp+%d, spill slots start at sp+%d", next, fm.SlotBase)
	}
	if body < len(insts) {
		l.bodyAt = insts[body].at
	}
	insts = l.collapseBuiltins(insts, body)
	for i := range insts {
		// adr and adrp name an address (a constant's, a function's): no
		// branch ends a block there or makes its target a leader.
		if insts[i].hasTo && !isArmBranch(insts[i].arm.Op) {
			insts[i].hasTo = false
		}
	}
	ends := func(mi *machineInst) bool {
		w := mi.arm.Enc
		return w == armRet || w == armSVC || w&0xfffffc1f == armBR || mi.hasTo && !mi.call
	}
	leaders, err := machineBlocks(insts, fm, ends)
	if err != nil {
		return nil, err
	}
	blocks, errs, err := liftedBlocks(insts, leaders, body, &l.liftOutput, l.block)
	if err != nil {
		return nil, err
	}
	return liftedFunction(fm, l.locs, blocks, errs, &l.liftOutput)
}

// armSPAdjust recognizes sp = sp ∓ imm (base 0xd1000000 sub, 0x91000000
// add; imm12, optionally shifted by 12) and returns imm.
func armSPAdjust(w, base uint32) (int64, bool) {
	if w&0xff8003ff != base|armSP<<5|armSP {
		return 0, false
	}
	imm := int64(w >> 10 & 0xfff)
	if w&(1<<22) != 0 {
		imm <<= 12
	}
	return imm, true
}

func (l *armLifter) newTemp() Value {
	l.temp++
	return regValue(l.temp)
}

// reg is register field hw read as a data operand: xzr reads 0.
func (l *armLifter) reg(hw uint32) Value {
	if hw == armXZR {
		return immediate(0)
	}
	return regValue(int(hw))
}

// define emits in writing machine register hw (xzr discards it).
func (l *armLifter) define(hw uint32, in Inst) {
	if hw == armXZR {
		return
	}
	r := int(hw)
	l.linked = l.linked || r == armX30
	in.Dst = regValue(r)
	l.emit(in)
	delete(l.konst, r)
	delete(l.elem, r)
}

// shifted is register rm shifted left by the shifted-register form's
// amount; other shift types are not lifted.
func (l *armLifter) shifted(w uint32) (Value, error) {
	if w>>22&3 != 0 {
		return Value{}, fmt.Errorf("unsupported shift type in %#08x", w)
	}
	rm := l.reg(w >> 16 & 31)
	amount := uint64(w >> 10 & 63)
	if amount == 0 {
		return rm, nil
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpShl, Dst: t, A: rm, B: immediate(amount)})
	return t, nil
}

func (l *armLifter) copyOf(v Value) Value {
	if v.Kind == Immediate {
		return v
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpMov, Dst: t, A: v})
	return t
}

// armCond maps an AArch64 condition code to its signed predicate.
func armCond(code uint32) (Cond, bool) {
	switch code {
	case 0:
		return CondEq, true
	case 1:
		return CondNe, true
	case 10:
		return CondGe, true
	case 11:
		return CondLt, true
	case 12:
		return CondGt, true
	case 13:
		return CondLe, true
	}
	return 0, false
}

// spOffset maps [sp, #off] to a spill slot, or above the frame to an
// incoming stack parameter read into a temporary.
func (l *armLifter) spOffset(off int64) (Value, error) {
	if !l.fm.Entry && off >= l.frame && (off-l.frame)%8 == 0 {
		if i := slices.Index(l.locs, -1-int((off-l.frame)/8)); i >= 0 {
			t := l.newTemp()
			l.emit(Inst{Op: OpLoadParam, Dst: t, B: immediate(uint64(i))})
			return t, nil
		}
	}
	slot := off - int64(l.fm.SlotBase)
	if slot < 0 || slot%8 != 0 || off >= l.frame {
		return Value{}, fmt.Errorf("stack access at sp%+d", off)
	}
	return Value{Kind: StackSlot, ID: int(slot)}, nil
}

// memory lifts a 64-bit load or store of rt (a d register when fp) at
// base rn with index (an element index value or immediate). In an
// allocating module a store of x28, the arena pointer, to a spill slot is
// the heap mark.
func (l *armLifter) memory(store, fp bool, rt, rn uint32, index Value, off int64) error {
	data := l.reg(rt)
	if fp {
		data = regValue(armV0 + int(rt))
	}
	load := func(in Inst) {
		if fp {
			l.defineFP(rt, in)
		} else {
			l.define(rt, in)
		}
	}
	if rn == armSP {
		if index.Kind != Immediate {
			return fmt.Errorf("indexed stack access")
		}
		if store && off >= 0 && off < int64(l.fm.SlotBase) && off%8 == 0 {
			// Word off/8 of the outgoing area: a stack argument of
			// the next call.
			l.out[int(off/8)] = l.copyOf(data)
			return nil
		}
		loc, err := l.spOffset(off)
		if err != nil {
			return err
		}
		switch {
		case store && loc.Kind != StackSlot:
			return fmt.Errorf("store to an incoming parameter")
		case store && l.fm.Heap && !fp && rt == armX28:
			l.emit(Inst{Op: OpHeapMark, Dst: loc})
		case store:
			l.emit(Inst{Op: OpMov, Dst: loc, A: data})
		default:
			load(Inst{Op: OpMov, A: loc})
		}
		return nil
	}
	if store {
		l.emit(Inst{Op: OpStore, A: l.reg(rn), B: index, C: data})
		return nil
	}
	load(Inst{Op: OpLoad, A: l.reg(rn), B: index})
	return nil
}

// defineFP emits in writing d register hw.
func (l *armLifter) defineFP(hw uint32, in Inst) {
	r := armV0 + int(hw)
	in.Dst = regValue(r)
	l.emit(in)
	delete(l.konst, r)
	delete(l.elem, r)
}

// builtin lifts a collapsed runtime sequence; an atomic's word is the
// element address in x8.
func (l *armLifter) builtin(b *builtinInst) error {
	for _, in := range b.insts {
		if in.Op == OpAtomic {
			addr, ok := l.elem[armX8]
			if !ok {
				return fmt.Errorf("atomic without an element address in x8")
			}
			in.Args = append([]Value{addr[0], addr[1]}, in.Args[2:]...)
		}
		l.emit(in)
		if in.Dst.Kind == VReg {
			delete(l.konst, in.Dst.ID)
			delete(l.elem, in.Dst.ID)
		}
		if in.Op == OpSpawn || in.Op == OpJoin {
			// The system calls clobber every caller-saved register.
			for _, r := range callClobbers(AArch64) {
				delete(l.konst, r)
				delete(l.elem, r)
			}
		}
	}
	l.flags, l.fflags = nil, nil
	return nil
}

// atomic lifts an atomic on the word at x8 (ldar, stlr, ldaddal, casal):
// in with the element address's base and index prepended to its
// arguments, written to hw unless it is xzr or none.
func (l *armLifter) atomic(hw uint32, in Inst) error {
	addr, ok := l.elem[armX8]
	if !ok {
		return fmt.Errorf("atomic without an element address in x8")
	}
	in.Op, in.Args = OpAtomic, append([]Value{addr[0], addr[1]}, in.Args...)
	if hw == armXZR {
		l.emit(in)
		return nil
	}
	l.define(hw, in)
	return nil
}

// armTailBaseAt reports whether insts start a tail call's stack-word
// copies with no register reload before them (a function that saved
// none): x8 = sp + shift (add x8, sp, #hi, lsl #12 and/or add x8, x8|sp,
// #lo) followed by the first copy's ldr x16, [sp, #8j].
func armTailBaseAt(insts []machineInst) bool {
	const add8, ldr16 = 0x91000000 | armX8, 0xf9400000 | armSP<<5 | armX16
	rn := uint32(armSP)
	for i := 0; i < 3 && i < len(insts); i++ {
		w := insts[i].arm.Enc
		switch {
		case i > 0 && w&^(0xfff<<10) == ldr16:
			return true
		case i < 2 && w&0xff8003ff == add8|rn<<5:
			rn = armX8
		default:
			return false
		}
	}
	return false
}

// epilogue checks rest (from the first register reload, the sp
// adjustment or the stack-word copies' base (armTailBaseAt) on) is the
// epilogue and returns how many instructions
// precede its ret or tail branch: the reloads of the saved registers,
// then before a tail branch the callee's stack words moved up from the
// outgoing area to its sp (add x8, sp, #shift; then ldr x16, [sp, #8j];
// str x16, [x8, #8j] for j from words−1 down to 0), then the adds to sp
// freeing the frame. A ret frees the frame and the stack parameters
// (callee-pops); a tail branch frees shift bytes, which leaves the callee
// room for frame + popped − shift bytes of stack parameters (liftTail).
func (l *armLifter) epilogue(rest []machineInst) (int, error) {
	i := 0
	for _, w := range l.restore {
		if i >= len(rest) || rest[i].arm.Enc != w {
			return 0, fmt.Errorf("epilogue misses the reload %#08x", w)
		}
		i++
	}
	// x8 = sp + shift: add x8, sp, #hi, lsl #12 and/or add x8, x8|sp, #lo.
	shift, based := int64(0), false
	for k := 0; k < 2 && i < len(rest); k++ {
		w := rest[i].arm.Enc
		rn := uint32(armSP)
		if based {
			rn = armX8
		}
		if w&0xff8003ff != 0x91000000|rn<<5|armX8 {
			break
		}
		imm := int64(w >> 10 & 0xfff)
		if w&(1<<22) != 0 {
			imm <<= 12
		}
		shift, based = shift+imm, true
		i++
	}
	const ldr16, str16 = 0xf9400000 | armSP<<5 | armX16, 0xf9000000 | armX8<<5 | armX16
	words, copies := 0, 0
	for based && i+1 < len(rest) && rest[i].arm.Enc&^(0xfff<<10) == ldr16 {
		j := int64(rest[i].arm.Enc >> 10 & 0xfff)
		if copies == 0 {
			words = int(j) + 1
		}
		if j != int64(words-1-copies) || rest[i+1].arm.Enc != str16|uint32(j)<<10 {
			return 0, fmt.Errorf("tail call copies %#08x to %#08x", rest[i].arm.Enc, rest[i+1].arm.Enc)
		}
		copies++
		i += 2
	}
	if copies != words || based && words == 0 {
		return 0, fmt.Errorf("tail call copies %d of %d stack words", copies, words)
	}
	var freed int64
	for i < len(rest) {
		imm, ok := armSPAdjust(rest[i].arm.Enc, 0x91000000)
		if !ok {
			break
		}
		freed += imm
		i++
	}
	pops := int64(8 * l.rf.popped(l.fm.Sig))
	switch {
	case i >= len(rest):
		return 0, fmt.Errorf("epilogue not followed by a return")
	case rest[i].arm.Enc == armRet:
		if words > 0 || freed != l.frame+pops {
			return 0, fmt.Errorf("return frees %d of %d bytes", freed, l.frame+pops)
		}
	case rest[i].hasTo && rest[i].jump || rest[i].arm.Enc&0xfffffc1f == armBR:
		// Each word moves up by shift, from the top down: no copy
		// overwrites a word still to be read.
		room := l.frame + pops - freed
		if words > 0 && shift != freed || freed <= 0 || room < 0 || room%16 != 0 {
			return 0, fmt.Errorf("tail call frees %d of %d bytes", freed, l.frame+pops)
		}
		l.tail = &liftTail{words: words, pops: room, out: l.out}
	default:
		return 0, fmt.Errorf("epilogue not followed by a return")
	}
	l.unwound = true
	return i, nil
}

// block emits one basic block's instructions (blockBody) and returns its
// terminator. A return or tail branch enters the caller through x30, so
// outside the entry, which never returns, a block that overwrote x30 must
// end in an exit unless the prologue saved x30 (the epilogue before every
// return reloads it).
func (l *armLifter) block(insts []machineInst, next string) (Term, error) {
	l.linked = false
	term, err := l.blockBody(insts, next)
	if err == nil && l.linked && !l.linkSaved && !l.fm.Entry && term.Kind != TermExit {
		return Term{}, fmt.Errorf("x30 is overwritten without the prologue saving it: the return address is lost")
	}
	return term, err
}

func (l *armLifter) blockBody(insts []machineInst, next string) (Term, error) {
	l.flags, l.fflags, l.konst, l.elem, l.ovf = nil, nil, map[int]uint64{}, map[int][2]Value{}, -1
	l.out, l.tail, l.unwound = outgoingArea{}, nil, false
	if l.arena && len(insts) > 0 && insts[0].at == l.bodyAt {
		for _, r := range []uint32{armX0, 1, 2, 3, 4, 5, armX8, armX9, armX27, armX28} {
			// An unknown value: a register no code defines, read once.
			l.define(r, Inst{Op: OpMov, A: regValue(liftUnknown + int(r))})
		}
	}
	for k := 0; k < len(insts); k++ {
		mi := &insts[k]
		w := mi.arm.Enc
		_, spAdd := armSPAdjust(w, 0x91000000)
		ovf := l.ovf
		l.ovf = -1
		switch {
		case mi.builtin != nil:
			if err := l.builtin(mi.builtin); err != nil {
				return Term{}, err
			}
		case w&0xfffffc00 == 0x0e205800 && k+1 < len(insts) && insts[k+1].arm.Enc == 0x0e31b800|(w&31)<<5|w&31 && w>>5&31 == w&31:
			// cnt vd.8b, vd.8b; addv bd, vd.8b: the population count
			// of dd's 64 bits, the other bits of vd cleared.
			d := armV0 + int(w&31)
			l.emit(Inst{Op: OpPopcnt, Dst: regValue(d), A: regValue(d)})
			delete(l.konst, d)
			k++
		case w&0xfffffc00 == 0xdac00000 && k+1 < len(insts) && insts[k+1].arm.Enc == 0xdac01000|(w&31)<<5|w&31:
			// rbit xd, xn; clz xd, xd: the trailing zero count of xn.
			l.define(w&31, Inst{Op: OpCtz, A: l.reg(w >> 5 & 31)})
			k++
		case w&0xffe0fc00 == 0x9ac00c00 && k+1 < len(insts) &&
			insts[k+1].arm.Enc&^31 == 0x9b008000|(w>>16&31)<<16|(w>>5&31)<<10|(w&31)<<5:
			// sdiv q, n, d; msub r, q, d, n: the remainder of divMod,
			// whose operands are never a zero divisor or INT64_MIN / −1.
			// One division, as the MIR's: the quotient register, a
			// scratch the code does not read again, becomes unknown.
			l.define(insts[k+1].arm.Enc&31, Inst{Op: OpMod, A: l.reg(w >> 5 & 31), B: l.reg(w >> 16 & 31)})
			if q := w & 31; q != insts[k+1].arm.Enc&31 {
				l.define(q, Inst{Op: OpMov, A: regValue(liftUnknown + int(q))})
			}
			k++
		case w&0xff00001f == 0x54000000|armCondVS && mi.hasTo && l.overflowExit(mi.target):
			// b.vs to the overflow exit after adds/subs.
			if ovf < 0 || next == "" {
				return Term{}, fmt.Errorf("unsupported %v", mi.arm)
			}
			l.insts[ovf].Op = checkedOf[l.insts[ovf].Op]
			return Term{Kind: TermBranch, Then: next}, nil
		case w&0xffe0fc00 == 0x9b407c00 && w&31 == armX8 && k+3 < len(insts) && next != "" && l.overflowExit(insts[k+3].target):
			// A checked multiply: smulh x8, a, b; mul r, a, b;
			// cmp x8, r, asr #63; b.ne overflow.
			rn, rm := w>>5&31, w>>16&31
			mul, cmp, bne := insts[k+1].arm.Enc, insts[k+2].arm.Enc, insts[k+3].arm.Enc
			r := mul & 31
			if mul != 0x9b007c00|rm<<16|rn<<5|r || cmp != 0xeb80fc1f|r<<16|armX8<<5 || bne&0xff00001f != 0x54000000|armCondNE || r == armX8 {
				return Term{}, fmt.Errorf("unsupported %v", mi.arm)
			}
			l.define(armX8, Inst{Op: OpMulHi, A: l.reg(rn), B: l.reg(rm)})
			l.define(r, Inst{Op: OpMulChecked, A: l.reg(rn), B: l.reg(rm)})
			return Term{Kind: TermBranch, Then: next}, nil
		case w == armNOP || isARMPrefetch(w):
			continue // a PLDL1KEEP prefetch is OpPrefetch: a hint, no value
		case len(l.restore) > 0 && w == l.restore[0] || spAdd || len(l.restore) == 0 && armTailBaseAt(insts[k:]):
			n, err := l.epilogue(insts[k:])
			if err != nil {
				return Term{}, err
			}
			k += n - 1
			continue
		case w == armRet:
			if !l.unwound && (l.frame > 0 || len(l.restore) > 0 || l.rf.popped(l.fm.Sig) > 0) {
				return Term{}, fmt.Errorf("return without freeing the frame")
			}
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case w == armSVC:
			number, ok := l.konst[armX8]
			if !ok {
				return Term{}, fmt.Errorf("svc with an unknown number")
			}
			if number == genericExitGroup {
				return Term{Kind: TermExit, Value: l.reg(armX0)}, nil
			}
			kind, args, err := liftLinuxSyscall(AArch64, number, func(i int) Value { return regValue(armX0 + i) },
				func(i int) (uint64, bool) { v, ok := l.konst[armX0+i]; return v, ok })
			if err != nil {
				return Term{}, err
			}
			l.emit(Inst{Op: OpSys, Dst: regValue(armX0), Target: kind, Args: args})
			l.flags, l.fflags, l.konst, l.elem = nil, nil, map[int]uint64{}, map[int][2]Value{}
		case mi.call && l.isHalt(mi):
			return Term{Kind: TermExit, Value: l.reg(armX0)}, nil
		case mi.call:
			l.linked = true
			sig, err := l.call(mi, l.out.word)
			if err != nil {
				return Term{}, err
			}
			if k, err = l.repush(insts, k, sig); err != nil {
				return Term{}, err
			}
		case w&0x9f000000 == 0x90000000 && l.fm.Data[mi.at] != "" && k+1 < len(insts) &&
			insts[k+1].arm.Enc&0xffc003ff == 0x91000000|(w&31)<<5|w&31:
			// adrp rd, sym; add rd, rd, :lo12:sym: the encoder's OpDataAddr.
			l.define(w&31, Inst{Op: OpDataAddr, Target: l.fm.Data[mi.at]})
			k++
		case w&0x9f000000 == 0x90000000 && l.fm.Funcs[mi.at] != "" && k+1 < len(insts) &&
			insts[k+1].arm.Enc&0xffc003ff == 0x91000000|(w&31)<<5|w&31:
			// adrp rd, fn; add rd, rd, :lo12:fn: the encoder's OpFuncAddr.
			l.define(w&31, Inst{Op: OpFuncAddr, Target: l.fm.Funcs[mi.at]})
			k++
		case mi.hasTo && mi.jump:
			// A branch to the function's own start is a tail call of
			// itself: the prologue runs again.
			if _, ext := externCall(AArch64, l.fm, mi); !ext && mi.target > l.fm.Start && mi.target < l.fm.End {
				return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
			}
			// A tail branch: the callee returns to this function's caller.
			if l.tail == nil {
				l.tail = keptFrameTail(len(l.restore) > 0, l.frame, int64(8*l.rf.popped(l.fm.Sig)), l.out)
			}
			if l.tail == nil {
				return Term{}, fmt.Errorf("tail branch without freeing the frame")
			}
			sig, err := l.call(mi, l.tail.stack())
			if err != nil {
				return Term{}, err
			}
			if err := l.tail.check(l.rf, sig); err != nil {
				return Term{}, err
			}
			l.tailJump()
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case mi.hasTo:
			return l.condBranch(mi, next)
		case w&0xfffffc1f == armBLR && l.fm.Indirect[mi.at] != "":
			l.linked = true
			sig, err := l.callIndirect(l.reg(w>>5&31), l.fm.Indirect[mi.at], l.out.word)
			if err != nil {
				return Term{}, err
			}
			if k, err = l.repush(insts, k, sig); err != nil {
				return Term{}, err
			}
		case w&0xfffffc1f == armBR && l.fm.Indirect[mi.at] != "":
			// An indirect tail branch (br x17).
			if l.tail == nil {
				l.tail = keptFrameTail(len(l.restore) > 0, l.frame, int64(8*l.rf.popped(l.fm.Sig)), l.out)
			}
			if l.tail == nil {
				return Term{}, fmt.Errorf("tail branch without freeing the frame")
			}
			sig, err := l.callIndirect(l.reg(w>>5&31), l.fm.Indirect[mi.at], l.tail.stack())
			if err != nil {
				return Term{}, err
			}
			if err := l.tail.check(l.rf, sig); err != nil {
				return Term{}, err
			}
			l.tailJump()
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case l.fm.MMIO[mi.at] && w != armDMBSY:
			if err := l.device(w); err != nil {
				return Term{}, err
			}
		default:
			if err := l.inst(mi); err != nil {
				return Term{}, err
			}
		}
	}
	if next == "" {
		return Term{}, fmt.Errorf("falls off the function end")
	}
	return Term{Kind: TermBranch, Then: next}, nil
}

// isHalt reports whether mi is freestanding code's call of hi_halt.
func (l *armLifter) isHalt(mi *machineInst) bool {
	ext, ok := externCall(AArch64, l.fm, mi)
	return ok && ext.Symbol == rtHalt
}

// overflowExit reports whether the code at offset at is the overflow
// exit of checked arithmetic: mov x0, #74, then mov x8, #exit_group; svc
// or (freestanding) bl hi_halt.
func (l *armLifter) overflowExit(at int) bool {
	i := sort.Search(len(l.all), func(i int) bool { return l.all[i].at >= at })
	if i >= len(l.all) || l.all[i].at != at {
		return false
	}
	if f := l.byStart[l.all[i].target]; l.all[i].call && f != nil && f.Name == rtFlush {
		i++ // the module buffers its output: the exit calls hi%flush first
	}
	if i+2 > len(l.all) || l.all[i].arm.Enc != 0xd2800000|overflowExitCode<<5|armX0 {
		return false
	}
	if l.isHalt(&l.all[i+1]) {
		return true
	}
	return i+3 <= len(l.all) && l.all[i+1].arm.Enc == 0xd2800000|genericExitGroup<<5|armX8 && l.all[i+2].arm.Enc == armSVC
}

// condBranch lifts b.cond, cbz and cbnz.
func (l *armLifter) condBranch(mi *machineInst, next string) (Term, error) {
	w := mi.arm.Enc
	if next == "" || mi.target < l.fm.Start || mi.target >= l.fm.End {
		return Term{}, fmt.Errorf("unsupported %v", mi.arm)
	}
	term := Term{Kind: TermIf, Then: liftLabel(mi.target), Else: next}
	switch {
	case w&0xff000010 == 0x54000000:
		c, ok := armCond(w & 15)
		if !ok || l.flags == nil {
			return Term{}, fmt.Errorf("unsupported %v", mi.arm)
		}
		term.Cmp, term.A, term.B = c, l.flags[0], l.flags[1]
	case w&0xff000000 == 0xb4000000:
		term.Cmp, term.A, term.B = CondEq, l.copyOf(l.reg(w&31)), immediate(0)
	case w&0xff000000 == 0xb5000000:
		term.Cmp, term.A, term.B = CondNe, l.copyOf(l.reg(w&31)), immediate(0)
	default:
		return Term{}, fmt.Errorf("unsupported %v", mi.arm)
	}
	return term, nil
}

// call lifts bl (or a tail b) to a function start or to a function of
// another object: the callee reads its stack words from stack. It
// returns the callee's signature.
func (l *armLifter) call(mi *machineInst, stack func(int) (Value, bool)) (Signature, error) {
	var name string
	var sig Signature
	if ext, ok := externCall(AArch64, l.fm, mi); ok {
		name, sig = ext.Symbol, ext.Sig
	} else if callee, ok := l.byStart[mi.target]; ok {
		name, sig = callee.Name, callee.Sig
	} else {
		return Signature{}, fmt.Errorf("call to %#x", mi.target)
	}
	args, err := liftCallArgs(l.rf, name, sig, stack)
	if err != nil {
		return Signature{}, err
	}
	if name == rtWrite {
		// Freestanding code's write (freestanding.go).
		l.emit(Inst{Op: OpSys, Dst: regValue(armX0), Target: sysWrite, Args: args})
	} else {
		l.emit(Inst{Op: OpCall, Dst: regValue(l.rf.resultColor(sig)), Target: name, Args: args})
	}
	l.flags, l.fflags, l.konst, l.elem, l.out = nil, nil, map[int]uint64{}, map[int][2]Value{}, outgoingArea{}
	return sig, nil
}

// callIndirect lifts blr xn (or the tail branch br xn) with signature
// sig: a call to an unknown function, which reads its parameters from
// their argument colors and its stack words from stack.
func (l *armLifter) callIndirect(code Value, sig string, stack func(int) (Value, bool)) (Signature, error) {
	s, err := parseSig(sig)
	if err != nil {
		return Signature{}, err
	}
	args, err := liftCallArgs(l.rf, "an indirect callee", s, stack)
	if err != nil {
		return Signature{}, err
	}
	l.emit(Inst{Op: OpCallIndirect, Dst: regValue(l.rf.resultColor(s)), A: code, Target: sig, Args: args})
	l.flags, l.fflags, l.konst, l.elem, l.out = nil, nil, map[int]uint64{}, map[int][2]Value{}, outgoingArea{}
	return s, nil
}

// repush checks that the call at insts[k], to a function of signature
// sig, is followed by subs from sp of 8·popped(sig) bytes in all when the
// callee pops stack words: the frame is the same again. It returns the
// index of the last instruction it covers.
func (l *armLifter) repush(insts []machineInst, k int, sig Signature) (int, error) {
	pops := int64(8 * l.rf.popped(sig))
	var sub int64
	for sub < pops && k+1 < len(insts) {
		imm, ok := armSPAdjust(insts[k+1].arm.Enc, 0xd1000000)
		if !ok {
			break
		}
		sub += imm
		k++
	}
	if sub != pops {
		return k, fmt.Errorf("a call popping %d bytes followed by subs of %d", pops, sub)
	}
	return k, nil
}

// device lifts a device access the encoder marked (FuncMap.MMIO) by its
// semantics: ldrb/ldrh/ldr w/ldr x [xn] (a load, zero-extended) or
// strb/strh/str w/str x [xn] (a store of the low bytes), offset 0.
func (l *armLifter) device(w uint32) error {
	rt, rn := w&31, w>>5&31
	if rt == armXZR || rn == armSP {
		return fmt.Errorf("unsupported device access %#08x", w)
	}
	for width, base := range armMMIOLoad {
		if w&^0x3ff == base {
			l.define(rt, Inst{Op: OpMMIORead, A: l.reg(rn), B: immediate(uint64(width))})
			return nil
		}
	}
	for width, base := range armMMIOStore {
		if w&^0x3ff == base {
			l.emit(Inst{Op: OpMMIOWrite, A: l.reg(rn), B: immediate(uint64(width)), C: l.reg(rt)})
			return nil
		}
	}
	return fmt.Errorf("unsupported device access %#08x", w)
}

// inst lifts one instruction that neither branches nor calls.
func (l *armLifter) inst(mi *machineInst) error {
	w := mi.arm.Enc
	rd, rn, rm := w&31, w>>5&31, w>>16&31
	switch {
	case w&0xff800000 == 0xd2800000, w&0xff800000 == 0x92800000: // movz, movn
		v := uint64(w>>5&0xffff) << (16 * (w >> 21 & 3))
		if w&0xff800000 == 0x92800000 {
			v = ^v
		}
		l.define(rd, Inst{Op: OpMov, A: immediate(v)})
		l.konst[int(rd)] = v
	case w&0xff800000 == 0x92000000, w&0xff800000 == 0xb2000000, w&0xff800000 == 0xd2000000: // and, orr, eor (immediate)
		v, ok := armDecodeBitmask(w>>22&1, w>>16&63, w>>10&63)
		if !ok || rd == armSP {
			return fmt.Errorf("unsupported %v", mi.arm)
		}
		op := map[uint32]Opcode{0x92000000: OpAnd, 0xb2000000: OpOr, 0xd2000000: OpXor}[w&0xff800000]
		if op == OpOr && rn == armXZR {
			l.define(rd, Inst{Op: OpMov, A: immediate(v)})
			l.konst[int(rd)] = v
			return nil
		}
		l.define(rd, Inst{Op: op, A: l.reg(rn), B: immediate(v)})
	case w&0xffc00000 == 0x91000000 && rn == armSP && rd != armSP && l.fm.Entry && int64(w>>10&0xfff) == l.frame:
		// add rd, sp, #frame in the entry: the argument block (OpArgv).
		l.define(rd, Inst{Op: OpArgv})
	case w&0xff000000 == 0x91000000 && rn != armSP && rd != armSP, w&0xff000000 == 0xd1000000 && rn != armSP && rd != armSP,
		w&0xff00001f == 0xb1000000|rd && rd != armXZR && rn != armSP, w&0xff00001f == 0xf1000000|rd && rd != armXZR && rn != armSP:
		// add, sub, adds, subs (immediate)
		imm := uint64(w >> 10 & 0xfff)
		if w&(1<<22) != 0 {
			imm <<= 12
		}
		op := OpAdd
		if w&0x40000000 != 0 {
			op = OpSub
		}
		l.define(rd, Inst{Op: op, A: l.reg(rn), B: immediate(imm)})
		if w&0x20000000 != 0 { // flag setting: a b.vs may follow
			l.ovf, l.flags, l.fflags = len(l.insts)-1, nil, nil
		}
	case w&0xff80001f == 0xb100001f: // cmn xn, #imm
		imm := uint64(w >> 10 & 0xfff)
		if w&(1<<22) != 0 {
			imm <<= 12
		}
		l.fflags, l.flags = nil, &[2]Value{l.copyOf(l.reg(rn)), immediate(-imm)}
	case w&0xffc00000 == 0xd3400000 && w>>10&63 != 63 && (w>>10&63)+1 == w>>16&63: // lsl #s: ubfm immr = 64−s, imms = 63−s
		l.define(rd, Inst{Op: OpShl, A: l.reg(rn), B: immediate(uint64(63 - w>>10&63))})
	case w&0xffc0fc00 == 0xd340fc00: // lsr #s (ubfm imms = 63): (x >>s s) & (2^64−1 >>u s)
		s := uint64(w >> 16 & 63)
		t := l.newTemp()
		l.emit(Inst{Op: OpSar, Dst: t, A: l.reg(rn), B: immediate(s)})
		l.define(rd, Inst{Op: OpAnd, A: t, B: immediate(^uint64(0) >> s)})
	case w&0xffc0fc00 == 0x9340fc00: // asr #s (sbfm)
		l.define(rd, Inst{Op: OpSar, A: l.reg(rn), B: immediate(uint64(w >> 16 & 63))})
	case w&0xff200000 == 0xab000000 && rd != armXZR, w&0xff200000 == 0xeb000000 && rd != armXZR: // adds, subs (shifted register)
		b, err := l.shifted(w)
		if err != nil {
			return err
		}
		op := OpAdd
		if w&0x40000000 != 0 {
			op = OpSub
		}
		l.define(rd, Inst{Op: op, A: l.reg(rn), B: b})
		l.ovf, l.flags, l.fflags = len(l.insts)-1, nil, nil
	case w&0xff800000 == 0xf2800000: // movk
		shift := 16 * (w >> 21 & 3)
		v := uint64(w>>5&0xffff) << shift
		if old, known := l.konst[int(rd)]; known {
			// A movz/movn (and movk) chain: the constant it builds.
			c := old&^(0xffff<<shift) | v
			l.define(rd, Inst{Op: OpMov, A: immediate(c)})
			l.konst[int(rd)] = c
			return nil
		}
		kept := l.newTemp()
		l.emit(Inst{Op: OpAnd, Dst: kept, A: l.reg(rd), B: immediate(^(uint64(0xffff) << shift))})
		l.define(rd, Inst{Op: OpOr, A: kept, B: immediate(v)})
	case w&0xff200000 == 0xaa000000, w&0xff200000 == 0x8b000000, w&0xff200000 == 0xcb000000,
		w&0xff200000 == 0x8a000000, w&0xff200000 == 0xca000000, w&0xff200000 == 0x8a200000:
		// orr, add, sub, and, eor, bic (shifted register)
		op := map[uint32]Opcode{0xaa000000: OpOr, 0x8b000000: OpAdd, 0xcb000000: OpSub,
			0x8a000000: OpAnd, 0xca000000: OpXor, 0x8a200000: OpAndNot}[w&0xff200000]
		if op == OpOr && rn == armXZR && l.fm.Heap && w&0xfc00 == 0 && (rm == armX28 || rd == armX28) {
			// In an allocating module, mov xd, x28 reads the arena
			// pointer (the heap mark) and mov x28, xm resets it.
			if rd == armX28 {
				l.emit(Inst{Op: OpHeapReset, A: l.reg(rm)})
				return nil
			}
			l.define(rd, Inst{Op: OpHeapMark})
			return nil
		}
		var elem [2]Value
		if op == OpAdd && w&0xc0fc00 == 3<<10 { // add xd, xn, xm, lsl #3: an element address
			elem = [2]Value{l.copyOf(l.reg(rn)), l.copyOf(l.reg(rm))}
		}
		b, err := l.shifted(w)
		if err != nil {
			return err
		}
		if op == OpOr && rn == armXZR { // mov xd, xm
			l.define(rd, Inst{Op: OpMov, A: b})
			if b.Kind == Immediate {
				l.konst[int(rd)] = b.Imm
			}
			return nil
		}
		l.define(rd, Inst{Op: op, A: l.reg(rn), B: b})
		if elem[0].Kind != NoValue && rd != armXZR {
			l.elem[int(rd)] = elem
		}
	case w&0xff200000 == 0xeb000000 && rd == armXZR: // cmp (subs xzr)
		b, err := l.shifted(w)
		if err != nil {
			return err
		}
		l.fflags, l.flags = nil, &[2]Value{l.copyOf(l.reg(rn)), l.copyOf(b)}
	case w&0xff80001f == 0xf200001f, w&0xffe0fc1f == 0xea00001f:
		// tst xn, #imm and tst xn, xm (ands xzr): the flags of
		// cmp (xn & op), 0, C and V cleared.
		var b Value
		if w&0xff800000 == 0xf2000000 {
			v, ok := armDecodeBitmask(w>>22&1, w>>16&63, w>>10&63)
			if !ok {
				return fmt.Errorf("unsupported %v", mi.arm)
			}
			b = immediate(v)
		} else {
			b = l.reg(rm)
		}
		t := l.newTemp()
		l.emit(Inst{Op: OpAnd, Dst: t, A: l.reg(rn), B: b})
		l.fflags, l.flags = nil, &[2]Value{t, immediate(0)}
	case w&0xff80001f == 0xf100001f: // cmp xn, #imm
		imm := uint64(w >> 10 & 0xfff)
		if w&(1<<22) != 0 {
			imm <<= 12
		}
		l.fflags, l.flags = nil, &[2]Value{l.copyOf(l.reg(rn)), immediate(imm)}
	case w&0xffe08000 == 0x9b000000, w&0xffe08000 == 0x9b008000: // madd, msub
		ra := w >> 10 & 31
		p := l.newTemp()
		l.emit(Inst{Op: OpMul, Dst: p, A: l.reg(rn), B: l.reg(rm)})
		switch {
		case w&0x8000 != 0:
			l.define(rd, Inst{Op: OpSub, A: l.reg(ra), B: p})
		case ra == armXZR:
			l.define(rd, Inst{Op: OpMov, A: p})
		default:
			l.define(rd, Inst{Op: OpAdd, A: l.reg(ra), B: p})
		}
	case w&0xffe0fc00 == 0x9b407c00: // smulh
		l.define(rd, Inst{Op: OpMulHi, A: l.reg(rn), B: l.reg(rm)})
	case w&0xffe0fc00 == 0x9bc07c00: // umulh
		l.define(rd, Inst{Op: OpUMulHi, A: l.reg(rn), B: l.reg(rm)})
	case w&0xffe0fc00 == 0x9ac00c00: // sdiv
		// As RISC-V's div and x86-64's idiv: OpDiv's operands are never
		// a zero divisor or INT64_MIN / −1 (divMod), where the three
		// differ.
		l.define(rd, Inst{Op: OpDiv, A: l.reg(rn), B: l.reg(rm)})
	case w&0xffe0fc00 == 0x9ac02000, w&0xffe0fc00 == 0x9ac02800: // lslv, asrv
		op := OpShl
		if w&0xfc00 == 0x2800 {
			op = OpSar
		}
		l.define(rd, Inst{Op: op, A: l.reg(rn), B: l.reg(rm)})
	case w&0xffff0fe0 == 0x1a9f07e0 && l.fflags != nil: // cset wd after fcmp
		// fcmp sets C and V on unordered operands: EQ, MI and LS are
		// false there and NE true, as IEEE's eq, lt, le and ne.
		op, ok := map[uint32]Opcode{0: OpFEq, 1: OpFNe, 4: OpFLt, 9: OpFLe}[w>>12&15^1]
		if !ok {
			return fmt.Errorf("unsupported %v", mi.arm)
		}
		l.define(rd, Inst{Op: op, A: l.fflags[0], B: l.fflags[1]})
	case w&0xffff0fe0 == 0x1a9f07e0: // cset wd (csinc wd, wzr, wzr, !cond)
		c, ok := armCond(w>>12&15 ^ 1)
		if !ok || l.flags == nil {
			return fmt.Errorf("unsupported %v", mi.arm)
		}
		set, _ := SetOf(c)
		l.define(rd, Inst{Op: set, A: l.flags[0], B: l.flags[1]})
	case w&0xffe00c00 == 0x9a800000: // csel
		c, ok := armCond(w >> 12 & 15)
		if !ok || l.flags == nil {
			return fmt.Errorf("unsupported %v", mi.arm)
		}
		l.define(rd, Inst{Op: OpSelect, Cmp: c, A: l.flags[0], B: l.flags[1], C: l.reg(rn), D: l.reg(rm)})
	case w&0xfffffc00 == 0xdac01000, w&0xfffffc00 == 0xdac01800, w&0xfffffc00 == 0xdac01c00: // clz, ctz, cnt
		op := map[uint32]Opcode{0xdac01000: OpClz, 0xdac01800: OpCtz, 0xdac01c00: OpPopcnt}[w&0xfffffc00]
		l.define(rd, Inst{Op: op, A: l.reg(rn)})
	case w&0xffc00000 == 0xf9400000, w&0xffc00000 == 0xf9000000, w&0xffc00000 == 0xfd400000, w&0xffc00000 == 0xfd000000:
		// ldr, str x or d (unsigned offset)
		off := int64(w>>10&0xfff) * 8
		return l.memory(w&0x00400000 == 0, w&0x04000000 != 0, rd, rn, immediate(uint64(off/8)), off)
	case w&0xffe00c00 == 0xf8400000, w&0xffe00c00 == 0xf8000000, w&0xffe00c00 == 0xfc400000, w&0xffe00c00 == 0xfc000000:
		// ldur, stur x or d
		off := int64(int32(w<<11) >> 23) // imm9, sign-extended
		if off%8 != 0 {
			return fmt.Errorf("unsupported %v", mi.arm)
		}
		return l.memory(w&0x00400000 == 0, w&0x04000000 != 0, rd, rn, immediate(uint64(off/8)), off)
	case w&0xffe0fc00 == 0x38606800 && rn != armSP && rm != armXZR: // ldrb wt, [xn, xm]
		l.define(rd, Inst{Op: OpLoadByte, A: l.reg(rn), B: l.reg(rm)})
	case w&0xffe0fc00 == 0x38206800 && rn != armSP && rm != armXZR: // strb wt, [xn, xm]
		l.emit(Inst{Op: OpStoreByte, A: l.reg(rn), B: l.reg(rm), C: l.reg(rd)})
	case w&0xffe0fc00 == 0xf8607800, w&0xffe0fc00 == 0xf8207800, w&0xffe0fc00 == 0xfc607800, w&0xffe0fc00 == 0xfc207800:
		// ldr, str x or d [xn, xm, lsl #3]
		return l.memory(w&0x00400000 == 0, w&0x04000000 != 0, rd, rn, l.reg(rm), 0)
	case w&0xfffffc00 == 0x9e670000: // fmov dd, xn
		l.defineFP(rd, Inst{Op: OpMov, A: l.reg(rn)})
	case w&0xfffffc00 == 0x9e660000: // fmov xd, dn
		l.define(rd, Inst{Op: OpMov, A: regValue(armV0 + int(rn))})
	case w&0xfffffc00 == 0x1e604000: // fmov dd, dn
		l.defineFP(rd, Inst{Op: OpMov, A: regValue(armV0 + int(rn))})
	case w&0xffe0fc00 == 0x1e602800, w&0xffe0fc00 == 0x1e603800, w&0xffe0fc00 == 0x1e600800, w&0xffe0fc00 == 0x1e601800:
		// fadd, fsub, fmul, fdiv (double)
		op := map[uint32]Opcode{0x2800: OpFAdd, 0x3800: OpFSub, 0x0800: OpFMul, 0x1800: OpFDiv}[w&0xfc00]
		l.defineFP(rd, Inst{Op: op, A: regValue(armV0 + int(rn)), B: regValue(armV0 + int(rm))})
	case w&0xfffffc00 == 0x1e61c000: // fsqrt dd, dn
		l.defineFP(rd, Inst{Op: OpFSqrt, A: regValue(armV0 + int(rn))})
	case w&0xffe0fc1f == 0x1e602000: // fcmp dn, dm
		l.flags, l.fflags = nil, &[2]Value{l.copyOf(regValue(armV0 + int(rn))), l.copyOf(regValue(armV0 + int(rm)))}
	case w&0xfffffc00 == 0x9e620000: // scvtf dd, xn
		l.defineFP(rd, Inst{Op: OpIntToFloat, A: l.reg(rn)})
	case w&0xfffffc00 == 0x9e780000: // fcvtzs xd, dn: truncates, saturates, NaN to 0
		l.define(rd, Inst{Op: OpFloatToInt, A: regValue(armV0 + int(rn))})
	case w&0xffffffe0 == 0xc8dffc00|armX8<<5: // ldar xt, [x8]
		return l.atomic(rd, Inst{Target: atomicGet})
	case w&0xffffffe0 == 0xc89ffc00|armX8<<5: // stlr xt, [x8]
		return l.atomic(armXZR, Inst{Target: atomicSet, Args: []Value{l.reg(rd)}})
	case w&0xffe0ffe0 == 0xf8e00000|armX8<<5: // ldaddal xs, xt, [x8]: xt ← old, word += xs
		return l.atomic(rd, Inst{Target: atomicAdd, Args: []Value{l.reg(rm)}})
	case w&0xffe0ffe0 == 0xc8e0fc00|armX8<<5: // casal xs, xt, [x8]: xs ← old, word = xt if old = xs
		return l.atomic(rm, Inst{Target: atomicCAS, Args: []Value{l.reg(rm), l.reg(rd)}})
	case w == armDMBISH:
		l.emit(Inst{Op: OpFence})
	case w == armDMBSY: // orders device accesses too
		l.emit(Inst{Op: OpFence, Target: fenceIO})
	default:
		return fmt.Errorf("unsupported %v", mi.arm)
	}
	return nil
}
