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
	temp    int
	liftOutput
	// Per-block facts, as in x86Lifter: the operands of the last cmp
	// (copied to temporaries) and known constants.
	flags *[2]Value
	konst map[int]uint64
	// ovf indexes the lifted add or sub whose overflow flag is current
	// (-1 when none): a b.vs to an overflow exit right after it makes it
	// the checked operation.
	ovf int
	all []machineInst // the function's instructions, by offset
	// arena: the entry mapped the arena before its first lifted block,
	// which then starts by defining the registers mapArena leaves.
	arena  bool
	bodyAt int // offset of the first instruction after the prologue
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
		l.locs = rf.argLocs(nil, fm.Sig.Params)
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
	// Saves: stp/str of callee-saved registers (and x30) at consecutive
	// offsets from sp upwards.
	callee := rf.calleeSaved() | 1<<armX30
	next := int64(-1)
	for body < len(insts) {
		w := insts[body].arm.Enc
		var regs []uint32
		var off int64
		switch {
		case w&0xffc00000 == 0xa9000000 && w>>5&31 == armSP: // stp
			regs, off = []uint32{w & 31, w >> 10 & 31}, int64(int32(w<<10)>>25)*8
		case w&0xffc00000 == 0xf9000000 && w>>5&31 == armSP: // str
			regs, off = []uint32{w & 31}, int64(w>>10&0xfff)*8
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
	ends := func(mi *machineInst) bool {
		w := mi.arm.Enc
		return w == armRet || w == armSVC || mi.hasTo && !mi.call
	}
	leaders, err := machineBlocks(insts, fm, ends)
	if err != nil {
		return nil, err
	}
	blocks, errs, err := liftedBlocks(insts, leaders, body, &l.liftOutput, l.block)
	if err != nil {
		return nil, err
	}
	return liftedFunction(fm, l.locs, blocks, errs)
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
	in.Dst = regValue(r)
	l.emit(in)
	delete(l.konst, r)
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

// memory lifts a 64-bit load or store of rt at base rn with index (an
// element index value or immediate).
func (l *armLifter) memory(store bool, rt, rn uint32, index Value, off int64) error {
	if rn == armSP {
		if index.Kind != Immediate {
			return fmt.Errorf("indexed stack access")
		}
		loc, err := l.spOffset(off)
		if err != nil {
			return err
		}
		if store {
			if loc.Kind != StackSlot {
				return fmt.Errorf("store to an incoming parameter")
			}
			l.emit(Inst{Op: OpMov, Dst: loc, A: l.reg(rt)})
			return nil
		}
		l.define(rt, Inst{Op: OpMov, A: loc})
		return nil
	}
	if store {
		l.emit(Inst{Op: OpStore, A: l.reg(rn), B: index, C: l.reg(rt)})
		return nil
	}
	l.define(rt, Inst{Op: OpLoad, A: l.reg(rn), B: index})
	return nil
}

// epilogue checks rest (from the first register reload or the sp
// adjustment on) is the epilogue and returns how many instructions
// precede its ret or tail branch.
func (l *armLifter) epilogue(rest []machineInst) (int, error) {
	i := 0
	for _, w := range l.restore {
		if i >= len(rest) || rest[i].arm.Enc != w {
			return 0, fmt.Errorf("epilogue misses the reload %#08x", w)
		}
		i++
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
	if freed != l.frame || i >= len(rest) || rest[i].arm.Enc != armRet && !(rest[i].hasTo && rest[i].jump) {
		return 0, fmt.Errorf("epilogue frees %d of %d bytes", freed, l.frame)
	}
	return i, nil
}

// block emits one basic block's instructions and returns its terminator.
func (l *armLifter) block(insts []machineInst, next string) (Term, error) {
	l.flags, l.konst, l.ovf = nil, map[int]uint64{}, -1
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
		case len(l.restore) > 0 && w == l.restore[0] || spAdd:
			n, err := l.epilogue(insts[k:])
			if err != nil {
				return Term{}, err
			}
			k += n - 1
			continue
		case w == armRet:
			return Term{Kind: TermReturn, Value: l.reg(armX0)}, nil
		case w == armSVC:
			if v, ok := l.konst[armX8]; !ok || v != genericExitGroup {
				return Term{}, fmt.Errorf("unsupported %v", mi.arm)
			}
			return Term{Kind: TermExit, Value: l.reg(armX0)}, nil
		case mi.call && l.isHalt(mi):
			return Term{Kind: TermExit, Value: l.reg(armX0)}, nil
		case mi.call:
			if err := l.call(mi); err != nil {
				return Term{}, err
			}
		case mi.hasTo && mi.jump:
			if mi.target >= l.fm.Start && mi.target < l.fm.End {
				return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
			}
			if err := l.call(mi); err != nil {
				return Term{}, err
			}
			return Term{Kind: TermReturn, Value: l.reg(armX0)}, nil
		case mi.hasTo:
			return l.condBranch(mi, next)
		case w&0x9f000000 == 0x90000000 && l.fm.Data[mi.at] != "" && k+1 < len(insts) &&
			insts[k+1].arm.Enc&0xffc003ff == 0x91000000|(w&31)<<5|w&31:
			// adrp rd, sym; add rd, rd, :lo12:sym: the encoder's OpDataAddr.
			l.define(w&31, Inst{Op: OpDataAddr, Target: l.fm.Data[mi.at]})
			k++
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
// another object.
func (l *armLifter) call(mi *machineInst) error {
	var name string
	var sig Signature
	if ext, ok := externCall(AArch64, l.fm, mi); ok {
		name, sig = ext.Symbol, ext.Sig
	} else if callee, ok := l.byStart[mi.target]; ok {
		name, sig = callee.Name, callee.Sig
	} else {
		return fmt.Errorf("call to %#x", mi.target)
	}
	args, err := liftCallArgs(l.rf, name, sig)
	if err != nil {
		return err
	}
	if name == rtWrite {
		// Freestanding code's write (freestanding.go).
		l.emit(Inst{Op: OpSys, Dst: regValue(armX0), Target: sysWrite, Args: args})
		l.flags, l.konst = nil, map[int]uint64{}
		return nil
	}
	l.emit(Inst{Op: OpCall, Dst: regValue(l.rf.resultColor(sig.Result)), Target: name, Args: args})
	l.flags, l.konst = nil, map[int]uint64{}
	return nil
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
			l.ovf, l.flags = len(l.insts)-1, nil
		}
	case w&0xff80001f == 0xb100001f: // cmn xn, #imm
		imm := uint64(w >> 10 & 0xfff)
		if w&(1<<22) != 0 {
			imm <<= 12
		}
		l.flags = &[2]Value{l.copyOf(l.reg(rn)), immediate(-imm)}
	case w&0xffc00000 == 0xd3400000 && w>>10&63 != 63 && (w>>10&63)+1 == w>>16&63: // lsl #s: ubfm immr = 64−s, imms = 63−s
		l.define(rd, Inst{Op: OpShl, A: l.reg(rn), B: immediate(uint64(63 - w>>10&63))})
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
		l.ovf, l.flags = len(l.insts)-1, nil
	case w&0xff800000 == 0xf2800000: // movk
		shift := 16 * (w >> 21 & 3)
		v := uint64(w>>5&0xffff) << shift
		kept := l.newTemp()
		l.emit(Inst{Op: OpAnd, Dst: kept, A: l.reg(rd), B: immediate(^(uint64(0xffff) << shift))})
		old, known := l.konst[int(rd)]
		l.define(rd, Inst{Op: OpOr, A: kept, B: immediate(v)})
		if known {
			l.konst[int(rd)] = old&^(0xffff<<shift) | v
		}
	case w&0xff200000 == 0xaa000000, w&0xff200000 == 0x8b000000, w&0xff200000 == 0xcb000000,
		w&0xff200000 == 0x8a000000, w&0xff200000 == 0xca000000, w&0xff200000 == 0x8a200000:
		// orr, add, sub, and, eor, bic (shifted register)
		op := map[uint32]Opcode{0xaa000000: OpOr, 0x8b000000: OpAdd, 0xcb000000: OpSub,
			0x8a000000: OpAnd, 0xca000000: OpXor, 0x8a200000: OpAndNot}[w&0xff200000]
		b, err := l.shifted(w)
		if err != nil {
			return err
		}
		if op == OpOr && rn == armXZR { // mov xd, xm
			l.define(rd, Inst{Op: OpMov, A: b})
			return nil
		}
		l.define(rd, Inst{Op: op, A: l.reg(rn), B: b})
	case w&0xff200000 == 0xeb000000 && rd == armXZR: // cmp (subs xzr)
		b, err := l.shifted(w)
		if err != nil {
			return err
		}
		l.flags = &[2]Value{l.copyOf(l.reg(rn)), l.copyOf(b)}
	case w&0xff80001f == 0xf100001f: // cmp xn, #imm
		imm := uint64(w >> 10 & 0xfff)
		if w&(1<<22) != 0 {
			imm <<= 12
		}
		l.flags = &[2]Value{l.copyOf(l.reg(rn)), immediate(imm)}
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
	case w&0xffe0fc00 == 0x9ac02000, w&0xffe0fc00 == 0x9ac02800: // lslv, asrv
		op := OpShl
		if w&0xfc00 == 0x2800 {
			op = OpSar
		}
		l.define(rd, Inst{Op: op, A: l.reg(rn), B: l.reg(rm)})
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
	case w&0xffc00000 == 0xf9400000, w&0xffc00000 == 0xf9000000: // ldr, str (unsigned offset)
		off := int64(w>>10&0xfff) * 8
		return l.memory(w&0xffc00000 == 0xf9000000, rd, rn, immediate(uint64(off/8)), off)
	case w&0xffe00c00 == 0xf8400000, w&0xffe00c00 == 0xf8000000: // ldur, stur
		off := int64(int32(w<<11) >> 23) // imm9, sign-extended
		if off%8 != 0 {
			return fmt.Errorf("unsupported %v", mi.arm)
		}
		return l.memory(w&0xffe00c00 == 0xf8000000, rd, rn, immediate(uint64(off/8)), off)
	case w&0xffe0fc00 == 0x38606800 && rn != armSP && rm != armXZR: // ldrb wt, [xn, xm]
		l.define(rd, Inst{Op: OpLoadByte, A: l.reg(rn), B: l.reg(rm)})
	case w&0xffe0fc00 == 0x38206800 && rn != armSP && rm != armXZR: // strb wt, [xn, xm]
		l.emit(Inst{Op: OpStoreByte, A: l.reg(rn), B: l.reg(rm), C: l.reg(rd)})
	case w&0xffe0fc00 == 0xf8607800, w&0xffe0fc00 == 0xf8207800: // ldr, str [xn, xm, lsl #3]
		return l.memory(w&0xffe0fc00 == 0xf8207800, rd, rn, l.reg(rm), 0)
	default:
		return fmt.Errorf("unsupported %v", mi.arm)
	}
	return nil
}
