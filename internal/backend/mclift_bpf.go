package backend

import (
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
)

// eBPF lifting (mclift.go): the instruction format of RFC 9669, read from
// the bytes decodeBPF checked. Register rn is lifted as color n; below
// r10 lie the frame blocks (a doubleword at r10 − k inside them is the
// one-word frame block at k), then spill slot s at r10 − 8 − F − s for F
// bytes of frame blocks; mov rX, r10; add rX, −k is the frame address
// k bytes below r10, and a doubleword access through another register a
// load or store of the word at its offset. There is no prologue (the
// kernel keeps r6–r9 across calls and the frame is r10's) but a trap
// word's (below).
//
// A bounded frame or block access (encode_bpf_isa.go frameAccess) is the
// run: if r4 > w−1 (unsigned) goto T; r4 <<= 3; r4 += b (b from a spill
// slot through r5); a stored value staged in r5; the doubleword access
// at r4 − k (b = r10: the frame block at k) or at r4 (the block at b),
// where T ends the program with status 70. It means exactly the access of
// word r4 of the w-word block, which exits with the bounds status outside
// it, and lifts as that access (with r4's shifted address), so the jump
// to T makes no block of its own.
//
// The trap convention (bpf_calls.go) lifts as what it implements: the
// first instruction of a function with a trap word (the entry's zeroing
// of the flag, a subprogram's keeping of its address) is a prologue; a
// subprogram's raise (r5 = the trap word; *r5 = 1; exit) is the exit
// with r0's status; and a call of a raising subprogram with the flag's
// address after its arguments, followed by the check of the flag that
// jumps to an exit, is the call, whose ending the program the check
// passes on.
//
// The expansions of std::bpf's runtime calls (encode_bpf_helpers.go:
// helper calls, map loads, context and packet reads, with internal
// control flow) are axiomatized like a verified compiler's builtins: the
// lifter re-expands each runtime call of the function's MIR, in code
// order, and where the decoded bytes are exactly that expansion lifts
// them as the call (opaque, clobbering the caller-saved registers, as
// the allocated MIR's call is). A deviating sequence is not lifted, and
// the function keeps the level-1 check.

// bpfLiftContext is what lifting needs of a function beyond its code: its
// runtime calls in code order and the program they serve, for the helper
// axioms, the size of its frame blocks, the frame offset of its scratch
// words and that of its trap word (0: none).
type bpfLiftContext struct {
	calls                []Inst
	frame, scratch, trap int
	prog                 *BPFProgram
}

// bpfLiftContextOf is the lift context of fn, of a module with trap
// convention traps; nil without runtime calls, frame blocks and a trap
// word.
func bpfLiftContextOf(fn *Function, prog *BPFProgram, traps bpfTraps) *bpfLiftContext {
	var calls []Inst
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			if inst.Op == OpCall && strings.HasPrefix(inst.Target, bpfRuntimePrefix) {
				calls = append(calls, Inst{Op: OpCall, Dst: inst.Dst, Target: inst.Target, Args: inst.Args})
			}
		}
	}
	frame, trap := bpfFrameBytes(*fn), 0
	if traps.word(fn) {
		trap = bpfSpillBytes(*fn) + 8
	}
	if calls == nil && frame == 0 && trap == 0 {
		return nil
	}
	return &bpfLiftContext{calls: calls, frame: frame, scratch: frame + bpfSlotBytes(*fn), trap: trap, prog: prog}
}

// bpfLifter lifts one function's eBPF code.
type bpfLifter struct {
	fm      FuncMap
	rf      *regFile
	byStart map[int]*FuncMap
	temp    int
	// runtime maps the offset of each matched expansion to its call,
	// frames that of each bounded access to its lifted form, raises
	// that of each raise.
	runtime map[int]Inst
	frames  map[int][]Inst
	raises  map[int]bool
	liftOutput
}

func liftBPF(insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	l := &bpfLifter{fm: fm, rf: rf, byStart: starts, temp: liftTemp0}
	l.boundedCalls = true
	locs := rf.argLocs(nil, fm.Sig)
	insts, body := l.collapseTraps(l.collapseRuntime(insts))
	insts = l.collapseFrames(insts)
	ends := func(mi *machineInst) bool { return mi.bpf[0] == bpfEXIT || mi.hasTo && !mi.call }
	leaders, err := machineBlocks(insts, fm, ends)
	if err != nil {
		return nil, err
	}
	blocks, errs, err := liftedBlocks(insts, leaders, body, &l.liftOutput, l.block)
	if err != nil {
		return nil, err
	}
	return liftedFunction(fm, locs, blocks, errs, &l.liftOutput)
}

// frameBytes is the size of the function's frame blocks.
func (l *bpfLifter) frameBytes() int {
	if l.fm.bpf == nil {
		return 0
	}
	return l.fm.bpf.frame
}

// trapEncoder is an encoder in the function's trap convention, whose
// sequences the lifter matches.
func (l *bpfLifter) trapEncoder() *bpfEncoder {
	return &bpfEncoder{labels: map[string]int{}, trap: l.fm.bpf.trap, entry: l.fm.Entry}
}

// collapseTraps finds the trap convention's sequences of a function with
// a trap word: its prologue, which it returns the index after (0 without
// a trap word), each raise, collapsed into one instruction spanning it
// with the exit's bytes, which block lifts as the exit, and each call of
// a raising subprogram with its flag argument and check, collapsed into
// one instruction spanning them with the call's bytes and target.
func (l *bpfLifter) collapseTraps(insts []machineInst) ([]machineInst, int) {
	if l.fm.bpf == nil || l.fm.bpf.trap == 0 {
		return insts, 0
	}
	e := l.trapEncoder()
	e.trapPrologue(len(l.fm.Sig.Params))
	if _, ok := bpfMatch(insts, 0, e.code); !ok {
		return insts, 0 // no prologue: the trap word's accesses stay unlifted
	}
	e.code = nil
	e.raise()
	raise := e.code
	e.code = nil
	e.checkRaised()
	check := e.code[:len(e.code)-8]
	isExit := func(at int) bool {
		i, ok := slices.BinarySearchFunc(insts, at, func(mi machineInst, at int) int { return mi.at - at })
		return ok && insts[i].bpf[0] == bpfEXIT && len(insts[i].bpf) == 8
	}
	out := make([]machineInst, 0, len(insts))
	out = append(out, insts[0])
	for i := 1; i < len(insts); i++ {
		if !l.fm.Entry {
			if j, ok := bpfMatch(insts, i, raise); ok {
				if l.raises == nil {
					l.raises = map[int]bool{}
				}
				l.raises[insts[i].at] = true
				out = append(out, machineInst{at: insts[i].at, size: len(raise), bpf: insts[j-1].bpf})
				i = j - 1
				continue
			}
		}
		if c, last, ok := l.raisingCall(insts, i, check, isExit); ok {
			out = append(out, c)
			i = last
			continue
		}
		out = append(out, insts[i])
	}
	return out, 1
}

// raisingCall matches the call of a raising subprogram at insts[i]: the
// flag's address in the argument register after the callee's parameters,
// the call, the flag check (check, then jne r5, 0 to an exit); it
// returns the call spanning the run and the index of its last
// instruction.
func (l *bpfLifter) raisingCall(insts []machineInst, i int, check []byte, isExit func(int) bool) (machineInst, int, bool) {
	op, reg, _, _, _ := bpfFields(insts[i].bpf)
	if reg < bpfR1 || reg > bpfR5 || op != bpfMOV|bpfX && op != bpfLDXDW {
		return machineInst{}, 0, false
	}
	e := l.trapEncoder()
	e.flagAddress(reg)
	at, ok := bpfMatch(insts, i, e.code)
	if !ok || at >= len(insts) || !insts[at].call || insts[at].bpf[0] != bpfCALL {
		return machineInst{}, 0, false
	}
	callee, ok := l.byStart[insts[at].target]
	if !ok || reg != bpfR1+len(callee.Sig.Params) {
		return machineInst{}, 0, false
	}
	j, ok := bpfMatch(insts, at+1, check)
	if !ok || j >= len(insts) || !insts[j].hasTo || !isExit(insts[j].target) {
		return machineInst{}, 0, false
	}
	if o, d, s, off, imm := bpfFields(insts[j].bpf); o != bpfJNE|bpfK || d != bpfR5 || s != 0 || imm != 0 || off < 0 {
		return machineInst{}, 0, false
	}
	c := insts[at]
	c.at, c.size = insts[i].at, insts[j].at+insts[j].size-insts[i].at
	return c, j, true
}

// collapseFrames replaces each bounded frame or block access by one
// instruction spanning it, which block lifts as the access. Its trap
// must end the program: the entry's exit, a subprogram's raise.
func (l *bpfLifter) collapseFrames(insts []machineInst) []machineInst {
	find := func(at int) int {
		i, ok := slices.BinarySearchFunc(insts, at, func(mi machineInst, at int) int { return mi.at - at })
		if !ok {
			return -1
		}
		return i
	}
	is := func(i int, op byte, dst, src int, off int16, imm uint64) bool {
		if i < 0 || i >= len(insts) {
			return false
		}
		o, d, s, f, m := bpfFields(insts[i].bpf)
		return o == op && d == dst && s == src && f == off && m == imm
	}
	// ends reports that insts[t] ends the program.
	ends := func(t int) bool {
		if l.fm.Entry {
			return is(t, bpfEXIT, 0, 0, 0, 0)
		}
		return t < len(insts) && l.raises[insts[t].at]
	}
	// fill is the lifted form of a doubleword load of r5 from the stack
	// or of an lddw into r5 at insts[i].
	fill := func(i int) (Inst, bool) {
		if i >= len(insts) {
			return Inst{}, false
		}
		op, dst, src, off, imm := bpfFields(insts[i].bpf)
		switch {
		case dst != bpfR5:
		case op == bpfLDDW && src == 0:
			return Inst{Op: OpMov, Dst: regValue(bpfR5), A: immediate(imm)}, true
		case op == bpfLDXDW && src == bpfR10:
			in, err := l.stackLoad(bpfR5, off)
			return in, err == nil
		}
		return Inst{}, false
	}
	out := make([]machineInst, 0, len(insts))
	for i := 0; i < len(insts); i++ {
		op, dst, _, _, bound := bpfFields(insts[i].bpf)
		t := -1
		if insts[i].hasTo {
			t = find(insts[i].target)
		}
		if op != bpfJGT|bpfK || dst != bpfR4 || bound >= bpfFrameWords || t < 0 ||
			!is(t, bpfMOV|bpfK, bpfR0, 0, 0, trapExitCode) || !ends(t+1) || !is(i+1, bpfLSH|bpfK, bpfR4, 0, 0, 3) {
			out = append(out, insts[i])
			continue
		}
		l.temp++
		index := regValue(l.temp)
		lifted := []Inst{
			{Op: OpMov, Dst: index, A: regValue(bpfR4)},
			{Op: OpShl, Dst: regValue(bpfR4), A: regValue(bpfR4), B: immediate(3)},
		}
		j := i + 2
		if in, ok := fill(j); ok {
			lifted = append(lifted, in)
			j++
		}
		aop, adst, base, _, _ := bpfFields(insts[min(j, len(insts)-1)].bpf)
		if j >= len(insts) || aop != bpfADD|bpfX || adst != bpfR4 || base == bpfR4 {
			out = append(out, insts[i])
			continue
		}
		lifted = append(lifted, Inst{Op: OpAdd, Dst: regValue(bpfR4), A: regValue(bpfR4), B: regValue(base)})
		j++
		if in, ok := fill(j); ok {
			lifted = append(lifted, in)
			j++
		}
		if j >= len(insts) {
			out = append(out, insts[i])
			continue
		}
		aop, adst, asrc, aoff, aimm := bpfFields(insts[j].bpf)
		words := immediate(bound + 1)
		// at is the access's block: the frame block k bytes below r10,
		// or the block at the base register.
		k := -int(aoff)
		frame := base == bpfR10
		if frame && (k <= 0 || k%8 != 0) || !frame && aoff != 0 {
			out = append(out, insts[i])
			continue
		}
		var access Inst
		switch {
		case aop == bpfLDXDW && asrc == bpfR4:
			access = Inst{Op: OpBlockLoad, Dst: regValue(adst), A: index, B: regValue(base), C: words}
		case aop == bpfSTXDW && adst == bpfR4:
			access = Inst{Op: OpBlockStore, A: index, B: regValue(base), C: regValue(asrc), D: words}
		case aop == bpfSTDW && adst == bpfR4:
			access = Inst{Op: OpBlockStore, A: index, B: regValue(base), C: immediate(aimm), D: words}
		default:
			out = append(out, insts[i])
			continue
		}
		if frame {
			access.B = immediate(uint64(k))
			access.Op = OpFrameLoad
			if access.Dst.Kind == NoValue {
				access.Op = OpFrameStore
			}
		}
		lifted = append(lifted, access)
		if l.frames == nil {
			l.frames = map[int][]Inst{}
		}
		l.frames[insts[i].at] = lifted
		size := insts[j].at + insts[j].size - insts[i].at
		out = append(out, machineInst{at: insts[i].at, size: size, bpf: insts[i].bpf})
		i = j
	}
	return out
}

// collapseRuntime replaces each run of instructions that is exactly the
// expansion of the function's next runtime call by one instruction
// spanning it, which block lifts as the call.
func (l *bpfLifter) collapseRuntime(insts []machineInst) []machineInst {
	ctx := l.fm.bpf
	if ctx == nil {
		return insts
	}
	l.runtime = make(map[int]Inst, len(ctx.calls))
	out := make([]machineInst, 0, len(insts))
	k := 0
	var want []byte
	for i := 0; i < len(insts); {
		if k < len(ctx.calls) && want == nil {
			e := &bpfEncoder{labels: map[string]int{}, frame: ctx.frame, scratch: ctx.scratch, prog: ctx.prog}
			if e.helper(ctx.calls[k]) != nil || len(e.code) == 0 {
				k = len(ctx.calls) // no axiom: the rest stays unlifted
			} else {
				want = e.code
			}
		}
		if want != nil {
			if j, ok := bpfMatch(insts, i, want); ok {
				out = append(out, machineInst{at: insts[i].at, size: len(want), bpf: insts[i].bpf})
				l.runtime[insts[i].at] = ctx.calls[k]
				i, k, want = j, k+1, nil
				continue
			}
		}
		out = append(out, insts[i])
		i++
	}
	return out
}

// bpfMatch reports whether the instructions from insts[i] on are exactly
// the bytes want, and the index after them.
func bpfMatch(insts []machineInst, i int, want []byte) (int, bool) {
	for p := 0; p < len(want); i++ {
		if i >= len(insts) || p+len(insts[i].bpf) > len(want) || string(insts[i].bpf) != string(want[p:p+len(insts[i].bpf)]) {
			return 0, false
		}
		p += len(insts[i].bpf)
	}
	return i, true
}

func (l *bpfLifter) copyOf(v Value) Value {
	if v.Kind == Immediate {
		return v
	}
	l.temp++
	t := regValue(l.temp)
	l.emit(Inst{Op: OpMov, Dst: t, A: v})
	return t
}

// fields decodes an instruction: opcode, registers, offset and the
// sign-extended immediate (lddw: the whole 64-bit constant).
func bpfFields(b []byte) (op byte, dst, src int, off int16, imm uint64) {
	op, dst, src = b[0], int(b[1]&0xf), int(b[1]>>4)
	off = int16(binary.LittleEndian.Uint16(b[2:]))
	imm = uint64(int64(int32(binary.LittleEndian.Uint32(b[4:]))))
	if op == bpfLDDW {
		imm = uint64(binary.LittleEndian.Uint32(b[4:])) | uint64(binary.LittleEndian.Uint32(b[12:]))<<32
	}
	return
}

// stack maps the doubleword at r10 + off to the one-word frame block at
// −off, when it lies among the frame blocks, else to its spill slot.
func (l *bpfLifter) stack(off int16) (frame uint64, slot Value, err error) {
	k := -int(off)
	if k <= 0 || k%8 != 0 {
		return 0, Value{}, fmt.Errorf("stack access at r10%+d", off)
	}
	if k <= l.frameBytes() {
		return uint64(k), Value{}, nil
	}
	return 0, Value{Kind: StackSlot, ID: k - 8 - l.frameBytes()}, nil
}

// stackLoad is the lifted form of dst = the doubleword at r10 + off: the
// load of a one-word frame block or the read of a spill slot.
func (l *bpfLifter) stackLoad(dst int, off int16) (Inst, error) {
	k, s, err := l.stack(off)
	if err != nil {
		return Inst{}, err
	}
	if k != 0 {
		return Inst{Op: OpFrameLoad, Dst: regValue(dst), A: immediate(0), B: immediate(k), C: immediate(1)}, nil
	}
	return Inst{Op: OpMov, Dst: regValue(dst), A: s}, nil
}

// bpfALU maps the ALU64 operation codes (opcode & 0xf0, class 7) to MIR.
var bpfALU = map[byte]Opcode{
	bpfADD &^ 7: OpAdd, bpfSUB &^ 7: OpSub, bpfMUL &^ 7: OpMul, bpfOR &^ 7: OpOr,
	bpfAND &^ 7: OpAnd, bpfLSH &^ 7: OpShl, bpfXOR &^ 7: OpXor, bpfARSH &^ 7: OpSar,
}

// bpfJumps maps the JMP-class signed and equality conditions.
var bpfJumps = map[byte]Cond{
	bpfJEQ &^ 7: CondEq, bpfJNE &^ 7: CondNe, bpfJSGT &^ 7: CondGt, bpfJSGE &^ 7: CondGe,
	bpfJSLT &^ 7: CondLt, bpfJSLE &^ 7: CondLe,
}

// block emits one basic block's instructions and returns its terminator.
func (l *bpfLifter) block(insts []machineInst, next string) (Term, error) {
	for k := 0; k < len(insts); k++ {
		mi := &insts[k]
		if call, ok := l.runtime[mi.at]; ok {
			l.emit(call)
			continue
		}
		if access, ok := l.frames[mi.at]; ok {
			for _, in := range access {
				l.emit(in)
			}
			continue
		}
		if l.raises[mi.at] {
			return Term{Kind: TermExit, Value: regValue(bpfR0)}, nil
		}
		op, dst, src, off, imm := bpfFields(mi.bpf)
		operand := immediate(imm)
		if op&bpfX != 0 {
			operand = regValue(src)
		}
		switch {
		case op == bpfEXIT:
			if l.fm.Entry {
				return Term{Kind: TermExit, Value: regValue(bpfR0)}, nil
			}
			return Term{Kind: TermReturn, Value: regValue(bpfR0)}, nil
		case op == bpfJA:
			return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
		case op == bpfCALL && mi.call:
			callee, ok := l.byStart[mi.target]
			if !ok {
				return Term{}, fmt.Errorf("call to %#x", mi.target)
			}
			args, err := liftCallArgs(l.rf, callee.Name, callee.Sig, nil)
			if err != nil {
				return Term{}, err
			}
			l.emit(Inst{Op: OpCall, Dst: regValue(bpfR0), Target: callee.Name, Args: args})
		case op&7 == 0x05 && mi.hasTo:
			c, ok := bpfJumps[op&0xf0]
			if !ok || next == "" {
				return Term{}, fmt.Errorf("unsupported jump %#02x", op)
			}
			return Term{Kind: TermIf, Cmp: c, A: l.copyOf(regValue(dst)), B: l.copyOf(operand),
				Then: liftLabel(mi.target), Else: next}, nil
		case op == bpfLDDW && src == 0: // src_reg 1 loads a map, not a constant
			l.emit(Inst{Op: OpMov, Dst: regValue(dst), A: immediate(imm)})
		case op == bpfMOV|bpfX && src == bpfR10:
			// mov rX, r10; add rX, −B: the frame address B bytes below.
			if k+1 >= len(insts) {
				return Term{}, fmt.Errorf("a copy of the frame pointer")
			}
			aop, adst, _, _, aimm := bpfFields(insts[k+1].bpf)
			b := -int64(aimm)
			if aop != bpfADD|bpfK || adst != dst || b < 0 || b%8 != 0 || b > int64(l.frameBytes()) {
				return Term{}, fmt.Errorf("a copy of the frame pointer")
			}
			l.emit(Inst{Op: OpFrameAddr, Dst: regValue(dst), B: immediate(uint64(b))})
			k++
		case op&^bpfX == bpfMOV:
			l.emit(Inst{Op: OpMov, Dst: regValue(dst), A: operand})
		case op == bpfLDXDW && src == bpfR10:
			in, err := l.stackLoad(dst, off)
			if err != nil {
				return Term{}, err
			}
			l.emit(in)
		case (op == bpfSTXDW || op == bpfSTDW) && dst == bpfR10:
			value := regValue(src)
			if op == bpfSTDW {
				value = immediate(imm)
			}
			w, s, err := l.stack(off)
			if err != nil {
				return Term{}, err
			}
			if w != 0 {
				l.emit(Inst{Op: OpFrameStore, A: immediate(0), B: immediate(w), C: value, D: immediate(1)})
				continue
			}
			l.emit(Inst{Op: OpMov, Dst: s, A: value})
		case op == bpfLDXDW && off%8 == 0:
			// A word through an address a parameter received.
			l.emit(Inst{Op: OpLoad, Dst: regValue(dst), A: regValue(src), B: immediate(uint64(int64(off) / 8))})
		case (op == bpfSTXDW || op == bpfSTDW) && off%8 == 0:
			value := regValue(src)
			if op == bpfSTDW {
				value = immediate(imm)
			}
			l.emit(Inst{Op: OpStore, A: regValue(dst), B: immediate(uint64(int64(off) / 8)), C: value})
		case op&7 == 0x07 && (op&0xf0 == bpfDIV&^7 || op&0xf0 == bpfMOD&^7) && off == 1:
			mop := OpDiv
			if op&0xf0 == bpfMOD&^7 {
				mop = OpMod
			}
			l.emit(Inst{Op: mop, Dst: regValue(dst), A: regValue(dst), B: operand})
		case op&7 == 0x07 && bpfALU[op&0xf0] != OpMov:
			if op&0xf0 == bpfLSH&^7 || op&0xf0 == bpfARSH&^7 {
				if op&bpfX == 0 {
					operand = immediate(imm & 63)
				}
			}
			l.emit(Inst{Op: bpfALU[op&0xf0], Dst: regValue(dst), A: regValue(dst), B: operand})
		default:
			return Term{}, fmt.Errorf("unsupported eBPF instruction %#02x", op)
		}
	}
	if next == "" {
		return Term{}, fmt.Errorf("falls off the function end")
	}
	return Term{Kind: TermBranch, Then: next}, nil
}
