package backend

import "encoding/binary"

// Runtime sequences of AArch64 code with internal control flow, lifted as
// axioms like mclift_runtime.go's x86-64 ones: each exact sequence (every
// word checked, branch targets included) becomes its MIR operation. They
// are the allocation (alloc), the exclusive-pair loops of the atomics
// without FEAT_LSE (atomic) and the NEON fill and copy loops of OpVector
// (vector) from their shift of the count on; registers a sequence leaves
// behind are unknown afterwards.

// armMatch matches instruction words from insts[at] on.
type armMatch struct {
	insts []machineInst
	at    int
	ok    bool
}

// word matches the next word exactly.
func (m *armMatch) word(w uint32) {
	m.masked(^uint32(0), w)
}

// masked matches the next word's bits under mask and returns the word.
func (m *armMatch) masked(mask, w uint32) uint32 {
	if !m.ok || m.at >= len(m.insts) || m.insts[m.at].builtin != nil || m.insts[m.at].arm.Enc&mask != w {
		m.ok = false
		return 0
	}
	m.at++
	return m.insts[m.at-1].arm.Enc
}

// branch matches a branch (bits under mask) to the instruction at index
// to, which may be the end of insts.
func (m *armMatch) branch(mask, w uint32, to *int) {
	at := m.at
	m.masked(mask, w)
	if !m.ok {
		return
	}
	*to = m.insts[at].target
}

// offset is the byte offset of instruction i, or of the end of the
// matched instructions.
func (m *armMatch) offset(i int) int {
	if i < len(m.insts) {
		return m.insts[i].at
	}
	last := &m.insts[len(m.insts)-1]
	return last.at + last.size
}

// halt matches an exit with status code: a call of hi%flush when the
// module buffers its output, mov x0, #code, then mov x8, #exit_group;
// svc or freestanding code's bl hi_halt.
func (l *armLifter) halt(m *armMatch, code uint32) {
	if m.ok && m.at < len(m.insts) && m.insts[m.at].call {
		if f := l.byStart[m.insts[m.at].target]; f != nil && f.Name == rtFlush {
			m.at++
		}
	}
	m.word(0xd2800000 | code<<5 | armX0)
	if m.ok && m.at < len(m.insts) && l.isHalt(&m.insts[m.at]) {
		m.at++
		return
	}
	m.word(0xd2800000 | genericExitGroup<<5 | armX8)
	m.word(armSVC)
}

// collapseBuiltins returns insts with each runtime sequence from index
// from on replaced by one pseudo-instruction (a copy when any is).
func (l *armLifter) collapseBuiltins(insts []machineInst, from int) []machineInst {
	var out []machineInst
	for i := from; i < len(insts); {
		n, lifted := l.matchAlloc(insts, i)
		if n == 0 {
			n, lifted = l.matchExclusive(insts, i)
		}
		if n == 0 {
			n, lifted = l.matchVector(insts, i)
		}
		if n == 0 {
			n, lifted = l.matchThread(insts, i)
		}
		if n == 0 {
			if out != nil {
				out = append(out, insts[i])
			}
			i++
			continue
		}
		if out == nil {
			out = append(make([]machineInst, 0, len(insts)), insts[:i]...)
		}
		last := &insts[i+n-1]
		out = append(out, machineInst{at: insts[i].at, size: last.at + last.size - insts[i].at, builtin: &builtinInst{insts: lifted}})
		i += n
	}
	if out == nil {
		return insts
	}
	return out
}

// armUnknown is an instruction leaving register r (a color) unknown.
func armUnknown(r int) Inst {
	return Inst{Op: OpMov, Dst: regValue(r), A: regValue(liftUnknown + r)}
}

// matchAlloc recognizes alloc: sub x16, x27, x28; lsr x16, x16, #3;
// cmp x16, w; b.hs past the exit 71; add x16, x28, w, lsl #3; the copy of
// x28 to dst (a register or a spill slot); mov x28, x16.
func (l *armLifter) matchAlloc(insts []machineInst, i int) (int, []Inst) {
	if !l.fm.Heap {
		return 0, nil
	}
	m := &armMatch{insts: insts, at: i, ok: true}
	m.word(0xcb000000 | armX28<<16 | armX27<<5 | armX16)
	m.word(0xd343fc00 | armX16<<5 | armX16)
	w := m.masked(0xffe0ffff, 0xeb000000|armX16<<5|armXZR) >> 16 & 31
	ok := -1
	m.branch(0xff00001f, 0x54000002, &ok) // b.hs
	l.halt(m, allocTrapCode)
	if !m.ok || ok != m.offset(m.at) || w == armXZR {
		return 0, nil
	}
	m.word(0x8b000000 | w<<16 | 3<<10 | armX28<<5 | armX16)
	copied := m.masked(0, 0)
	m.word(0xaa000000 | armX16<<16 | armXZR<<5 | armX28)
	if !m.ok {
		return 0, nil
	}
	var dst Value
	switch {
	case copied&0xffffffe0 == 0xaa000000|armX28<<16|armXZR<<5 && copied&31 != armXZR && copied&31 != armX28:
		dst = regValue(int(copied & 31))
	case copied&0xffc003ff == 0xf9000000|armSP<<5|armX28: // str x28, [sp, #off]
		slot := int64(copied>>10&0xfff)*8 - int64(l.fm.SlotBase)
		if slot < 0 || int64(l.fm.SlotBase)+slot >= l.frame {
			return 0, nil
		}
		dst = Value{Kind: StackSlot, ID: int(slot)}
	default:
		return 0, nil
	}
	return m.at - i, []Inst{{Op: OpAlloc, Dst: dst, A: regValue(int(w))}, armUnknown(armX16)}
}

// The exclusive pair of the atomics (64-bit, acquire and release) on [x8].
const (
	armLdaxrX16 = 0xc85ffc00 | armX8<<5 | armX16
	armStlxrW9  = 0xc800fc00 | armX9<<16 | armX8<<5
	armClrex    = 0xd5033f5f
)

// matchExclusive recognizes the exclusive-pair loops of atomic without
// FEAT_LSE, on the word at x8 (whose element address the lifted operation
// takes): fetch-and-add ldaxr x16; add x10, x16, v; stlxr w9, x10;
// cbnz w9 back; compare-and-swap ldaxr x16; cmp x16, x10; b.ne done;
// stlxr w9, x17; cbnz w9 back; done: clrex. x16 is the old value; x9 and
// x10 are unknown afterwards.
func (l *armLifter) matchExclusive(insts []machineInst, i int) (int, []Inst) {
	m := &armMatch{insts: insts, at: i, ok: true}
	m.word(armLdaxrX16)
	if !m.ok {
		return 0, nil
	}
	loop := insts[i].at
	if next := insts[m.at].arm.Enc; next&0xffe0ffff == 0x8b000000|armX16<<5|10 {
		v := m.masked(0xffe0ffff, 0x8b000000|armX16<<5|10) >> 16 & 31
		m.word(armStlxrW9 | 10)
		back := -1
		m.branch(0xff00001f, 0x35000000|armX9, &back)
		if !m.ok || back != loop || v == armXZR {
			return 0, nil
		}
		in := Inst{Op: OpAtomic, Dst: regValue(armX16), Target: atomicAdd, Args: []Value{{}, {}, regValue(int(v))}}
		return m.at - i, []Inst{in, armUnknown(armX9), armUnknown(10)}
	}
	m.word(0xeb000000 | 10<<16 | armX16<<5 | armXZR)
	done := -1
	m.branch(0xff00001f, 0x54000001, &done) // b.ne
	m.word(armStlxrW9 | armX17)
	back := -1
	m.branch(0xff00001f, 0x35000000|armX9, &back)
	if !m.ok || back != loop || done != m.offset(m.at) {
		return 0, nil
	}
	m.word(armClrex)
	if !m.ok {
		return 0, nil
	}
	in := Inst{Op: OpAtomic, Dst: regValue(armX16), Target: atomicCAS, Args: []Value{{}, {}, regValue(10), regValue(armX17)}}
	return m.at - i, []Inst{in, armUnknown(armX9)}
}

// vectorOperands are the operands an OpVector of program reads once its
// parallel copy has staged them, in registers a, b, c and d (the
// destination or a fold's accumulator, the source, the scalar or second
// source, the count) and argBase on (its invariants, Args), and the
// register its result (a reduction's or a fold's) is in, or -1.
func vectorOperands(program string, a, b, c, d, argBase, result int) (Inst, error) {
	kind, steps, err := decodeProgram(program)
	if err != nil {
		return Inst{}, err
	}
	usesC, usesY := kind == "fill", false
	for _, st := range steps {
		usesC = usesC || st.a == "c" || st.b == "c"
		usesY = usesY || st.a == "y" || st.b == "y"
	}
	v := Inst{Op: OpVector, Target: program, D: regValue(d)}
	if reduction(kind) == "" {
		v.A = regValue(a)
	}
	if kind != "fill" {
		v.B = regValue(b)
	}
	if usesC || usesY {
		v.C = regValue(c)
	}
	if reduction(kind) != "" || fold(kind) != "" {
		v.Dst = regValue(result)
	}
	for i := range vectorArgCount(steps) {
		v.Args = append(v.Args, regValue(argBase+i))
	}
	return v, nil
}

// armVectorLoops are the NEON loops of programs (encode_aarch64_isa.go's
// vector after its parallel copy, which the staged operands make empty),
// from lsl x9, x9, #3 on.
func armVectorLoops(programs []string) ([]Inst, [][]uint32) {
	var insts []Inst
	var loops [][]uint32
	for _, program := range programs {
		v, err := vectorOperands(program, 10, 11, 12, armX9, armV0+armVectorArg, armX16)
		if err != nil {
			continue
		}
		e := &armEncoder{labels: map[string]int{}}
		if e.vector(v) != nil {
			continue
		}
		out := make([]byte, 0, 4*len(e.code))
		for _, w := range e.code {
			out = appendWordLE(out, w)
		}
		ok := true
		for _, p := range e.patches {
			ok = ok && patchArm64Word(out, 4*p.at, 4*e.labels[p.target], p.kind) == nil
		}
		if !ok {
			continue
		}
		words := make([]uint32, len(e.code))
		for i := range words {
			words[i] = binary.LittleEndian.Uint32(out[4*i:])
		}
		insts, loops = append(insts, v), append(loops, words)
	}
	return insts, loops
}

// matchVector recognizes the NEON loop of one of the function's vector
// programs, its words exactly the encoder's for the program over the
// staged operands (x10 the destination or accumulator, x11 the source,
// x12 the scalar or second source, x9 the count; a result in x16). It
// lifts as that OpVector; afterwards x9 is 0 and x10–x12 and the vector
// registers are unknown.
func (l *armLifter) matchVector(insts []machineInst, i int) (int, []Inst) {
	if l.vectors == nil {
		l.vectorInsts, l.vectors = armVectorLoops(vectorPrograms(l.fm.Vectors))
	}
	for k, words := range l.vectors {
		m := &armMatch{insts: insts, at: i, ok: true}
		for _, w := range words {
			m.word(w)
		}
		if !m.ok {
			continue
		}
		lifted := []Inst{l.vectorInsts[k], {Op: OpMov, Dst: regValue(armX9), A: immediate(0)}}
		for _, r := range []int{10, 11, 12, armV0, armV0 + 1, armV0 + 2, armV0 + 3, armV0 + 4, armV0 + 5, armV0 + 6, armV0 + 7} {
			lifted = append(lifted, armUnknown(r))
		}
		return m.at - i, lifted
	}
	return 0, nil
}
