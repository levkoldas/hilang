package backend

import (
	"encoding/binary"
	"fmt"
)

// Runtime sequences of RISC-V code with internal control flow, lifted as
// axioms like mclift_runtime.go's x86-64 ones: the allocation (memoryOp's
// OpAlloc) and the compare-and-swap's lr/sc loop (atomic). Each exact
// sequence becomes its MIR operation; registers it leaves behind are
// unknown afterwards.

// riscvMatch matches instruction words from insts[at] on.
type riscvMatch struct {
	insts []machineInst
	at    int
	ok    bool
}

func (m *riscvMatch) word(w uint32) {
	if !m.ok || m.at >= len(m.insts) || m.insts[m.at].builtin != nil || m.insts[m.at].rv.Enc != w {
		m.ok = false
		return
	}
	m.at++
}

// branch matches the conditional branch w (its offset ignored) and
// returns its target.
func (m *riscvMatch) branch(w uint32) int {
	if !m.ok || m.at >= len(m.insts) || m.insts[m.at].builtin != nil || m.insts[m.at].rv.Enc&0x01fff07f != w&0x01fff07f || !m.insts[m.at].hasTo {
		m.ok = false
		return -1
	}
	m.at++
	return m.insts[m.at-1].target
}

// offset is the byte offset of instruction i or of the end of insts.
func (m *riscvMatch) offset(i int) int {
	if i < len(m.insts) {
		return m.insts[i].at
	}
	last := &m.insts[len(m.insts)-1]
	return last.at + last.size
}

// call matches a call (auipc ra + jalr ra) to name.
func (l *riscvLifter) callTo(m *riscvMatch, name string) bool {
	if !m.ok || m.at+1 >= len(m.insts) || !m.insts[m.at].call || m.insts[m.at+1].rv.Enc&0x7f != riscvOpJALR {
		return false
	}
	mi := &m.insts[m.at]
	if ext, ok := externCall(RISCV64, l.fm, mi); ok && ext.Symbol == name || l.byStart[mi.target] != nil && l.byStart[mi.target].Name == name {
		m.at += 2
		return true
	}
	return false
}

// halt matches an exit with status code: a call of hi%flush when the
// module buffers its output, li a0, code, then li a7, exit_group; ecall
// or freestanding code's call of hi_halt.
func (l *riscvLifter) halt(m *riscvMatch, code uint32) {
	l.callTo(m, rtFlush)
	m.word(riscvIType(code, riscvZero, riscvF3ADD, riscvA0, riscvOpOpImm))
	if l.callTo(m, rtHalt) {
		return
	}
	m.word(riscvIType(genericExitGroup, riscvZero, riscvF3ADD, riscvA7, riscvOpOpImm))
	m.word(riscvEcall)
}

// collapseBuiltins returns insts with each runtime sequence from index
// from on replaced by one pseudo-instruction (a copy when any is).
func (l *riscvLifter) collapseBuiltins(insts []machineInst, from int) []machineInst {
	var out []machineInst
	for i := from; i < len(insts); {
		n, b := l.matchAlloc(insts, i)
		if n == 0 {
			n, b = l.matchLRSC(insts, i)
		}
		if n == 0 {
			n, b = l.matchVector(insts, i)
		}
		if n == 0 {
			n, b = l.matchThread(insts, i)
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
		out = append(out, machineInst{at: insts[i].at, size: last.at + last.size - insts[i].at, builtin: b})
		i += n
	}
	if out == nil {
		return insts
	}
	return out
}

// riscvUnknown is an instruction leaving register r unknown.
func riscvUnknown(r int) Inst {
	return Inst{Op: OpMov, Dst: regValue(r), A: regValue(liftUnknown + r)}
}

// riscvLoadsT1 reports whether w is one step of loading t1 with the word
// count (intoReg): a constant step, a move or a reload from the stack.
func riscvLoadsT1(w uint32) bool {
	switch {
	case rvRd(w) != riscvT1:
		return false
	case w&0x7f == riscvOpLUI, w&0x7f == riscvOpOpImm32 && rvF3(w) == riscvF3ADD:
		return true
	case w&0x7f == riscvOpOpImm && (rvF3(w) == riscvF3ADD || rvF3(w) == riscvF3SLL && w>>26 == 0):
		return true
	case w&0x7f == riscvOpLoad && rvF3(w) == riscvF3LD && rvRs1(w) == riscvSP:
		return true
	}
	return false
}

// matchAlloc recognizes the allocation: sub t0, s10, s11; srli t0, t0, 3;
// the word count into t1 (lifted as it is); bgeu t0, t1 past the exit 71;
// t2 = s11 + 8·t1 (mv, then sh3add or slli and add); the copy of s11 to
// dst (a register or a spill slot); mv s11, t2.
func (l *riscvLifter) matchAlloc(insts []machineInst, i int) (int, *builtinInst) {
	if !l.fm.Heap {
		return 0, nil
	}
	m := &riscvMatch{insts: insts, at: i, ok: true}
	m.word(riscvRType(riscvF7SUB, riscvS11, riscvS10, riscvF3ADD, riscvT0, riscvOpOP))
	m.word(riscvIType(3, riscvT0, riscvF3SRL, riscvT0, riscvOpOpImm))
	if !m.ok {
		return 0, nil
	}
	var pre []uint32
	for m.at < len(insts) && insts[m.at].builtin == nil && riscvLoadsT1(insts[m.at].rv.Enc) {
		pre = append(pre, insts[m.at].rv.Enc)
		m.at++
	}
	ok := m.branch(riscvBType(0, riscvT1, riscvT0, riscvF3BGEU, riscvOpBranch))
	l.halt(m, allocTrapCode)
	if !m.ok || ok != m.offset(m.at) {
		return 0, nil
	}
	m.word(riscvIType(0, riscvT1, riscvF3ADD, riscvT2, riscvOpOpImm))
	if m.ok && m.at < len(insts) && insts[m.at].rv.Enc == riscvRType(riscvF7Zba, riscvS11, riscvT2, riscvF3Sh3Add, riscvT2, riscvOpOP) {
		m.at++
	} else {
		m.word(riscvIType(3, riscvT2, riscvF3SLL, riscvT2, riscvOpOpImm))
		m.word(riscvRType(0, riscvT2, riscvS11, riscvF3ADD, riscvT2, riscvOpOP))
	}
	if !m.ok || m.at >= len(insts) || insts[m.at].builtin != nil {
		return 0, nil
	}
	copied := insts[m.at].rv.Enc
	m.at++
	m.word(riscvIType(0, riscvT2, riscvF3ADD, riscvS11, riscvOpOpImm))
	if !m.ok {
		return 0, nil
	}
	var dst Value
	switch {
	case copied&0xfffff07f == riscvIType(0, riscvS11, riscvF3ADD, 0, riscvOpOpImm) && rvRd(copied) != riscvZero:
		dst = regValue(rvRd(copied))
	case copied&0x01fff07f == riscvSType(0, riscvS11, riscvSP, riscvF3SD, riscvOpStore):
		slot := rvImmS(copied) - int64(l.fm.SlotBase)
		if slot < 0 || slot%8 != 0 || int64(l.fm.SlotBase)+slot >= l.frame {
			return 0, nil
		}
		dst = Value{Kind: StackSlot, ID: int(slot)}
	default:
		return 0, nil
	}
	return m.at - i, &builtinInst{words: pre, insts: []Inst{{Op: OpAlloc, Dst: dst, A: regValue(riscvT1)},
		riscvUnknown(riscvT0), riscvUnknown(riscvT2)}}
}

// matchLRSC recognizes the compare-and-swap loop on the word at t0 (whose
// element address the lifted operation takes): lr.d.aqrl t1, (t0);
// bne t1, t2, done; sc.d.rl t3, t4, (t0); bnez t3 back. t1 is the old
// value; t3 is unknown afterwards.
func (l *riscvLifter) matchLRSC(insts []machineInst, i int) (int, *builtinInst) {
	m := &riscvMatch{insts: insts, at: i, ok: true}
	m.word(riscvRType(0x02<<2|riscvAqRl, 0, riscvT0, riscvF3D, riscvT1, riscvAMO))
	done := m.branch(riscvBType(0, riscvT2, riscvT1, riscvF3BNE, riscvOpBranch))
	m.word(riscvRType(0x03<<2|1, riscvT4, riscvT0, riscvF3D, riscvT3, riscvAMO))
	back := m.branch(riscvBType(0, riscvZero, riscvT3, riscvF3BNE, riscvOpBranch))
	if !m.ok || back != insts[i].at || done != m.offset(m.at) {
		return 0, nil
	}
	in := Inst{Op: OpAtomic, Dst: regValue(riscvT1), Target: atomicCAS, Args: []Value{{}, {}, regValue(riscvT2), regValue(riscvT4)}}
	return m.at - i, &builtinInst{insts: []Inst{in, riscvUnknown(riscvT3)}}
}

// builtin lifts a collapsed runtime sequence: its words as ordinary
// instructions, then its operations; an atomic's word is the element
// address in t0.
func (l *riscvLifter) builtin(b *builtinInst) error {
	for _, w := range b.words {
		if err := l.inst(w); err != nil {
			return err
		}
	}
	for _, in := range b.insts {
		if in.Op == OpAtomic {
			addr, ok := l.addr[riscvT0]
			if !ok {
				return fmt.Errorf("atomic without an element address in t0")
			}
			in.Args = append([]Value{addr[0], addr[1]}, in.Args[2:]...)
		}
		for _, v := range [...]*Value{&in.A, &in.B, &in.C, &in.D} {
			if v.Kind == VReg {
				*v = l.reg(v.ID)
			}
		}
		for j, v := range in.Args {
			if v.Kind == VReg {
				in.Args[j] = l.reg(v.ID)
			}
		}
		if in.Dst.Kind != VReg {
			l.emit(in)
		} else {
			l.define(in.Dst.ID, in)
		}
		if in.Op == OpSpawn || in.Op == OpJoin {
			// The system calls clobber every caller-saved register.
			for _, r := range callClobbers(RISCV64) {
				l.forget(r)
			}
		}
	}
	return nil
}

// The fences of the atomics (pred, succ: i o r w = 8 4 2 1).
const (
	riscvFenceRWRW = 3<<24 | 3<<20 | riscvOpFence
	riscvFenceRRW  = 2<<24 | 3<<20 | riscvOpFence
	riscvFenceRWW  = 3<<24 | 1<<20 | riscvOpFence
)

// rvWritesRd reports whether w writes its rd field: the integer
// register-register and immediate operations, lui and loads.
func rvWritesRd(w uint32) bool {
	switch w & 0x7f {
	case riscvOpOP, riscvOpOpImm, riscvOpOpImm32, riscvOpLUI, riscvOpLoad:
		return true
	}
	return false
}

// atomic lifts an atomic of kind on the word at t0 with operands extra,
// written to rd unless it is x0.
func (l *riscvLifter) atomic(rd int, kind string, extra ...Value) error {
	addr, ok := l.addr[riscvT0]
	if !ok {
		return fmt.Errorf("atomic without an element address in t0")
	}
	in := Inst{Op: OpAtomic, Target: kind, Args: append([]Value{addr[0], addr[1]}, extra...)}
	if rd == riscvZero {
		l.emit(in)
		return nil
	}
	l.define(rd, in)
	return nil
}

// matchVector recognizes the RVV loop of one of the function's vector
// programs, its words exactly the encoder's (rvvVector) for the program
// over the staged operands (t5 the destination or a fold's accumulator,
// t3 the source, t4 the scalar or second source, t6 the count; a result
// in t0). It lifts as that OpVector; afterwards t6 is 0 and t1 and t3–t5
// are unknown, as is t0 without a result.
func (l *riscvLifter) matchVector(insts []machineInst, i int) (int, *builtinInst) {
	if l.vectors == nil {
		for _, program := range vectorPrograms(l.fm.Vectors) {
			v, err := vectorOperands(program, riscvT5, riscvT3, riscvT4, riscvT6, riscvF0, riscvT0)
			if err != nil {
				continue
			}
			e := &riscvEncoder{labels: map[string]int{}}
			if e.rvvVector(v) != nil {
				continue
			}
			words := make([]uint32, len(e.code)/4)
			for j := range words {
				words[j] = binary.LittleEndian.Uint32(e.code[4*j:])
			}
			l.vectorInsts, l.vectors = append(l.vectorInsts, v), append(l.vectors, words)
		}
	}
	for k, words := range l.vectors {
		m := &riscvMatch{insts: insts, at: i, ok: true}
		for _, w := range words {
			m.word(w)
		}
		if !m.ok {
			continue
		}
		v := l.vectorInsts[k]
		lifted := []Inst{v, {Op: OpMov, Dst: regValue(riscvT6), A: immediate(0)}}
		for _, r := range []int{riscvT1, riscvT3, riscvT4, riscvT5} {
			lifted = append(lifted, riscvUnknown(r))
		}
		if v.Dst.Kind == NoValue {
			lifted = append(lifted, riscvUnknown(riscvT0))
		}
		return m.at - i, &builtinInst{insts: lifted}
	}
	return 0, nil
}
