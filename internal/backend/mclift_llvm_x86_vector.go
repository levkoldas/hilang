package backend

import (
	"fmt"

	"golang.org/x/arch/x86/x86asm"
)

// The vector instructions of llc's x86-64 code, lifted lane by lane: a
// vector register is four 64-bit lanes (laneLoc; XMM n's lane 0 is the
// location of its scalar binary64), each a location the abstract state
// tracks like a general-purpose register, and an instruction computes
// each lane of its destination with the scalar MIR operations of that
// lane. A 16- or 32-byte access is the 8-byte accesses of its lanes in
// order. The legacy SSE encodings write the low 128 bits and keep the
// upper lanes; the VEX encodings (vex.go) zero the lanes above the
// operation's width.

// laneLoc is the location of lane j of vector register x.
func laneLoc(x, j int) int {
	if j == 0 {
		return llcXMM0 + x
	}
	return llcLane1 + 16*(j-1) + x
}

// vecArg is an operand of a vector instruction: vector register reg
// (0–15), a general-purpose register gpr (with its size), a memory
// operand, or an immediate.
type vecArg struct {
	kind uint8 // vecNone, vecReg, vecGPR, vecMem
	reg  int
	gpr  x86asm.Arg
	mem  x86asm.Mem
}

const (
	vecNone = iota
	vecReg
	vecGPR
	vecMem
)

// vecInst is a vector instruction in a form both encodings decode to:
// dst = op(a, b) over width lanes (2: 128 bits, 4: 256), imm its
// immediate; vex: the lanes of dst from width up are zeroed, else kept.
type vecInst struct {
	op    string
	width int
	dst   vecArg
	a, b  vecArg
	imm   uint8
	vex   bool
}

func vreg(a x86asm.Arg) (vecArg, bool) {
	r, ok := a.(x86asm.Reg)
	if ok && r >= x86asm.X0 && r <= x86asm.X15 {
		return vecArg{kind: vecReg, reg: int(r - x86asm.X0)}, true
	}
	if ok && r >= x86asm.Y0 && r <= x86asm.Y15 {
		return vecArg{kind: vecReg, reg: int(r - x86asm.Y0)}, true
	}
	return vecArg{}, false
}

// vecOperand classifies an operand: a vector register, memory, or a
// general-purpose register.
func vecOperand(a x86asm.Arg) (vecArg, bool) {
	if v, ok := vreg(a); ok {
		return v, true
	}
	switch a := a.(type) {
	case x86asm.Mem:
		return vecArg{kind: vecMem, mem: a}, true
	case x86asm.Reg:
		if _, _, ok := gpr(a); ok {
			return vecArg{kind: vecGPR, gpr: a}, true
		}
	}
	return vecArg{}, false
}

// sseVectorOps maps the legacy SSE instructions lifted lane by lane to
// their operation: dst = op(dst, src).
var sseVectorOps = map[x86asm.Op]string{
	x86asm.PADDQ: "add", x86asm.PSUBQ: "sub", x86asm.PAND: "and", x86asm.ANDPD: "and", x86asm.ANDPS: "and",
	x86asm.POR: "or", x86asm.ORPD: "or", x86asm.ORPS: "or", x86asm.PXOR: "xor", x86asm.XORPD: "xor", x86asm.XORPS: "xor",
	x86asm.PANDN: "andn", x86asm.ANDNPD: "andn", x86asm.ANDNPS: "andn", x86asm.PMULUDQ: "mulu",
	x86asm.ADDPD: "fadd", x86asm.SUBPD: "fsub", x86asm.MULPD: "fmul", x86asm.DIVPD: "fdiv",
	x86asm.PUNPCKLQDQ: "unpcklo", x86asm.UNPCKLPD: "unpcklo", x86asm.PUNPCKHQDQ: "unpckhi", x86asm.UNPCKHPD: "unpckhi",
	x86asm.MOVLHPS: "unpcklo", x86asm.MOVHLPS: "movhl", x86asm.SHUFPD: "shufpd",
	x86asm.PCMPEQD: "cmpeq", x86asm.PCMPEQQ: "cmpeq",
}

// sseVector decodes a legacy SSE instruction the vector lifter reads; ok
// is false for any other instruction.
func sseVector(mi *llcInst) (vecInst, bool, error) {
	in := &mi.x
	args := in.Args[:]
	n := 0
	for n < len(args) && args[n] != nil {
		n++
	}
	imm := func(k int) (uint8, bool) {
		if k >= n {
			return 0, false
		}
		v, ok := args[k].(x86asm.Imm)
		return uint8(v), ok
	}
	op, lanewise := sseVectorOps[in.Op]
	switch {
	case lanewise:
		dst, ok1 := vreg(args[0])
		src, ok2 := vecOperand(args[1])
		if !ok1 || !ok2 || src.kind == vecGPR {
			return vecInst{}, true, fmt.Errorf("operands of %v", in.Op)
		}
		v := vecInst{op: op, width: 2, dst: dst, a: dst, b: src}
		if op == "shufpd" {
			if v.imm, ok1 = imm(2); !ok1 {
				return vecInst{}, true, fmt.Errorf("shufpd without immediate")
			}
		}
		return v, true, nil
	}
	switch in.Op {
	case x86asm.MOVUPS, x86asm.MOVUPD, x86asm.MOVAPS, x86asm.MOVAPD, x86asm.MOVDQU, x86asm.MOVDQA:
		dst, ok1 := vecOperand(args[0])
		src, ok2 := vecOperand(args[1])
		if !ok1 || !ok2 || dst.kind == vecGPR || src.kind == vecGPR {
			return vecInst{}, true, fmt.Errorf("operands of %v", in.Op)
		}
		return vecInst{op: "mov", width: 2, dst: dst, a: src}, true, nil
	case x86asm.MOVQ, x86asm.MOVSD_XMM, x86asm.MOVD:
		dst, ok1 := vecOperand(args[0])
		src, ok2 := vecOperand(args[1])
		if !ok1 || !ok2 {
			return vecInst{}, true, fmt.Errorf("operands of %v", in.Op)
		}
		if in.Op == x86asm.MOVD && operandSize(mi, args[0]) != 64 && operandSize(mi, args[1]) != 64 {
			return vecInst{}, true, fmt.Errorf("32-bit movd")
		}
		if in.Op == x86asm.MOVSD_XMM && dst.kind == vecReg && src.kind == vecReg {
			return vecInst{op: "movsd", width: 2, dst: dst, a: dst, b: src}, true, nil // the low lane only
		}
		return vecInst{op: "movq", width: 2, dst: dst, a: src}, true, nil
	case x86asm.PSHUFD:
		dst, ok1 := vreg(args[0])
		src, ok2 := vecOperand(args[1])
		i, ok3 := imm(2)
		if !ok1 || !ok2 || !ok3 || src.kind == vecGPR {
			return vecInst{}, true, fmt.Errorf("operands of pshufd")
		}
		return vecInst{op: "pshufd", width: 2, dst: dst, a: src, imm: i}, true, nil
	case x86asm.PSLLQ, x86asm.PSRLQ, x86asm.PSLLDQ, x86asm.PSRLDQ:
		dst, ok1 := vreg(args[0])
		i, ok2 := imm(1)
		if !ok1 || !ok2 {
			return vecInst{}, true, fmt.Errorf("%v by a register", in.Op)
		}
		op := map[x86asm.Op]string{x86asm.PSLLQ: "shl", x86asm.PSRLQ: "lshr", x86asm.PSLLDQ: "bshl", x86asm.PSRLDQ: "bshr"}[in.Op]
		return vecInst{op: op, width: 2, dst: dst, a: dst, imm: i}, true, nil
	case x86asm.SQRTPD:
		dst, ok1 := vreg(args[0])
		src, ok2 := vecOperand(args[1])
		if !ok1 || !ok2 || src.kind == vecGPR {
			return vecInst{}, true, fmt.Errorf("operands of sqrtpd")
		}
		return vecInst{op: "fsqrt", width: 2, dst: dst, a: src}, true, nil
	}
	return vecInst{}, false, nil
}

// laneRef is one lane of an operand as read: its value and what is
// known of it (a lane holding no lifted value may only be copied).
type laneRef struct {
	v    Value
	info llcVal
}

// readLanes reads lanes [0, n) of a: a vector register's lanes, a
// general-purpose register (lane 0, the others 0), or memory, whose
// lane j is the word at its address + 8j.
func (l *llcX86) readLanes(st *llcState, mi *llcInst, a vecArg, n int) ([]laneRef, error) {
	out := make([]laneRef, n)
	switch a.kind {
	case vecReg:
		for j := range out {
			loc := laneLoc(a.reg, j)
			out[j] = laneRef{regValue(loc), st.regs[loc]}
			if info := st.regs[loc]; info.word() && info.known {
				out[j].v = immediate(info.c)
			}
		}
		return out, nil
	case vecGPR:
		v, info, err := l.read(st, mi, a.gpr, 64)
		if err != nil {
			return nil, err
		}
		out[0] = laneRef{v, info}
		for j := 1; j < n; j++ {
			out[j] = laneRef{immediate(0), llcConst(0)}
		}
		return out, nil
	case vecMem:
		m, err := l.mem(st, mi, a.mem)
		if err != nil {
			return nil, err
		}
		for j := range out {
			lm := m
			lm.off += int64(8 * j)
			lm.disp += int64(8 * j)
			lm.global += uint64(8 * j)
			if m.stack {
				// A stack lane is copied as the slot holds it: a lane of
				// a register spilled whole may hold no lifted value.
				if m.off%8 != 0 {
					return nil, fmt.Errorf("vector stack access at %d", m.off)
				}
				info := st.slots[lm.off]
				out[j] = laneRef{l.slotValue(lm.off), info}
				continue
			}
			v, info, err := l.load(st, lm, 8)
			if err != nil {
				return nil, err
			}
			out[j] = laneRef{v, info}
		}
		return out, nil
	}
	return nil, fmt.Errorf("vector operand")
}

// writeLanes writes lanes to dst: a vector register's lanes [0,
// len(lanes)) (zeroFrom ≥ 0: the lanes from zeroFrom up become 0), a
// general-purpose register (lane 0), or memory, lane by lane in order.
func (l *llcX86) writeLanes(st *llcState, mi *llcInst, dst vecArg, lanes []laneRef, zeroFrom int) error {
	switch dst.kind {
	case vecReg:
		// Every lane is read before any is written.
		for j, r := range lanes {
			loc := laneLoc(dst.reg, j)
			if r.info.kind == llcDef {
				l.set(st, loc, r.v, r.info)
			} else {
				st.regs[loc] = r.info
			}
		}
		if zeroFrom >= 0 {
			for j := zeroFrom; j < 4; j++ {
				l.set(st, laneLoc(dst.reg, j), immediate(0), llcConst(0))
			}
		}
		return nil
	case vecGPR:
		if !lanes[0].info.word() {
			return fmt.Errorf("lane 0 holds no lifted value")
		}
		r, size, _ := gpr(dst.gpr)
		if size != 64 {
			return fmt.Errorf("%d-bit move from a vector register", size)
		}
		l.set(st, r, lanes[0].v, lanes[0].info)
		return nil
	case vecMem:
		m, err := l.mem(st, mi, dst.mem)
		if err != nil {
			return err
		}
		for j, r := range lanes {
			lm := m
			lm.off += int64(8 * j)
			lm.disp += int64(8 * j)
			lm.global += uint64(8 * j)
			if m.stack && r.info.kind != llcDef {
				// A lane holding no lifted value spilled: the slot holds
				// none either.
				if m.off%8 != 0 || lm.off > l.pops || lm.off < st.sp-128 {
					return fmt.Errorf("vector stack store at %d", lm.off)
				}
				delete(st.slots, lm.off)
				clearStackBytes(st, lm.off)
				continue
			}
			if err := l.store(st, lm, 8, r.v, r.info); err != nil {
				return err
			}
		}
		return nil
	}
	return fmt.Errorf("vector destination")
}

// vector lifts one vector instruction.
func (l *llcX86) vector(st *llcState, mi *llcInst, v vecInst) error {
	zero := -1
	if v.vex {
		zero = v.width
	}
	lanes := func(a vecArg) ([]laneRef, error) { return l.readLanes(st, mi, a, v.width) }
	defined := func(rs ...[]laneRef) error {
		for _, r := range rs {
			for j := range r {
				if !r[j].info.word() {
					return fmt.Errorf("lane %d holds no lifted value", j)
				}
			}
		}
		return nil
	}
	word := func(r Value) laneRef { return laneRef{r, llcAny} }
	switch v.op {
	case "mov":
		src, err := lanes(v.a)
		if err != nil {
			return err
		}
		return l.writeLanes(st, mi, v.dst, src, zero)
	case "movq":
		// A 64-bit move: into a vector register lane 0 and lane 1 0 (the
		// lanes above too under VEX); out of one its lane 0.
		src, err := l.readLanes(st, mi, v.a, 1)
		if err != nil {
			return err
		}
		if v.dst.kind != vecReg {
			return l.writeLanes(st, mi, v.dst, src, -1)
		}
		if v.vex {
			return l.writeLanes(st, mi, v.dst, src, 1)
		}
		// The legacy encoding zeroes bits 127:64 and keeps the upper half.
		return l.writeLanes(st, mi, v.dst, []laneRef{src[0], {immediate(0), llcConst(0)}}, -1)
	case "movsd":
		// SSE movsd between registers: lane 0 only (vmovsd, vex.go:
		// lane 1 from the first source, the upper lanes zeroed).
		src, err := l.readLanes(st, mi, v.b, 1)
		if err != nil {
			return err
		}
		out := src
		if v.vex {
			hi, err := l.readLanes(st, mi, v.a, 2)
			if err != nil {
				return err
			}
			out = []laneRef{src[0], hi[1]}
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "cmpeq":
		// pcmpeqd x, x: every bit set (the only form llc emits, for an
		// and-reduction's identity).
		if v.a != v.b {
			return fmt.Errorf("pcmpeq of two operands")
		}
		out := make([]laneRef, v.width)
		for j := range out {
			out[j] = laneRef{immediate(^uint64(0)), llcConst(^uint64(0))}
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "pshufd":
		// Dword k of the result is dword imm[2k+1:2k] of the source;
		// only selections of whole 64-bit lanes lift.
		src, err := lanes(v.a)
		if err != nil {
			return err
		}
		out := make([]laneRef, v.width)
		for j := range out {
			lo, hi := int(v.imm>>(4*(j%2))&3), int(v.imm>>(4*(j%2)+2)&3)
			if lo%2 != 0 || hi != lo+1 {
				return fmt.Errorf("pshufd $%#x", v.imm)
			}
			out[j] = src[j/2*2+lo/2]
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "shl", "lshr":
		src, err := lanes(v.a)
		if err != nil {
			return err
		}
		if err := defined(src); err != nil {
			return err
		}
		out := make([]laneRef, v.width)
		for j := range out {
			switch {
			case v.imm >= 64:
				out[j] = laneRef{immediate(0), llcConst(0)}
			case v.imm == 0:
				out[j] = src[j]
			case v.op == "shl":
				out[j] = word(l.op(OpShl, src[j].v, immediate(uint64(v.imm))))
			default:
				out[j] = laneRef{l.lshr(src[j].v, uint64(v.imm)), llcWord(int(v.imm))}
			}
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "bshl", "bshr":
		// Byte shifts of each 128-bit half by whole lanes.
		if v.imm != 8 {
			return fmt.Errorf("byte shift by %d", v.imm)
		}
		src, err := lanes(v.a)
		if err != nil {
			return err
		}
		out := make([]laneRef, v.width)
		for j := range out {
			from := j - 1
			if v.op == "bshr" {
				from = j + 1
			}
			if from/2 == j/2 && from >= 0 {
				out[j] = src[from]
			} else {
				out[j] = laneRef{immediate(0), llcConst(0)}
			}
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "fsqrt":
		src, err := lanes(v.a)
		if err != nil {
			return err
		}
		if err := defined(src); err != nil {
			return err
		}
		out := make([]laneRef, v.width)
		for j := range out {
			t := l.newTemp()
			l.emit(Inst{Op: OpFSqrt, Dst: t, A: src[j].v})
			out[j] = word(t)
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "extract128":
		// vextracti128: the half imm of the 256-bit source.
		src, err := l.readLanes(st, mi, v.a, 4)
		if err != nil {
			return err
		}
		h := 2 * int(v.imm&1)
		dz := -1
		if v.dst.kind == vecReg {
			dz = 2
		}
		return l.writeLanes(st, mi, v.dst, src[h:h+2], dz)
	case "insert128":
		a, err := l.readLanes(st, mi, v.a, 4)
		if err != nil {
			return err
		}
		b, err := l.readLanes(st, mi, v.b, 2)
		if err != nil {
			return err
		}
		h := 2 * int(v.imm&1)
		a[h], a[h+1] = b[0], b[1]
		return l.writeLanes(st, mi, v.dst, a, zero)
	case "perm":
		// vpermq: lane j is the source's lane imm[2j+1:2j].
		src, err := l.readLanes(st, mi, v.a, 4)
		if err != nil {
			return err
		}
		out := make([]laneRef, 4)
		for j := range out {
			out[j] = src[v.imm>>(2*j)&3]
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "perm2":
		// vperm2i128: half k is the half imm[4k+1:4k] of a:b, or 0 when
		// imm bit 4k+3 is set.
		a, err := l.readLanes(st, mi, v.a, 4)
		if err != nil {
			return err
		}
		b, err := l.readLanes(st, mi, v.b, 4)
		if err != nil {
			return err
		}
		both := append(a, b...)
		out := make([]laneRef, 4)
		for k := range 2 {
			sel := v.imm >> (4 * k)
			for j := range 2 {
				if sel&8 != 0 {
					out[2*k+j] = laneRef{immediate(0), llcConst(0)}
				} else {
					out[2*k+j] = both[2*int(sel&3)+j]
				}
			}
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	case "extract":
		// vpextrq: lane imm of the source.
		src, err := l.readLanes(st, mi, v.a, 2)
		if err != nil {
			return err
		}
		return l.writeLanes(st, mi, v.dst, src[v.imm&1:v.imm&1+1], -1)
	case "insert":
		// vpinsrq: a with lane imm replaced by the word b.
		a, err := l.readLanes(st, mi, v.a, 2)
		if err != nil {
			return err
		}
		b, err := l.readLanes(st, mi, v.b, 1)
		if err != nil {
			return err
		}
		a[v.imm&1] = b[0]
		return l.writeLanes(st, mi, v.dst, a, 2)
	case "bcast128":
		src, err := l.readLanes(st, mi, v.a, 2)
		if err != nil {
			return err
		}
		return l.writeLanes(st, mi, v.dst, []laneRef{src[0], src[1], src[0], src[1]}, zero)
	case "bcast":
		src, err := l.readLanes(st, mi, v.a, 1)
		if err != nil {
			return err
		}
		out := make([]laneRef, v.width)
		for j := range out {
			out[j] = src[0]
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	}
	a, err := lanes(v.a)
	if err != nil {
		return err
	}
	b, err := lanes(v.b)
	if err != nil {
		return err
	}
	out := make([]laneRef, v.width)
	// Lane selections within each 128-bit half.
	switch v.op {
	case "unpcklo", "unpckhi", "movhl", "shufpd":
		for j := range out {
			h := j / 2 * 2
			switch v.op {
			case "unpcklo":
				out[j] = [2]laneRef{a[h], b[h]}[j%2]
			case "unpckhi":
				out[j] = [2]laneRef{a[h+1], b[h+1]}[j%2]
			case "movhl":
				out[j] = [2]laneRef{b[h+1], a[h+1]}[j%2]
			case "shufpd":
				sel := int(v.imm >> j & 1)
				out[j] = [2]laneRef{a[h+sel], b[h+sel]}[j%2]
			}
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	}
	if v.op == "xor" && v.a == v.b {
		// The zero idiom: the register's lanes need hold no value.
		for j := range out {
			out[j] = laneRef{immediate(0), llcConst(0)}
		}
		return l.writeLanes(st, mi, v.dst, out, zero)
	}
	if err := defined(a, b); err != nil {
		return err
	}
	const lo32 = 1<<32 - 1
	for j := range out {
		x, y := a[j].v, b[j].v
		switch v.op {
		case "add", "sub", "and", "or", "xor":
			op := map[string]Opcode{"add": OpAdd, "sub": OpSub, "and": OpAnd, "or": OpOr, "xor": OpXor}[v.op]
			out[j] = word(l.op(op, x, y))
		case "andn":
			out[j] = word(l.op(OpAnd, l.op(OpXor, x, immediate(^uint64(0))), y))
		case "mulu":
			// pmuludq: the product of the low 32 bits of the lanes.
			out[j] = word(l.op(OpMul, l.op(OpAnd, x, immediate(lo32)), l.op(OpAnd, y, immediate(lo32))))
		case "fadd", "fsub", "fmul", "fdiv":
			op := map[string]Opcode{"fadd": OpFAdd, "fsub": OpFSub, "fmul": OpFMul, "fdiv": OpFDiv}[v.op]
			out[j] = word(l.op(op, x, y))
		default:
			return fmt.Errorf("vector operation %s", v.op)
		}
	}
	return l.writeLanes(st, mi, v.dst, out, zero)
}

// liftVEX lifts a VEX-encoded instruction: the vector instructions
// (vecInst, three-operand: dst = op(vvvv, r/m), the lanes above the
// operation's width zeroed) and the scalar binary64 ones llc emits.
func (l *llcX86) liftVEX(st *llcState, mi *llcInst) error {
	v := mi.vex
	if handled, err := l.vexGPR(st, mi); handled {
		return err
	}
	width := 2
	if v.l {
		width = 4
	}
	r := vecArg{kind: vecReg, reg: v.reg}
	vv := vecArg{kind: vecReg, reg: v.vvvv}
	rm := vecArg{kind: vecMem, mem: v.mem}
	if v.rmReg >= 0 {
		rm = vecArg{kind: vecReg, reg: v.rmReg}
	}
	// rmGPR is the r/m operand as a 64-bit general-purpose register.
	rmGPR := func() vecArg {
		if v.rmReg >= 0 {
			return vecArg{kind: vecGPR, gpr: x86asm.RAX + x86asm.Reg(v.rmReg)}
		}
		return rm
	}
	in := vecInst{width: width, vex: true, imm: v.imm}
	three := func(op string) error {
		in.op, in.dst, in.a, in.b = op, r, vv, rm
		return l.vector(st, mi, in)
	}
	two := func(op string, dst, a vecArg) error {
		in.op, in.dst, in.a = op, dst, a
		return l.vector(st, mi, in)
	}
	type key struct{ m, pp, op byte }
	k := key{v.m, v.pp, v.op}
	switch {
	// Moves.
	case k == key{1, 0, 0x10} || k == key{1, 1, 0x10} || k == key{1, 0, 0x28} || k == key{1, 1, 0x28} ||
		k == key{1, 1, 0x6f} || k == key{1, 2, 0x6f}:
		return two("mov", r, rm)
	case k == key{1, 0, 0x11} || k == key{1, 1, 0x11} || k == key{1, 0, 0x29} || k == key{1, 1, 0x29} ||
		k == key{1, 1, 0x7f} || k == key{1, 2, 0x7f}:
		return two("mov", rm, r)
	case k == key{1, 3, 0x10}:
		if v.rmReg < 0 {
			return two("movq", r, rm) // vmovsd xmm, m64
		}
		return three("movsd")
	case k == key{1, 3, 0x11}:
		if v.rmReg < 0 {
			return two("movq", rm, r)
		}
		in.op, in.dst, in.a, in.b = "movsd", rm, vv, r
		return l.vector(st, mi, in)
	case k == key{1, 2, 0x10} && v.rmReg < 0:
		// vmovss xmm, m32: lane 0 the 32 bits zero-extended, the other
		// lanes 0.
		m, err := l.mem(st, mi, v.mem)
		if err != nil {
			return err
		}
		x, info, err := l.load(st, m, 4)
		if err != nil {
			return err
		}
		return l.writeLanes(st, mi, r, []laneRef{{x, info}}, 1)
	case k == key{1, 1, 0x6e} && v.w:
		return two("movq", r, rmGPR())
	case k == key{1, 1, 0x7e} && v.w:
		return two("movq", rmGPR(), r)
	case k == key{1, 2, 0x7e}:
		return two("movq", r, rm)
	case k == key{1, 1, 0xd6}:
		return two("movq", rm, r)
	// Lane-wise operations.
	case k == key{1, 1, 0xd4}:
		return three("add")
	case k == key{1, 1, 0xfb}:
		return three("sub")
	case k == key{1, 1, 0xdb} || k == key{1, 0, 0x54} || k == key{1, 1, 0x54}:
		return three("and")
	case k == key{1, 1, 0xdf} || k == key{1, 0, 0x55} || k == key{1, 1, 0x55}:
		return three("andn")
	case k == key{1, 1, 0xeb} || k == key{1, 0, 0x56} || k == key{1, 1, 0x56}:
		return three("or")
	case k == key{1, 1, 0xef} || k == key{1, 0, 0x57} || k == key{1, 1, 0x57}:
		return three("xor")
	case k == key{1, 1, 0xf4}:
		return three("mulu")
	case k == key{1, 1, 0x76} || k == key{2, 1, 0x29}:
		return three("cmpeq")
	case k == key{1, 1, 0x58}:
		return three("fadd")
	case k == key{1, 1, 0x5c}:
		return three("fsub")
	case k == key{1, 1, 0x59}:
		return three("fmul")
	case k == key{1, 1, 0x5e}:
		return three("fdiv")
	case k == key{1, 1, 0x51}:
		return two("fsqrt", r, rm)
	// Lane selections.
	case k == key{1, 1, 0x6c} || k == key{1, 1, 0x14}:
		return three("unpcklo")
	case k == key{1, 1, 0x6d} || k == key{1, 1, 0x15}:
		return three("unpckhi")
	case k == key{1, 0, 0x12} && v.rmReg >= 0:
		return three("movhl")
	case k == key{1, 0, 0x16} && v.rmReg >= 0:
		return three("unpcklo")
	case k == key{1, 1, 0xc6}:
		return three("shufpd")
	case k == key{1, 1, 0x70}:
		return two("pshufd", r, rm)
	case k == key{1, 1, 0x73} && v.rmReg >= 0:
		op, ok := map[int]string{2: "lshr", 6: "shl", 3: "bshr", 7: "bshl"}[v.ext]
		if !ok {
			break
		}
		return two(op, vv, rm)
	case (k == key{2, 1, 0x59} || k == key{2, 1, 0x19}) && !v.w:
		return two("bcast", r, rm)
	case (k == key{2, 1, 0x1a} || k == key{2, 1, 0x5a}) && v.l && !v.w && v.rmReg < 0:
		// vbroadcast[fi]128: the 128 bits at m into both halves.
		return two("bcast128", r, rm)
	case (k == key{3, 1, 0x39} || k == key{3, 1, 0x19}) && v.l && !v.w:
		// vextract[if]128: the source is the 256-bit register.
		in.width = 4
		in.op, in.dst, in.a = "extract128", rm, r
		return l.vector(st, mi, in)
	case (k == key{3, 1, 0x38} || k == key{3, 1, 0x18}) && v.l && !v.w:
		return three("insert128")
	case (k == key{3, 1, 0x00} || k == key{3, 1, 0x01}) && v.l && v.w:
		return two("perm", r, rm)
	case (k == key{3, 1, 0x46} || k == key{3, 1, 0x06}) && v.l && !v.w:
		return three("perm2")
	case k == key{3, 1, 0x16} && v.w:
		in.op, in.dst, in.a = "extract", rmGPR(), r
		return l.vector(st, mi, in)
	case k == key{3, 1, 0x22} && v.w:
		in.op, in.dst, in.a, in.b = "insert", r, vv, rmGPR()
		return l.vector(st, mi, in)
	case k == key{1, 0, 0x77} && !v.l:
		// vzeroupper: the upper lanes of every register become 0.
		for x := range 16 {
			for j := 2; j < 4; j++ {
				l.set(st, laneLoc(x, j), immediate(0), llcConst(0))
			}
		}
		return nil
	// Scalar binary64: lane 0 computed, lane 1 from vvvv, the rest 0.
	case k == key{1, 3, 0x58} || k == key{1, 3, 0x5c} || k == key{1, 3, 0x59} || k == key{1, 3, 0x5e} || k == key{1, 3, 0x51}:
		op := map[byte]string{0x58: "fadd", 0x5c: "fsub", 0x59: "fmul", 0x5e: "fdiv", 0x51: "fsqrt"}[v.op]
		in.width = 2
		return l.scalarSD(st, mi, op, r, vv, rm)
	case k == key{1, 3, 0x2a} && v.w:
		in.width = 2
		return l.scalarSD(st, mi, "itof", r, vv, rmGPR())
	case (k == key{1, 1, 0x2e} || k == key{1, 1, 0x2f}) && !v.l:
		a, err := l.readLanes(st, mi, r, 1)
		if err != nil {
			return err
		}
		b, err := l.readLanes(st, mi, rm, 1)
		if err != nil {
			return err
		}
		if !a[0].info.word() || !b[0].info.word() {
			return fmt.Errorf("vucomisd of no lifted value")
		}
		l.setFlags(st, flagsUcomi, 64, a[0].v, b[0].v, llcAny, llcAny)
		return nil
	case k == key{1, 3, 0x2c} && v.w:
		x, err := l.readLanes(st, mi, rm, 1)
		if err != nil {
			return err
		}
		if !x[0].info.word() {
			return fmt.Errorf("vcvttsd2si of no lifted value")
		}
		l.set(st, v.reg, l.truncateToInt(x[0].v), llcAny)
		return nil
	}
	return fmt.Errorf("VEX instruction map %d pp %d opcode %#x", v.m, v.pp, v.op)
}

// scalarSD lifts a VEX scalar binary64 operation: dst lane 0 is op of
// lane 0 of a (fsqrt and itof: of b alone, itof converting the signed
// integer b) and lane 0 of b, lane 1 is a's, lanes 2 and 3 are 0.
func (l *llcX86) scalarSD(st *llcState, mi *llcInst, op string, dst, a, b vecArg) error {
	hi, err := l.readLanes(st, mi, a, 2)
	if err != nil {
		return err
	}
	y, err := l.readLanes(st, mi, b, 1)
	if err != nil {
		return err
	}
	if !y[0].info.word() || op != "fsqrt" && op != "itof" && !hi[0].info.word() {
		return fmt.Errorf("scalar operation on no lifted value")
	}
	t := l.newTemp()
	switch op {
	case "fsqrt":
		l.emit(Inst{Op: OpFSqrt, Dst: t, A: y[0].v})
	case "itof":
		l.emit(Inst{Op: OpIntToFloat, Dst: t, A: y[0].v})
	default:
		ops := map[string]Opcode{"fadd": OpFAdd, "fsub": OpFSub, "fmul": OpFMul, "fdiv": OpFDiv}
		l.emit(Inst{Op: ops[op], Dst: t, A: hi[0].v, B: y[0].v})
	}
	return l.writeLanes(st, mi, dst, []laneRef{{t, llcAny}, hi[1]}, 2)
}
