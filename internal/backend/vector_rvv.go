package backend

import "fmt"

// RISC-V vector extension 1.0 (RVV): OpVector as a vector-length-agnostic
// strip-mined loop. vsetvli asks for the elements left; the hardware
// grants vl of them, whatever its vector length (VLEN), so the loop runs
// any element count with no scalar epilogue. Vectors are register groups
// of four (LMUL = 4): v8 holds the x lanes, v12 the y lanes, v16 the
// broadcast c, v0 and v28 the broadcast invariants c1 and c2 (staged in
// ft0 and ft1, the encoder's scratch F registers, with the addresses),
// v20/v24 the program's results alternately, and v4 element 0 a
// reduction's or fold's accumulator. t3, t4, t5 and t6 (the register
// file's vectorClobber) hold x's, y's (or c) and the destination's
// addresses (a fold's initial accumulator) and the elements left; t0 is
// vl, t1 the bytes it covers.
//
//	vsetvli  t0, t6, e64, m4, ta, ma
//	vle64.v  v8, (t3)
//	…lane program…
//	vse64.v  v20, (t5)            (vredsum.vs v4, v20, v4; vfredosum.vs …)
//	slli t1, t0, 3; add t3, t3, t1; add t5, t5, t1; sub t6, t6, t0
//	bnez t6, loop
//
// An integer reduction is order-free (vredsum, vredxor, vredor, vredand
// into v4, started from the identity); a binary64 fold uses vfredosum,
// the ordered sum, started from the loop's initial accumulator, so the
// result is the scalar loop's bit for bit (a subtraction adds the negated
// lanes: x − y is x + (−y) in IEEE 754, and RISC-V makes every NaN the
// canonical one).

// RVV register groups.
const (
	rvvArg = 0 // and 28
	rvvAcc = 4
	rvvX   = 8
	rvvY   = 12
	rvvC   = 16
	rvvT   = 20 // and 24
)

// rvvVType is a vtype: SEW 64 (or 8), LMUL 4 (or 1), tail and mask
// agnostic.
const (
	rvvE64M4 = 0xda
	rvvE64M1 = 0xd8
)

// Instruction formats of the OP-V major opcode (funct3 selects the
// operand category).
const (
	rvvOPIVV = 0
	rvvOPFVV = 1
	rvvOPMVV = 2
	rvvOPIVI = 3
	rvvOPIVX = 4
	rvvOPFVF = 5
	rvvOPMVX = 6
	rvvCFG   = 7
)

// rvvArith is an unmasked OP-V instruction vd = funct6(vs2, vs1/rs1/imm).
func rvvArith(funct6, funct3, vd, vs2, vs1 uint32) uint32 {
	return funct6<<26 | 1<<25 | (vs2&31)<<20 | (vs1&31)<<15 | funct3<<12 | (vd&31)<<7 | 0x57
}

// rvvSetVL is vsetvli rd, rs1, vtype; rvvSetIVL is vsetivli rd, uimm, vtype.
func rvvSetVL(rd, rs1, vtype uint32) uint32 {
	return vtype<<20 | (rs1&31)<<15 | rvvCFG<<12 | (rd&31)<<7 | 0x57
}

func rvvSetIVL(rd, uimm, vtype uint32) uint32 {
	return 3<<30 | vtype<<20 | (uimm&31)<<15 | rvvCFG<<12 | (rd&31)<<7 | 0x57
}

// rvvUnitStride is the unit-stride vle64.v (store: vse64.v) of vd at (rs1).
func rvvUnitStride(store bool, vd, rs1 uint32) uint32 {
	op := uint32(0x07)
	if store {
		op = 0x27
	}
	return 1<<25 | (rs1&31)<<15 | 7<<12 | (vd&31)<<7 | op
}

// rvvVV are the vector-vector lane operations: funct6 and category.
var rvvVV = map[string][2]uint32{
	"add": {0x00, rvvOPIVV}, "sub": {0x02, rvvOPIVV}, "and": {0x09, rvvOPIVV}, "or": {0x0a, rvvOPIVV},
	"xor": {0x0b, rvvOPIVV}, "mul": {0x25, rvvOPMVV},
	"fadd": {0x00, rvvOPFVV}, "fsub": {0x02, rvvOPFVV}, "fmul": {0x24, rvvOPFVV}, "fdiv": {0x20, rvvOPFVV},
}

// rvvReduce are the reductions into element 0 (vd = vs1[0] ⊕ vs2[*]).
var rvvReduce = map[string][2]uint32{
	"add": {0x00, rvvOPMVV}, "and": {0x01, rvvOPMVV}, "or": {0x02, rvvOPMVV}, "xor": {0x03, rvvOPMVV},
	"fadd": {0x03, rvvOPFVV}, // vfredosum.vs, the ordered sum
}

// rvvArgs are the register groups of the invariants c1 and c2.
var rvvArgs = [...]uint32{rvvArg, 28}

// rvvSteps emits a lane program over v8 (x), v12 (y), v16 (c), v0 (c1)
// and v28 (c2) and returns the register group holding its value: v8
// without steps.
func (e *riscvEncoder) rvvSteps(steps []vectorStep) (uint32, error) {
	reg := map[string]uint32{"x": rvvX, "y": rvvY, "c": rvvC}
	for i, r := range rvvArgs {
		reg[vectorArgName(i)] = r
	}
	result, out := uint32(rvvX), uint32(rvvT)
	for _, st := range steps {
		a, b := reg[st.a], reg[st.b]
		switch st.op.name {
		case "shl", "sar":
			funct6 := uint32(0x25) // vsll
			if st.op.name == "sar" {
				funct6 = 0x29 // vsra
			}
			if st.op.shift < 32 {
				e.emitWord(rvvArith(funct6, rvvOPIVI, out, a, uint32(st.op.shift)))
			} else {
				e.loadImm(riscvT1, st.op.shift)
				e.emitWord(rvvArith(funct6, rvvOPIVX, out, a, riscvT1))
			}
		case "fsqrt":
			e.emitWord(rvvArith(0x13, rvvOPFVV, out, a, 0)) // vfsqrt.v (VFUNARY1, vs1 = 0)
		default:
			op, ok := rvvVV[st.op.name]
			if !ok {
				return 0, fmt.Errorf("no RVV lane operation %s", st.op.name)
			}
			// vd = vs2 op vs1: the first operand is vs2.
			e.emitWord(rvvArith(op[0], op[1], out, a, b))
		}
		reg["t0"] = out
		result = out
		out = rvvT + 24 - out // alternate v20 / v24
	}
	return result, nil
}

// rvvVector encodes OpVector with RVV (vector.go, vectorLanes 1).
func (e *riscvEncoder) rvvVector(inst Inst) error {
	kind, steps, err := decodeProgram(inst.Target)
	if err != nil {
		return err
	}
	red, fd := reduction(kind), fold(kind)
	usesC, usesY := kind == "fill", false
	for _, st := range steps {
		usesC = usesC || st.a == "c" || st.b == "c"
		usesY = usesY || st.a == "y" || st.b == "y"
	}
	// The operands move into t3–t6 as one parallel copy.
	var moves []riscvMove
	add := func(dst int, v Value) error {
		op, err := riscvOperandOf(v)
		if err != nil {
			return err
		}
		moves = append(moves, riscvMove{dst: riscvReg(dst), src: op})
		return nil
	}
	if kind != "fill" {
		if err := add(riscvT3, inst.B); err != nil {
			return err
		}
	}
	if usesC || usesY {
		if err := add(riscvT4, inst.C); err != nil {
			return err
		}
	}
	if red == "" {
		if err := add(riscvT5, inst.A); err != nil {
			return err
		}
	}
	if err := add(riscvT6, inst.D); err != nil {
		return err
	}
	if len(inst.Args) > len(rvvArgs) {
		return fmt.Errorf("RVV vector with %d invariants", len(inst.Args))
	}
	for i, a := range inst.Args {
		// The invariants stage in ft0 and ft1, which the lifted form
		// names as its operands.
		src := riscvOperand{kind: riscvFPOperand, reg: a.ID - riscvF0}
		if a.Kind != VReg || a.ID < riscvF0 || a.ID >= riscvF0+len(rvvArgs) {
			var err error
			if src, err = riscvOperandOf(a); err != nil {
				return err
			}
		}
		moves = append(moves, riscvMove{dst: riscvOperand{kind: riscvFPOperand, reg: i}, src: src})
	}
	if err := e.parallelMove(moves); err != nil {
		return err
	}
	if usesC || len(inst.Args) > 0 {
		e.emitWord(rvvSetVL(riscvT0, riscvZero, rvvE64M4)) // vsetvli t0, zero: vl = VLMAX
	}
	if usesC {
		e.emitWord(rvvArith(0x17, rvvOPIVX, rvvC, 0, riscvT4)) // vmv.v.x v16, t4
	}
	for i := range inst.Args {
		e.emitWord(rvvArith(0x17, rvvOPFVF, rvvArgs[i], 0, uint32(i))) // vfmv.v.f v_arg, ft_i
	}
	if red != "" || fd != "" {
		// Element 0 of v4: the identity, or the fold's accumulator.
		init := uint32(riscvZero)
		switch {
		case fd != "":
			init = riscvT5
		case reduceIdentity(red) != 0:
			e.loadImm(riscvT1, reduceIdentity(red))
			init = riscvT1
		}
		e.emitWord(rvvSetIVL(riscvT0, 1, rvvE64M4))           // vsetivli t0, 1
		e.emitWord(rvvArith(0x10, rvvOPMVX, rvvAcc, 0, init)) // vmv.s.x v4, init
	}
	skip := len(e.code)
	e.emitWord(riscvBType(0, riscvZero, riscvT6, riscvF3BEQ, riscvOpBranch)) // beqz t6, done
	loop := len(e.code)
	e.emitWord(rvvSetVL(riscvT0, riscvT6, rvvE64M4)) // vsetvli t0, t6, e64, m4, ta, ma
	if kind != "fill" {
		e.emitWord(rvvUnitStride(false, rvvX, riscvT3)) // vle64.v v8, (t3)
	}
	if usesY {
		e.emitWord(rvvUnitStride(false, rvvY, riscvT4)) // vle64.v v12, (t4)
	}
	var result uint32
	switch kind {
	case "fill":
		result = rvvC
	default:
		if result, err = e.rvvSteps(steps); err != nil {
			return err
		}
	}
	switch {
	case red != "":
		op := rvvReduce[red]
		e.emitWord(rvvArith(op[0], op[1], rvvAcc, result, rvvAcc)) // vred⊕.vs v4, result, v4
	case fd == "fadd" || fd == "fsub":
		if fd == "fsub" {
			neg := rvvT + 24 - result
			if result == rvvX {
				neg = rvvT
			}
			e.emitWord(rvvArith(0x09, rvvOPFVV, neg, result, result)) // vfsgnjn.vv: −lanes
			result = neg
		}
		op := rvvReduce["fadd"]
		e.emitWord(rvvArith(op[0], op[1], rvvAcc, result, rvvAcc)) // vfredosum.vs v4, result, v4
	case fd != "":
		return fmt.Errorf("no RVV fold %s", fd)
	default:
		e.emitWord(rvvUnitStride(true, result, riscvT5)) // vse64.v result, (t5)
	}
	e.emitWord(riscvIType(3, riscvT0, riscvF3SLL, riscvT1, riscvOpOpImm)) // slli t1, t0, 3
	bump := func(r uint32) {
		e.emitWord(riscvRType(0, riscvT1, r, riscvF3ADD, r, riscvOpOP)) // add r, r, t1
	}
	if kind != "fill" {
		bump(riscvT3)
	}
	if usesY {
		bump(riscvT4)
	}
	if red == "" && fd == "" {
		bump(riscvT5)
	}
	e.emitWord(riscvRType(riscvF7SUB, riscvT0, riscvT6, riscvF3ADD, riscvT6, riscvOpOP)) // sub t6, t6, t0
	back := len(e.code)
	e.emitWord(riscvBType(0, riscvZero, riscvT6, riscvF3BNE, riscvOpBranch)) // bnez t6, loop
	e.patchLocalBranch(back, loop)
	e.patchLocalBranch(skip, len(e.code))
	if red == "" && fd == "" {
		return nil
	}
	e.emitWord(rvvArith(0x10, rvvOPMVV, riscvT0, rvvAcc, 0)) // vmv.x.s t0, v4
	dst, err := riscvOperandOf(inst.Dst)
	if err != nil {
		return err
	}
	return e.store(dst, riscvT0, riscvT1)
}
