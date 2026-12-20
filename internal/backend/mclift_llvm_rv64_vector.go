package backend

import "fmt"

// Lifting llc's RISC-V vector code (RVV 1.0, the V extension) for a CPU
// with V. llc meets the LLVM path's <1 x i64> vector loops (one lane for
// a vector-length-agnostic target, Module.VectorLanes) and its merged
// constant stores with unit-stride loads and stores of 64-bit elements
// and element-wise operations under a vector length and type set by
// vsetivli. The lift tracks the type in llcState.vtype and, for each
// vector register r, the 64-bit elements 0…rvVWords−1 of the register
// group that starts at r as locations rvV0 + rvVWords·r + i, and lifts
// each instruction element by element into the scalar operations of the
// elements below vl.
//
// The register an element of a group lives in depends on the machine's
// vector length VLEN (element i of the group at r is in register
// r + ⌊64i/VLEN⌋), which the code does not fix, but not on the group's
// LMUL. So the lift reads a group only at the register it was written
// at. Group b's tracked elements 0…k lie
// in registers b … b+⌊64k/128⌋ for any VLEN ≥ 128, which V requires
// (Zvl128b). Likewise vl = min(AVL, VLMAX) is the requested AVL for
// every such VLEN when AVL ≤ VLMAX at VLEN 128 (LMUL·128/SEW); a larger
// AVL is refused. Tail elements (at vl and above) become undefined
// under the tail-agnostic policy and keep their values under the
// tail-undisturbed one; masked instructions are refused. Calls and
// system calls clobber every vector register and the vector type (the
// standard calling convention saves none, and Linux discards the vector
// state at a system call).

const (
	rvV0     = rvF0 + 32 // element i of the group at vector register r is rvV0 + rvVWords·r + i
	rvVWords = 4
)

// llcVType is RISC-V's vector type and length as vsetivli set them, when
// known: SEW-bit elements, groups of lmul registers, vl elements, and
// tail-undisturbed (tu) or tail-agnostic.
type llcVType struct {
	known bool
	sew   uint8
	lmul  uint8
	vl    uint8
	tu    bool
}

func rvVLoc(r, i int) int { return rvV0 + rvVWords*r + i }

// vclobber undefines every vector register and the vector type.
func (l *llcRV) vclobber(st *llcState) {
	for k := rvV0; k < rvLocs; k++ {
		st.regs[k] = llcVal{}
	}
	st.vtype = llcVType{}
}

// vtype is the vector type, which a vector instruction requires known
// with 64-bit elements.
func (l *llcRV) vtype(st *llcState) (llcVType, error) {
	t := st.vtype
	if !t.known {
		return t, fmt.Errorf("vector instruction under an unknown vector type")
	}
	if t.sew != 64 {
		return t, fmt.Errorf("vector instruction on %d-bit elements", t.sew)
	}
	return t, nil
}

// vget is element i of the group at vector register r.
func (l *llcRV) vget(st *llcState, r, i int) (Value, llcVal, error) {
	k := rvVLoc(r, i)
	v := st.regs[k]
	switch {
	case v.word() && v.known:
		return immediate(v.c), v, nil
	case v.word():
		return regValue(k), v, nil
	}
	return Value{}, llcVal{}, fmt.Errorf("v%d element %d holds no lifted value", r, i)
}

func rvVGroup(r, regs int) error {
	if r%regs != 0 {
		return fmt.Errorf("misaligned vector group v%d, m%d", r, regs)
	}
	return nil
}

func (l *llcRV) vwrite(st *llcState, vd, regs int, vals []Value, infos []llcVal, tu bool) {
	if len(vals) == 0 {
		return
	}
	const minWords = 128 / 64
	for b := max(0, vd-(rvVWords-1)/minWords); b < vd+regs; b++ {
		if b == vd {
			continue
		}
		off := (vd - b) * minWords
		end := rvVWords
		if tu {
			end = min(end, off+len(vals))
		}
		if start := max(0, off); start < end {
			clear(st.regs[rvVLoc(b, start):rvVLoc(b, end)])
		}
	}
	for i, v := range vals {
		l.set(st, rvVLoc(vd, i), v, infos[i])
	}
	if !tu {
		for i := len(vals); i < rvVWords; i++ {
			st.regs[rvVLoc(vd, i)] = llcVal{}
		}
	}
}

// vinfo is what a lifted element computed as v holds.
func vinfo(v Value) llcVal {
	if v.Kind == Immediate {
		return llcConst(v.Imm)
	}
	return llcAny
}

// vsetvl lifts vsetivli (AVL uimm) and vsetvli with a constant AVL
// register: rd = vl.
func (l *llcRV) vsetvl(st *llcState, w uint32) error {
	if !l.m.CPU.Has(FeatureV) {
		return fmt.Errorf("vector instruction without V")
	}
	rd, rs1 := rvRd(w), rvRs1(w)
	var avl uint64
	var zimm uint32
	keepVL := w>>31 == 0 && rs1 == 0 && rd == 0
	switch {
	case keepVL && st.vtype.known:
		avl, zimm = uint64(st.vtype.vl), w>>20&0x7ff
	case w>>30 == 3: // vsetivli
		avl, zimm = uint64(rs1), w>>20&0x3ff
	case w>>31 == 0: // vsetvli
		v := l.reg(st, rs1)
		if rs1 == 0 || !v.word() || !v.known {
			return fmt.Errorf("vector length not a constant")
		}
		avl, zimm = v.c, w>>20&0x7ff
	default:
		return fmt.Errorf("vsetvl")
	}
	vlmul, vsew := zimm&7, zimm>>3&7
	if zimm>>8 != 0 || vlmul > 3 || vsew > 3 {
		return fmt.Errorf("vector type %#x", zimm)
	}
	t := llcVType{known: true, sew: 8 << vsew, lmul: 1 << vlmul, tu: zimm>>6&1 == 0}
	if keepVL && int(t.lmul)*int(st.vtype.sew) != int(st.vtype.lmul)*int(t.sew) {
		return fmt.Errorf("vsetvli zero, zero changes VLMAX")
	}
	if vlmax := uint64(t.lmul) * 128 / uint64(t.sew); avl > vlmax {
		return fmt.Errorf("vector length %d above %d", avl, vlmax)
	}
	if t.sew == 64 && avl > rvVWords {
		return fmt.Errorf("vector length %d above %d tracked elements", avl, rvVWords)
	}
	t.vl = uint8(avl)
	st.vtype = t
	return l.xw(st, rd, immediate(avl), 0)
}

// vmem lifts the unit-stride loads and stores of 64-bit elements
// (vle64.v, vse64.v) at base register rs1.
func (l *llcRV) vmem(st *llcState, w uint32, store bool) error {
	if w>>25&1 == 0 {
		return fmt.Errorf("masked vector access")
	}
	if rvF3(w) != 7 || w>>26 != 0 || rvRs2(w) != 0 {
		return fmt.Errorf("unsupported vector access")
	}
	t, err := l.vtype(st)
	if err != nil {
		return err
	}
	r, rs1 := rvRd(w), rvRs1(w)
	if err := rvVGroup(r, int(t.lmul)); err != nil {
		return err
	}
	if !store {
		var vals [rvVWords]Value
		var infos [rvVWords]llcVal
		for i := range int(t.vl) {
			m, err := l.mem(st, rs1, int64(8*i))
			if err != nil {
				return err
			}
			if vals[i], infos[i], err = l.load(st, m, 8); err != nil {
				return err
			}
			if vals[i].Kind == Immediate {
				infos[i] = llcConst(vals[i].Imm)
			}
		}
		l.vwrite(st, r, int(t.lmul), vals[:t.vl], infos[:t.vl], t.tu)
		return nil
	}
	for i := range int(t.vl) {
		v, info, err := l.vget(st, r, i)
		if err != nil {
			return err
		}
		m, err := l.mem(st, rs1, int64(8*i))
		if err != nil {
			return err
		}
		if err := l.store(st, m, 8, v, info); err != nil {
			return err
		}
	}
	return nil
}

// vector lifts an OP-V instruction: vsetivli, vsetvli, and the unmasked
// integer instructions llc writes for 64-bit elements.
func (l *llcRV) vector(st *llcState, w uint32) error {
	f3 := rvF3(w)
	if f3 == 7 {
		return l.vsetvl(st, w)
	}
	vd, rs1, vs2 := rvRd(w), rvRs1(w), rvRs2(w)
	funct6 := w >> 26
	if w>>25&1 == 0 {
		return fmt.Errorf("masked vector instruction")
	}
	t, err := l.vtype(st)
	if err != nil {
		return err
	}
	n := int(t.vl)
	// The scalar operand: a register (OPIVX, OPMVX) or a sign-extended
	// immediate (OPIVI).
	var scalar Value
	var scalarInfo llcVal
	switch f3 {
	case 3:
		scalar = immediate(uint64(int64(int32(rs1)<<27) >> 27))
	case 4, 6:
		if n > 0 {
			if scalar, scalarInfo, err = l.value(st, rs1); err != nil {
				return err
			}
		}
	}
	switch {
	case funct6 == 0x10 && f3 == 2 && rs1 == 0:
		v, info, err := l.vget(st, vs2, 0)
		if err != nil {
			return err
		}
		return l.xw(st, vd, v, int(info.lz))
	case funct6 == 0x10 && f3 == 6 && vs2 == 0:
		if n > 0 {
			l.vwrite(st, vd, 1, []Value{scalar}, []llcVal{scalarInfo}, t.tu)
		}
		return nil
	}
	regs := int(t.lmul)
	if err := rvVGroup(vd, regs); err != nil {
		return err
	}
	if f3 != 2 || funct6 != 0x12 && funct6 != 0x14 {
		if err := rvVGroup(vs2, regs); err != nil {
			return err
		}
		if f3 == 0 || f3 == 2 {
			if err := rvVGroup(rs1, regs); err != nil {
				return err
			}
		}
	}
	elem := func(r, i int) (Value, error) {
		v, _, err := l.vget(st, r, i)
		return v, err
	}
	// each writes vd's elements 0…n−1 as f(i) over the group of lmul
	// registers, reading every operand before writing.
	each := func(f func(i int) (Value, error)) error {
		var vals [rvVWords]Value
		var infos [rvVWords]llcVal
		for i := range n {
			if vals[i], err = f(i); err != nil {
				return err
			}
			infos[i] = vinfo(vals[i])
		}
		l.vwrite(st, vd, regs, vals[:n], infos[:n], t.tu)
		return nil
	}
	// The second operand of an OPIVV/OPIVX/OPIVI or OPMVV/OPMVX
	// instruction: vs1, or the scalar.
	operand := func(i int) (Value, error) {
		if f3 == 0 || f3 == 2 {
			return elem(rs1, i)
		}
		return scalar, nil
	}
	binary := func(op Opcode) error {
		return each(func(i int) (Value, error) {
			a, err := elem(vs2, i)
			if err != nil {
				return Value{}, err
			}
			b, err := operand(i)
			if err != nil {
				return Value{}, err
			}
			return l.arith(op, a, b), nil
		})
	}
	switch f3 {
	case 0, 3, 4: // OPIVV, OPIVI, OPIVX
		switch funct6 {
		case 0x00: // vadd
			return binary(OpAdd)
		case 0x02: // vsub
			if f3 != 3 {
				return binary(OpSub)
			}
		case 0x09: // vand
			return binary(OpAnd)
		case 0x0a: // vor
			return binary(OpOr)
		case 0x0b: // vxor
			return binary(OpXor)
		case 0x17: // vmv.v.v, vmv.v.x, vmv.v.i
			if vs2 == 0 {
				return each(operand)
			}
		case 0x25, 0x29: // vsll.vi, vsra.vi
			if f3 == 3 {
				op := map[uint32]Opcode{0x25: OpShl, 0x29: OpSar}[funct6]
				count := immediate(uint64(rs1))
				return each(func(i int) (Value, error) {
					a, err := elem(vs2, i)
					if err != nil {
						return Value{}, err
					}
					return l.arith(op, a, count), nil
				})
			}
		case 0x28: // vsrl.vi
			if f3 == 3 {
				return each(func(i int) (Value, error) {
					a, err := elem(vs2, i)
					if err != nil || rs1 == 0 {
						return a, err
					}
					return l.arith(OpAnd, l.arith(OpSar, a, immediate(uint64(rs1))), immediate(mask(64-int(rs1)))), nil
				})
			}
		}
	case 2, 6: // OPMVV, OPMVX
		switch {
		case funct6 == 0x12 && f3 == 2 && rs1 >= 2 && rs1 <= 7: // vzext, vsext .vf8 .vf4 .vf2
			// Source elements of 64/k bits (k = 8, 4, 2) from vs2's
			// group: element i is bits [b·i, b·i+b) of its words.
			k := 1 << (4 - rs1/2)
			srcRegs := regs / k
			if err := rvVGroup(vs2, max(1, srcRegs)); err != nil {
				return err
			}
			if vs2 >= vd && vs2 < vd+regs && vs2+srcRegs != vd+regs {
				return fmt.Errorf("invalid vector extension overlap v%d, v%d", vd, vs2)
			}
			size, signed := 64/k, rs1&1 == 1
			return each(func(i int) (Value, error) {
				word, err := elem(vs2, i*size/64)
				if err != nil {
					return Value{}, err
				}
				if shift := i * size % 64; shift > 0 {
					word = l.arith(OpSar, word, immediate(uint64(shift)))
				}
				if signed {
					return l.signExtend(word, 0, size), nil
				}
				return l.arith(OpAnd, word, immediate(mask(size))), nil
			})
		case funct6 == 0x14 && f3 == 2 && rs1 == 0x11 && vs2 == 0: // vid.v
			return each(func(i int) (Value, error) { return immediate(uint64(i)), nil })
		case funct6 == 0x25: // vmul
			return binary(OpMul)
		case funct6 == 0x2d, funct6 == 0x2f: // vmacc, vnmsac: vd ± vs1·vs2
			op := map[uint32]Opcode{0x2d: OpAdd, 0x2f: OpSub}[funct6]
			return each(func(i int) (Value, error) {
				acc, err := elem(vd, i)
				if err != nil {
					return Value{}, err
				}
				a, err := operand(i)
				if err != nil {
					return Value{}, err
				}
				b, err := elem(vs2, i)
				if err != nil {
					return Value{}, err
				}
				return l.arith(op, acc, l.arith(OpMul, a, b)), nil
			})
		case funct6 == 0x0f && f3 == 6: // vslide1down.vx
			return each(func(i int) (Value, error) {
				if i == n-1 {
					return scalar, nil
				}
				return elem(vs2, i+1)
			})
		}
	}
	return fmt.Errorf("unsupported vector instruction")
}
