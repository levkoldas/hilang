package backend

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"golang.org/x/arch/riscv64/riscv64asm"
)

// The RVV encodings, checked word for word against the GNU syntax an
// independent decoder (golang.org/x/arch riscv64asm, the one machine-code
// validation uses) gives them; each expected text and word was also
// produced by LLVM's assembler (llvm-mc -triple=riscv64 -mattr=+v).
func TestRVVEncodings(t *testing.T) {
	cases := []struct {
		word uint32
		text string
	}{
		{rvvSetVL(riscvT0, riscvA0, rvvE64M1), "vsetvli t0,a0,e64,m1,ta,ma"},
		{rvvSetVL(riscvT0, riscvT6, rvvE64M4), "vsetvli t0,t6,e64,m4,ta,ma"},
		{rvvSetIVL(riscvT0, 1, rvvE64M4), "vsetivli t0,1,e64,m4,ta,ma"},
		{rvvUnitStride(false, 1, riscvT1), "vle64.v v1,(t1)"},
		{rvvUnitStride(true, 3, riscvT1), "vse64.v v3,(t1)"},
		{rvvArith(0x00, rvvOPFVV, 3, 1, 2), "vfadd.vv v3,v1,v2"},
		{rvvArith(0x03, rvvOPFVV, 5, 3, 5), "vfredosum.vs v5,v3,v5"},
		{rvvArith(0x00, rvvOPMVV, 5, 3, 5), "vredsum.vs v5,v3,v5"},
		{rvvArith(0x10, rvvOPMVX, 5, 0, riscvA1), "vmv.s.x v5,a1"},
		{rvvArith(0x10, rvvOPMVV, riscvA2, 5, 0), "vmv.x.s a2,v5"},
		{rvvArith(0x25, rvvOPIVI, 3, 1, 5), "vsll.vi v3,v1,5"},
		{rvvArith(0x13, rvvOPFVV, 3, 1, 0), "vfsqrt.v v3,v1"},
		{rvvArith(0x17, rvvOPIVX, 2, 0, riscvA3), "vmv.v.x v2,a3"},
		{rvvArith(0x25, rvvOPMVV, 20, 8, 12), "vmul.vv v20,v8,v12"},
		{rvvArith(0x09, rvvOPFVV, 24, 20, 20), "vfneg.v v24,v20"},
		{rvvArith(0x29, rvvOPIVX, 24, 20, riscvT1), "vsra.vx v24,v20,t1"},
	}
	llvm := map[string]uint32{ // llvm-mc -show-encoding
		"vsetvli t0,a0,e64,m1,ta,ma": 0x0d8572d7, "vle64.v v1,(t1)": 0x02037087, "vfadd.vv v3,v1,v2": 0x021111d7,
		"vfredosum.vs v5,v3,v5": 0x0e3292d7, "vredsum.vs v5,v3,v5": 0x0232a2d7, "vmv.s.x v5,a1": 0x4205e2d7,
		"vmv.x.s a2,v5": 0x42502657, "vsll.vi v3,v1,5": 0x9612b1d7, "vse64.v v3,(t1)": 0x020371a7,
		"vfsqrt.v v3,v1": 0x4e1011d7, "vmv.v.x v2,a3": 0x5e06c157,
	}
	for _, tc := range cases {
		if w, ok := llvm[tc.text]; ok && w != tc.word {
			t.Errorf("%s: %#08x, llvm-mc %#08x", tc.text, tc.word, w)
		}
		inst, err := riscv64asm.Decode(binary.LittleEndian.AppendUint32(nil, tc.word))
		if err != nil {
			t.Errorf("%s: %#08x does not decode: %v", tc.text, tc.word, err)
			continue
		}
		got := strings.ReplaceAll(riscvABI(riscv64asm.GNUSyntax(inst)), " ", "")
		if want := strings.ReplaceAll(tc.text, " ", ""); got != want {
			t.Errorf("%#08x decodes to %q, want %q", tc.word, got, want)
		}
	}
}

// rvvMachine executes the instructions the RVV vector loops are made of
// on a hart with a vector length of vlen bits: just enough of RV64I and
// RVV 1.0 (vsetvli/vsetivli, unit-stride e64 accesses, the integer and
// binary64 arithmetic, reductions and moves the encoder emits), decoded
// from the instruction formats of the specifications.
type rvvMachine struct {
	x    [32]uint64
	f    [32]uint64   // binary64 registers, as bits
	v    [32][]uint64 // 64-bit elements; a group of LMUL registers is contiguous
	vl   uint64
	lmul uint64
	vlen int
	mem  map[uint64]uint64
}

func newRVVMachine(vlen int) *rvvMachine {
	m := &rvvMachine{vlen: vlen, mem: map[uint64]uint64{}}
	for i := range m.v {
		m.v[i] = make([]uint64, vlen/64)
	}
	return m
}

// elem addresses element i of the group starting at register r.
func (m *rvvMachine) elem(r uint32, i uint64) *uint64 {
	per := uint64(m.vlen / 64)
	return &m.v[uint64(r)+i/per][i%per]
}

func (m *rvvMachine) run(t *testing.T, code []byte) {
	t.Helper()
	sext := func(v uint64, bits uint) uint64 { return uint64(int64(v<<(64-bits)) >> (64 - bits)) }
	for pc, steps := 0, 0; pc < len(code); steps++ {
		if steps > 1<<20 {
			t.Fatal("the vector loop does not terminate")
		}
		w := binary.LittleEndian.Uint32(code[pc:])
		rd, rs1, rs2 := w>>7&31, w>>15&31, w>>20&31
		f3 := w >> 12 & 7
		next := pc + 4
		set := func(r uint32, v uint64) {
			if r != 0 {
				m.x[r] = v
			}
		}
		switch w & 0x7f {
		case 0x13: // OP-IMM
			imm := sext(uint64(w>>20), 12)
			switch f3 {
			case 0:
				set(rd, m.x[rs1]+imm)
			case 1:
				set(rd, m.x[rs1]<<(imm&63))
			default:
				t.Fatalf("OP-IMM %#08x", w)
			}
		case 0x1b: // addiw
			set(rd, sext(uint64(uint32(m.x[rs1]+sext(uint64(w>>20), 12))), 32))
		case 0x37: // lui
			set(rd, sext(uint64(w&0xfffff000), 32))
		case 0x33: // OP
			switch w >> 25 {
			case 0:
				set(rd, m.x[rs1]+m.x[rs2])
			case 0x20:
				set(rd, m.x[rs1]-m.x[rs2])
			default:
				t.Fatalf("OP %#08x", w)
			}
		case 0x63: // beq, bne
			off := sext(uint64(w>>31&1)<<12|uint64(w>>7&1)<<11|uint64(w>>25&0x3f)<<5|uint64(w>>8&0xf)<<1, 13)
			if (f3 == 0) == (m.x[rs1] == m.x[rs2]) {
				next = pc + int(int64(off))
			}
		case 0x07, 0x27: // vle64.v / vse64.v
			if f3 != 7 || w>>20 != 0x020 {
				t.Fatalf("vector access %#08x", w)
			}
			for i := range m.vl {
				at := m.x[rs1] + 8*i
				if w&0x7f == 0x07 {
					*m.elem(rd, i) = m.mem[at]
				} else {
					m.mem[at] = *m.elem(rd, i)
				}
			}
		case 0x53: // fmv.d.x
			if w>>25 != 0x79 || rs2 != 0 || f3 != 0 {
				t.Fatalf("OP-FP %#08x", w)
			}
			m.f[rd] = m.x[rs1]
		case 0x57: // OP-V
			m.opV(t, w)
			switch {
			case f3 == 7: // vset{i}vli writes vl to rd
				set(rd, m.vl)
			case f3 == 2 && w>>26 == 0x10: // vmv.x.s
				set(rd, *m.elem(rs2, 0))
			}
		default:
			t.Fatalf("instruction %#08x", w)
		}
		pc = next
	}
}

func (m *rvvMachine) opV(t *testing.T, w uint32) {
	vd, rs1, vs2 := w>>7&31, w>>15&31, w>>20&31
	f3, f6 := w>>12&7, w>>26
	if f3 == 7 {
		avl := m.x[rs1]
		vtype := w >> 20 & 0x3ff
		if w>>30 == 3 {
			avl = uint64(rs1)
		}
		if vtype&^0xff != 0 || vtype>>3&7 != 3 || vtype&4 != 0 {
			t.Fatalf("vtype %#x: the loops use e64 and an integer LMUL", vtype)
		}
		m.lmul = 1 << (vtype & 3)
		vlmax := m.lmul * uint64(m.vlen) / 64
		if rs1 == 0 && w>>30 != 3 {
			avl = vlmax // rd ≠ x0, rs1 = x0: VLMAX
		}
		m.vl = min(avl, vlmax)
		return
	}
	if w>>25&1 != 1 {
		t.Fatalf("masked %#08x", w)
	}
	scalar := m.x[rs1]
	f := math.Float64frombits
	// RISC-V makes every NaN result the canonical quiet NaN.
	b := func(x float64) uint64 {
		if math.IsNaN(x) {
			return 0x7ff8000000000000
		}
		return math.Float64bits(x)
	}
	lane := func(op func(a, c uint64) uint64) {
		for i := range m.vl {
			var c uint64
			switch f3 {
			case 0, 1, 2: // VV
				c = *m.elem(rs1, i)
			case 3: // VI
				c = uint64(rs1)
			default: // VX
				c = scalar
			}
			*m.elem(vd, i) = op(*m.elem(vs2, i), c)
		}
	}
	reduce := func(op func(a, c uint64) uint64) {
		acc := *m.elem(rs1, 0)
		for i := range m.vl {
			acc = op(acc, *m.elem(vs2, i))
		}
		*m.elem(vd, 0) = acc
	}
	switch {
	case f3 <= 4 && f3 != 1 && f3 != 2:
		switch f6 {
		case 0x00:
			lane(func(a, c uint64) uint64 { return a + c })
		case 0x02:
			lane(func(a, c uint64) uint64 { return a - c })
		case 0x09:
			lane(func(a, c uint64) uint64 { return a & c })
		case 0x0a:
			lane(func(a, c uint64) uint64 { return a | c })
		case 0x0b:
			lane(func(a, c uint64) uint64 { return a ^ c })
		case 0x25:
			lane(func(a, c uint64) uint64 { return a << (c & 63) })
		case 0x29:
			lane(func(a, c uint64) uint64 { return uint64(int64(a) >> (c & 63)) })
		case 0x17: // vmv.v.x
			for i := range m.vl {
				*m.elem(vd, i) = scalar
			}
		default:
			t.Fatalf("OPI %#08x", w)
		}
	case f3 == 2:
		switch f6 {
		case 0x25:
			lane(func(a, c uint64) uint64 { return a * c })
		case 0x00:
			reduce(func(a, c uint64) uint64 { return a + c })
		case 0x01:
			reduce(func(a, c uint64) uint64 { return a & c })
		case 0x02:
			reduce(func(a, c uint64) uint64 { return a | c })
		case 0x03:
			reduce(func(a, c uint64) uint64 { return a ^ c })
		case 0x10: // vmv.x.s: written by run
		default:
			t.Fatalf("OPMVV %#08x", w)
		}
	case f3 == 5 && f6 == 0x17: // vfmv.v.f
		for i := range m.vl {
			*m.elem(vd, i) = m.f[rs1]
		}
	case f3 == 6 && f6 == 0x10: // vmv.s.x
		if m.vl > 0 {
			*m.elem(vd, 0) = scalar
		}
	case f3 == 1:
		switch f6 {
		case 0x00:
			lane(func(a, c uint64) uint64 { return b(f(a) + f(c)) })
		case 0x02:
			lane(func(a, c uint64) uint64 { return b(f(a) - f(c)) })
		case 0x24:
			lane(func(a, c uint64) uint64 { return b(f(a) * f(c)) })
		case 0x20:
			lane(func(a, c uint64) uint64 { return b(f(a) / f(c)) })
		case 0x09:
			lane(func(a, c uint64) uint64 { return a&^(1<<63) | ^c&(1<<63) })
		case 0x13:
			lane(func(a, _ uint64) uint64 { return b(math.Sqrt(f(a))) })
		case 0x03: // vfredosum: in element order
			reduce(func(a, c uint64) uint64 { return b(f(a) + f(c)) })
		default:
			t.Fatalf("OPFVV %#08x", w)
		}
	default:
		t.Fatalf("OP-V %#08x", w)
	}
}

// RVV vector loops are vector-length agnostic: on harts with 128- and
// 1024-bit vectors, for counts that are and are not multiples of a strip,
// every program computes exactly the reference semantics of OpVector
// (the lane program per element; reductions from the identity; folds in
// element order from the initial accumulator).
func TestRVVLoopsAreVectorLengthAgnostic(t *testing.T) {
	programs := []string{"copy:", "fill:", "map:add x y", "map:mul x c", "map:sar40 x", "map:shl3 x;sub t0 y",
		"map:shl3 x;sub y t0", "map:fmul x y;fadd t0 x", "map:fsqrt x", "map:fdiv c x",
		"reduce-add:", "reduce-xor:xor x y", "reduce-and:", "reduce-or:mul x c",
		"fold-fadd:fmul x y", "fold-fsub:", "fold-fadd:",
		// Invariants beyond c: c1 and c2, staged through ft0 and ft1.
		"map:fmul x c;fadd t0 c1", "map:fmul x c1;fsub c2 t0", "map:fmul x y;fadd t0 c1",
		"reduce-add:mul x c1;add t0 c2", "fold-fadd:fmul x c;fadd t0 c1"}
	args := []uint64{math.Float64bits(3), math.Float64bits(-0.75)}
	const xs, ys, ds = 0x10000, 0x20000, 0x30000
	c := math.Float64bits(1.25)
	value := func(k uint64, salt uint64) uint64 {
		v := math.Float64bits(float64(k)*0.37 + float64(salt))
		if k%3 == 1 {
			v ^= 1 << 63
		}
		if k%5 == 2 {
			v = math.Float64bits(1e16 * float64(salt+1))
		}
		return v
	}
	for _, vlen := range []int{128, 1024} {
		for _, n := range []uint64{0, 1, 7, 8, 33, 100} {
			for _, p := range programs {
				usesY := strings.Contains(p, " y") || strings.Contains(p, "y ")
				kind, steps, err := decodeProgram(p)
				if err != nil {
					t.Fatal(err)
				}
				inst := Inst{Op: OpVector, B: regValue(riscvA1), C: regValue(riscvA2), D: regValue(riscvA7), Target: p}
				for i := range vectorArgCount(steps) {
					inst.Args = append(inst.Args, regValue(riscvA0+4+i))
				}
				red, fd := reduction(kind), fold(kind)
				if red != "" || fd != "" {
					inst.Dst = regValue(riscvA0)
				}
				if red == "" {
					inst.A = regValue(riscvA3)
				}
				e := &riscvEncoder{cpu: featureSet(FeatureV), labels: map[string]int{}}
				if err := e.rvvVector(inst); err != nil {
					t.Fatalf("%s: %v", p, err)
				}
				m := newRVVMachine(vlen)
				m.x[riscvA1], m.x[riscvA7] = xs, n
				m.x[riscvA2] = c
				m.x[riscvA0+4], m.x[riscvA0+5] = args[0], args[1]
				if usesY {
					m.x[riscvA2] = ys
				}
				init := math.Float64bits(-0.5)
				m.x[riscvA3] = ds
				if fd != "" {
					m.x[riscvA3] = init
				}
				for k := range n {
					m.mem[xs+8*k], m.mem[ys+8*k] = value(k, 1), value(k, 2)
				}
				m.run(t, e.code)
				lane := func(k uint64) uint64 {
					y := c
					if usesY {
						y = value(k, 2)
					}
					if kind == "fill" {
						return c
					}
					return laneEval(steps, value(k, 1), y, c, args)
				}
				switch {
				case red != "":
					want := reduceIdentity(red)
					for k := range n {
						want, _ = evalOp(reductionOpcode(red), want, lane(k))
					}
					if m.x[riscvA0] != want {
						t.Fatalf("VLEN %d n=%d %s: %#x, want %#x", vlen, n, p, m.x[riscvA0], want)
					}
				case fd != "":
					want := init
					for k := range n {
						want, _ = evalFloatInterp(foldOpcode(fd), want, lane(k))
					}
					if m.x[riscvA0] != want {
						t.Fatalf("VLEN %d n=%d %s: %v, want %v", vlen, n, p, math.Float64frombits(m.x[riscvA0]), math.Float64frombits(want))
					}
				default:
					for k := range n {
						if got, want := m.mem[ds+8*k], lane(k); got != want {
							t.Fatalf("VLEN %d n=%d %s: element %d is %#x, want %#x", vlen, n, p, k, got, want)
						}
					}
					if _, ok := m.mem[ds+8*n]; ok {
						t.Fatalf("VLEN %d n=%d %s: stored past the last element", vlen, n, p)
					}
				}
			}
		}
	}
}

// With the vector extension, rva23u64 code vectorizes map, reduction and
// fold loops into RVV, whose every word decodes and whose loops are
// strip-mined by vsetvli; without it the loops stay scalar.
func TestRVVCodegen(t *testing.T) {
	cpu, err := ParseCPU(RISCV64, "rva23u64", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, withV := range []bool{true, false} {
		c := cpu
		if !withV {
			c &^= featureSet(FeatureV)
		}
		m := floatLoopModule(40, floatMaps[1].mapped, OpFAdd, 0.5)
		m.Target, m.CPU = RISCV64, c
		var rep Report
		vectorizeLoops(&m.Functions[0], RISCV64, vectorLanes(RISCV64, c), &rep)
		if withV != (rep.LoopsVectorized == 2) {
			t.Fatalf("V %t: %d loops vectorized", withV, rep.LoopsVectorized)
		}
		if err := lowerFromSSA(m, &rep); err != nil {
			t.Fatal(err)
		}
		if _, err := Allocate(m, 2); err != nil {
			t.Fatal(err)
		}
		code, err := Encode(m)
		if err != nil {
			t.Fatal(err)
		}
		var text []string
		for at := 0; at+4 <= len(code); at += 4 {
			inst, err := riscv64asm.Decode(code[at : at+4])
			if err != nil {
				t.Fatalf("word %#08x at %#x: %v", binary.LittleEndian.Uint32(code[at:]), at, err)
			}
			text = append(text, riscvABI(riscv64asm.GNUSyntax(inst)))
		}
		all := strings.Join(text, "\n")
		for _, want := range []string{"vsetvli t0,t6,e64,m4,ta,ma", "vle64.v v8,(t3)", "vfdiv.vv v20,v8,v16",
			"vfsub.vv v24,v8,v20", "vse64.v v24,(t5)", "vfredosum.vs v4,v8,v4", "vmv.x.s t0,v4"} {
			if withV != strings.Contains(strings.ReplaceAll(all, " ", ""), strings.ReplaceAll(want, " ", "")) {
				t.Errorf("V %t: %q present %t", withV, want, !withV)
			}
		}
	}
}
