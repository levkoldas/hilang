package backend

import (
	"encoding/binary"
	"testing"
)

func riscvDecodePCRel(auipc, jalr uint32) int64 {
	hi := int64(int32(auipc & 0xfffff000))
	lo := int64(int32(uint32(jalr>>20)<<20) >> 20)
	return hi + lo
}

// RISC-V colors are hardware register numbers.
func riscvX(n int) Value      { return Value{Kind: VReg, ID: n} }
func riscvImm(v uint64) Value { return Value{Kind: Immediate, Imm: v} }
func riscvSlot(id int) Value  { return Value{Kind: StackSlot, ID: id} }

var (
	rvA0 = riscvX(riscvA0)
	rvA1 = riscvX(riscvA1)
	rvA2 = riscvX(riscvA2)
	rvS1 = riscvX(riscvS1)
)

func riscvList(t *testing.T, insts []Inst, term Term) []string {
	t.Helper()
	return listFunction(t, RISCV64, Function{Blocks: []Block{{Label: "entry", Insts: insts, Term: term}}})
}

func TestRiscv64ArithmeticForms(t *testing.T) {
	cases := []struct {
		op   Opcode
		b    Value
		want string
	}{
		{OpAdd, rvA1, "add a0,a0,a1"},
		{OpSub, rvA1, "sub a0,a0,a1"},
		{OpMul, rvA1, "mul a0,a0,a1"},
		{OpMulHi, rvA1, "mulh a0,a0,a1"}, // signed high product
		{OpDiv, rvA1, "div a0,a0,a1"},
		{OpMod, rvA1, "rem a0,a0,a1"},
		{OpAnd, rvA1, "and a0,a0,a1"},
		{OpOr, rvA1, "or a0,a0,a1"},
		{OpXor, rvA1, "xor a0,a0,a1"},
		{OpShl, rvA1, "sll a0,a0,a1"},
		{OpSar, rvA1, "sra a0,a0,a1"}, // arithmetic, not srl
		{OpAdd, riscvImm(5), "addi a0,a0,5"},
		{OpSub, riscvImm(5), "addi a0,a0,-5"},
		{OpAnd, riscvImm(0x7ff), "andi a0,a0,2047"},
		{OpXor, riscvImm(^uint64(0)), "not a0,a0"},
		{OpShl, riscvImm(3), "slli a0,a0,0x3"},
		{OpSar, riscvImm(63), "srai a0,a0,0x3f"},
	}
	for _, tc := range cases {
		got := riscvList(t, []Inst{{Op: tc.op, Dst: rvA0, A: rvA0, B: tc.b}}, Term{Kind: TermReturn, Value: rvA0})
		expectListing(t, got, "\t"+tc.want, "\tret")
	}
}

// TestRiscv64Division checks that div and rem are emitted bare: OpDiv's
// operands never divide by zero or overflow (Build guards them), and RV64
// div/rem never fault.
func TestRiscv64Division(t *testing.T) {
	got := riscvList(t, []Inst{{Op: OpMod, Dst: rvA0, A: rvA0, B: riscvImm(^uint64(0))}}, Term{Kind: TermReturn, Value: rvA0})
	expectListing(t, got, "\tli t2,-1", "\trem a0,a0,t2", "\tret")
	got = riscvList(t, []Inst{{Op: OpDiv, Dst: rvA2, A: rvA0, B: riscvImm(3)}}, Term{Kind: TermReturn, Value: rvA2})
	expectListing(t, got, "\tli t2,3", "\tdiv a2,a0,t2", "\tmv a0,a2", "\tret")
}

// riscvRunImmSequence evaluates the lui/addi/addiw/slli words emitted for a
// constant load into a0.
func riscvRunImmSequence(t *testing.T, words []uint32) uint64 {
	t.Helper()
	var a0 uint64
	for _, w := range words {
		if (w>>7)&31 != riscvA0 {
			t.Fatalf("word %#08x does not write a0", w)
		}
		src := uint64(0)
		if (w>>15)&31 == riscvA0 {
			src = a0
		}
		imm := uint64(int64(int32(w)) >> 20)
		switch {
		case w&0x7f == riscvOpLUI:
			a0 = uint64(int64(int32(w & 0xfffff000)))
		case w&0x707f == riscvOpOpImm:
			a0 = src + imm
		case w&0x707f == riscvOpOpImm32:
			a0 = uint64(int64(int32(src + imm)))
		case w&0xfc00707f == 0x1013:
			a0 = src << ((w >> 20) & 63)
		default:
			t.Fatalf("unexpected word %#08x in constant load", w)
		}
	}
	return a0
}

func TestRiscv64LoadImmediate(t *testing.T) {
	cases := []struct {
		value uint64
		want  []uint32 // nil: checked by evaluation only
	}{
		{7, []uint32{0x00700513}},
		{0xfffffffffffff800, []uint32{0x80000513}},     // li a0,-2048
		{0x7ffff800, []uint32{0x80000537, 0x8005051b}}, // lui a0,0x80000; addiw a0,a0,-2048
		{0x80000000, []uint32{0x00100513, 0x01f51513}}, // li a0,1; slli a0,a0,31
		{1 << 63, []uint32{0xfff00513, 0x03f51513}},    // li a0,-1; slli a0,a0,63
		{0x12345000, nil},
		{0xffffffff, nil},
		{0x7fffffffffffffff, nil},
		{0x123456789abcdef0, nil},
		{0xfedcba9876543210, nil},
		{0x8000000000000801, nil},
	}
	for _, tc := range cases {
		m := &Module{Entry: "main", Target: RISCV64, Functions: []Function{
			{Name: "main", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermExit, Value: riscvImm(0)}}}},
			{Name: "f", Blocks: []Block{{Label: "entry", Insts: []Inst{{Op: OpMov, Dst: rvA0, A: riscvImm(tc.value)}}, Term: Term{Kind: TermReturn, Value: rvA0}}}},
		}}
		code, maps, _, _, _, err := encodeRiscv64Module(m)
		if err != nil {
			t.Fatalf("%#x: %v", tc.value, err)
		}
		f := maps[1]
		var words []uint32
		for off := f.Start; off < f.End-4; off += 4 { // all but ret
			words = append(words, binary.LittleEndian.Uint32(code[off:]))
		}
		if tc.want != nil && len(words) != len(tc.want) {
			t.Fatalf("%#x: %d words, want %d", tc.value, len(words), len(tc.want))
		}
		for i, w := range tc.want {
			if words[i] != w {
				t.Fatalf("%#x: word %d = %#08x, want %#08x", tc.value, i, words[i], w)
			}
		}
		if got := riscvRunImmSequence(t, words); got != tc.value {
			t.Fatalf("constant load of %#x produces %#x", tc.value, got)
		}
	}
}

func TestRiscv64SetSequences(t *testing.T) {
	cases := []struct {
		name string
		inst Inst
		want []string
	}{
		{"lt-imm", Inst{Op: OpSetLt, Dst: rvA0, A: rvA0, B: riscvImm(3)}, []string{"\tli t2,3", "\tslt a0,a0,t2"}},
		// Comparing with zero reads x0 and skips the xor.
		{"eq-zero", Inst{Op: OpSetEq, Dst: rvA0, A: rvA1, B: riscvImm(0)}, []string{"\tseqz a0,a1"}},
		{"ne-slot", Inst{Op: OpSetNe, Dst: riscvSlot(0), A: rvA0, B: rvA1}, []string{"\txor t0,a0,a1", "\tsnez t0,t0", "\tsd t0,0(sp)"}},
		{"le-slot", Inst{Op: OpSetLe, Dst: riscvSlot(0), A: rvA0, B: rvA1}, []string{"\tslt t0,a1,a0", "\txori t0,t0,1", "\tsd t0,0(sp)"}},
		{"ge-reg", Inst{Op: OpSetGe, Dst: rvA0, A: rvA0, B: rvA1}, []string{"\tslt a0,a0,a1", "\txori a0,a0,1"}},
	}
	for _, tc := range cases {
		got := riscvList(t, []Inst{tc.inst}, Term{Kind: TermReturn, Value: rvA0})
		var want []string
		if tc.inst.Dst.Kind == StackSlot {
			want = append(append([]string{"\taddi sp,sp,-16", ".Lf.0:"}, tc.want...), "\taddi sp,sp,16", "\tret")
		} else {
			want = append(tc.want, "\tret")
		}
		expectListing(t, got, want...)
	}
}

func TestRiscv64SelectSequences(t *testing.T) {
	// The mask form: t0 is all ones when the predicate holds, and
	// dst = d ^ ((c ^ d) & t0), dst written last so it may alias any
	// operand.
	got := riscvList(t, []Inst{{Op: OpSelect, Dst: rvA0, A: rvA1, Cmp: CondNZ, C: rvA2, D: rvA0}}, Term{Kind: TermReturn, Value: rvA0})
	expectListing(t, got,
		"\tsnez t0,a1", "\tneg t0,t0", "\txor t1,a2,a0", "\tand t1,t1,t0", "\txor a0,t1,a0", "\tret")
	got = riscvList(t, []Inst{{Op: OpSelect, Dst: rvA1, A: rvA0, B: riscvImm(5), Cmp: CondLt, C: rvA1, D: rvA2}}, Term{Kind: TermReturn, Value: rvA1})
	expectListing(t, got,
		"\tli t2,5", "\tslt t0,a0,t2", "\tneg t0,t0", "\txor t1,a1,a2", "\tand t1,t1,t0", "\txor a1,t1,a2", "\tmv a0,a1", "\tret")
}

func TestRiscv64Branches(t *testing.T) {
	ret := Term{Kind: TermReturn, Value: rvA0}
	cases := []struct {
		name  string
		term  Term
		order []string
		want  []string
	}{
		{
			// Then falls through, so Le inverts to Gt and swaps onto blt.
			"le-then-next",
			Term{Kind: TermIf, Cmp: CondLe, A: rvA0, B: riscvImm(5), Then: "then", Else: "else"},
			[]string{"then", "else"},
			[]string{"\tli t1,5", "\tblt t1,a0,.Lf.2"},
		},
		{
			// Else falls through: Gt swaps onto blt.
			"gt-else-next",
			Term{Kind: TermIf, Cmp: CondGt, A: rvA0, B: rvA1, Then: "then", Else: "else"},
			[]string{"else", "then"},
			[]string{"\tblt a1,a0,.Lf.2"},
		},
		{
			"nz-then-next",
			Term{Kind: TermIf, Cmp: CondNZ, A: rvA1, Then: "then", Else: "else"},
			[]string{"then", "else"},
			[]string{"\tbeqz a1,.Lf.2"},
		},
		{
			"ge-no-fallthrough",
			Term{Kind: TermIf, Cmp: CondGe, A: rvA0, B: rvA1, Then: "then", Else: "else"},
			[]string{"mid", "then", "else"},
			[]string{"\tbge a0,a1,.Lf.2", "\tj .Lf.3"},
		},
		{
			"static-jump",
			Term{Kind: TermIf, Cmp: CondLt, A: riscvImm(3), B: riscvImm(4), Then: "then", Else: "else"},
			[]string{"else", "then"},
			[]string{"\tj .Lf.2"},
		},
	}
	for _, tc := range cases {
		blocks := []Block{{Label: "entry", Term: tc.term}}
		for _, label := range tc.order {
			blocks = append(blocks, Block{Label: label, Term: ret})
		}
		got := listFunction(t, RISCV64, Function{Blocks: blocks})
		want := tc.want
		for i := range tc.order {
			want = append(want, ".Lf."+string(rune('1'+i))+":", "\tret")
		}
		expectListing(t, got, want...)
	}
}

func TestRiscv64RelaxesBranches(t *testing.T) {
	for _, tc := range []struct {
		count int
		value uint64
		width int
	}{
		{1021, 1, 4},
		{1023, 1, 8},
		{1 << 16, 0x123456789abcdef0, 12},
	} {
		pad := make([]Inst, tc.count)
		for i := range pad {
			pad[i] = Inst{Op: OpMov, Dst: rvA1, A: riscvImm(tc.value)}
		}
		m := &Module{Target: RISCV64, Functions: []Function{{Name: "loop", Blocks: []Block{
			{Label: "head", Term: Term{Kind: TermIf, Cmp: CondNZ, A: rvA0, Then: "exit", Else: "body"}},
			{Label: "body", Insts: pad, Term: Term{Kind: TermIf, Cmp: CondNZ, A: rvA1, Then: "head", Else: "exit"}},
			{Label: "exit", Term: Term{Kind: TermReturn, Value: rvA0}},
		}}}}
		code, maps, _, _, _, err := encodeRiscv64Module(m)
		if err != nil {
			t.Fatal(err)
		}
		fm := maps[0]
		head, body, exit := fm.BlockStarts[0], fm.BlockStarts[1], fm.BlockStarts[2]
		if body-head != tc.width {
			t.Fatalf("%d moves: branch width %d, want %d", tc.count, body-head, tc.width)
		}
		for _, edge := range [][2]int{{head, exit}, {exit - tc.width, head}} {
			at, target := edge[0], edge[1]
			var decoder machineDecoder
			ins, err := decoder.decodeRiscv(code, at, at+tc.width)
			if err != nil {
				t.Fatal(err)
			}
			if tc.width == 4 {
				if !ins[0].hasTo || ins[0].target != target || rvF3(ins[0].rv.Enc) != riscvF3BNE {
					t.Fatalf("wrong short branch at %d: %v", at, ins[0].rv)
				}
				continue
			}
			if !ins[0].hasTo || ins[0].target != at+tc.width || rvF3(ins[0].rv.Enc) != riscvF3BEQ || !ins[1].jump || ins[1].target != target {
				t.Fatalf("wrong long branch at %d: %v, %v, target %d", at, ins[0].rv, ins[1].rv, ins[1].target)
			}
			l := riscvLifter{fm: fm, rf: &riscvRegFile}
			term, err := l.block(ins[1:], "")
			if err != nil || term.Kind != TermBranch || term.Then != liftLabel(target) {
				t.Fatalf("jump at %d: %v, %v", at+4, term, err)
			}
		}
	}
}

func TestRiscv64CallRelocation(t *testing.T) {
	m := &Module{
		Entry: "main",
		Functions: []Function{
			{
				Name: "main",
				Blocks: []Block{{
					Label: "entry",
					Insts: []Inst{
						{Op: OpCall, Dst: rvA0, Target: "work", Args: []Value{riscvImm(7)}},
					},
					Term: Term{Kind: TermExit, Value: rvA0},
				}},
			},
			{
				Name: "work", Params: make([]Class, 1),
				Blocks: []Block{{
					Label: "entry",
					Term:  Term{Kind: TermReturn, Value: rvA0},
				}},
			},
		},
	}
	code, maps, _, _, _, err := encodeRiscv64Module(m)
	if err != nil {
		t.Fatal(err)
	}
	auipcIdx, jalrIdx := -1, -1
	for i := 0; i < len(code)/4; i++ {
		w := binary.LittleEndian.Uint32(code[4*i:])
		if w&0x7f == 0x17 && (w>>7)&0x1f == 1 {
			auipcIdx = i
		}
		if w&0x7f == 0x67 && (w>>7)&0x1f == 1 {
			jalrIdx = i
			break
		}
	}
	if auipcIdx < 0 || jalrIdx != auipcIdx+1 {
		t.Fatalf("missing auipc/jalr call pair (%d, %d)", auipcIdx, jalrIdx)
	}
	rel := riscvDecodePCRel(binary.LittleEndian.Uint32(code[4*auipcIdx:]), binary.LittleEndian.Uint32(code[4*jalrIdx:]))
	if int(rel)+4*auipcIdx != maps[1].Start {
		t.Fatalf("call lands at %d, work starts at %d", int(rel)+4*auipcIdx, maps[1].Start)
	}
}

// TestRiscv64CalleeSavedAndParallelMoves: a function writing callee-saved
// registers saves them (and ra when it calls); parameters and call
// arguments move as parallel copies, breaking the a0 ↔ a1 cycle through t2.
func TestRiscv64CalleeSavedAndParallelMoves(t *testing.T) {
	got := listFunction(t, RISCV64, Function{Params: make([]Class, 2), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: rvA0, B: riscvImm(0)},
			{Op: OpLoadParam, Dst: rvS1, B: riscvImm(1)},
			{Op: OpCall, Dst: rvA0, Target: "f", Args: []Value{rvS1, rvA0}},
			{Op: OpAdd, Dst: rvA0, A: rvA0, B: rvS1},
		},
		Term: Term{Kind: TermReturn, Value: rvA0},
	}}})
	expectListing(t, got,
		"\taddi sp,sp,-16",
		"\tsd s1,0(sp)",
		"\tsd ra,8(sp)",
		"\tmv s1,a1",
		".Lf.0:",
		"\tmv a1,a0",
		"\tmv a0,s1",
		"\tcall f",
		"\tadd a0,a0,s1",
		"\tld s1,0(sp)",
		"\tld ra,8(sp)",
		"\taddi sp,sp,16",
		"\tret")
	got = listFunction(t, RISCV64, Function{Params: make([]Class, 2), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: rvA1, B: riscvImm(0)},
			{Op: OpLoadParam, Dst: rvA0, B: riscvImm(1)},
		},
		Term: Term{Kind: TermReturn, Value: rvA1},
	}}})
	expectListing(t, got, "\tmv t2,a0", "\tmv a0,a1", "\tmv a1,t2", ".Lf.0:", "\tmv a0,a1", "\tret")
}

func TestRiscv64SpillSlotAddressing(t *testing.T) {
	got := riscvList(t, []Inst{{Op: OpMov, Dst: riscvSlot(8), A: riscvImm(42)}}, Term{Kind: TermReturn, Value: riscvSlot(8)})
	expectListing(t, got, "\taddi sp,sp,-16", ".Lf.0:", "\tli t0,42", "\tsd t0,8(sp)", "\tld a0,8(sp)", "\taddi sp,sp,16", "\tret")
}

func TestRiscv64RejectsPhi(t *testing.T) {
	m := &Module{Entry: "main", Target: RISCV64, Functions: []Function{{Name: "main", Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{{Op: OpPhi, Dst: rvA0, Phi: []PhiArg{{Pred: "entry", Value: riscvImm(1)}}}},
		Term:  Term{Kind: TermReturn, Value: rvA0},
	}}}}}
	if _, _, _, _, _, err := encodeRiscv64Module(m); err == nil {
		t.Fatal("phi instruction encoded without error")
	}
}
