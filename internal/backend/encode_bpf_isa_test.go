package backend

import (
	"bytes"
	"encoding/binary"
	"strings"
	"testing"
)

// Expected byte sequences below were produced with
// `llvm-mc -triple=bpfel -mcpu=v4 -show-encoding`.

func bpfTestImm(v uint64) Value { return Value{Kind: Immediate, Imm: v} }

// bpfTestReg names the registers the expected encodings use: 0 → r0,
// 1 → r7, 2 → r1, 3 → r2 (colors are register numbers).
func bpfTestReg(id int) Value  { return Value{Kind: VReg, ID: [...]int{bpfR0, bpfR7, bpfR1, bpfR2}[id]} }
func bpfTestSlot(id int) Value { return Value{Kind: StackSlot, ID: id} }

func bpfTestExit(label string, code uint64) Block {
	return Block{Label: label, Term: Term{Kind: TermExit, Value: bpfTestImm(code)}}
}

func bpfTestWord(t *testing.T, code []byte, index int) uint64 {
	t.Helper()
	if (index+1)*8 > len(code) {
		t.Fatalf("word %d out of range", index)
	}
	return binary.LittleEndian.Uint64(code[index*8:])
}

func bpfTestEncode(t *testing.T, blocks ...Block) []byte {
	t.Helper()
	code, _, _, _, _, err := encodeBPFModule(&Module{
		Entry: "main", Target: BPF,
		Functions: []Function{{Name: "main", Blocks: blocks}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return code
}

func bpfTestExpect(t *testing.T, got []byte, want ...[]byte) {
	t.Helper()
	if expected := bytes.Join(want, nil); !bytes.Equal(got, expected) {
		t.Fatalf("code mismatch\n got % x\nwant % x", got, expected)
	}
}

var (
	bpfTestExitInsn = []byte{0x95, 0, 0, 0, 0, 0, 0, 0}
	bpfTestMovR0x1  = []byte{0xb7, 0x00, 0, 0, 0x01, 0, 0, 0} // r0 = 1
	bpfTestMovR0x2  = []byte{0xb7, 0x00, 0, 0, 0x02, 0, 0, 0} // r0 = 2
	bpfTestMovR0x3  = []byte{0xb7, 0x00, 0, 0, 0x03, 0, 0, 0} // r0 = 3
)

func TestBPFEncodeExitConstant(t *testing.T) {
	code := bpfTestEncode(t, bpfTestExit("entry", 7))
	bpfTestExpect(t, code,
		[]byte{0xb7, 0x00, 0, 0, 0x07, 0, 0, 0}, // r0 = 7
		bpfTestExitInsn,
	)
}

func TestBPFEncodeWideImmediateUsesLDDW(t *testing.T) {
	code := bpfTestEncode(t, bpfTestExit("entry", 0x1_0000_0000))
	bpfTestExpect(t, code,
		[]byte{0x18, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x01, 0, 0, 0}, // r0 = 0x100000000 ll
		bpfTestExitInsn,
	)
}

// The pseudo-call form matches clang -target bpf output for a __noinline
// subprogram (llvm-objdump: `85 10 00 00 02 00 00 00  call 0x2`).
func TestBPFEncodeCallPatchesRelativePseudoCall(t *testing.T) {
	m := &Module{
		Entry: "main", Target: BPF,
		Functions: []Function{
			{Name: "worker", Blocks: []Block{{
				Label: "entry",
				Term:  Term{Kind: TermReturn, Value: bpfTestImm(1)},
			}}},
			{Name: "main", Blocks: []Block{{
				Label: "entry",
				Insts: []Inst{
					{Op: OpCall, Dst: bpfTestReg(0), Target: "worker", Args: []Value{bpfTestImm(0)}},
					{Op: OpAdd, Dst: bpfTestReg(0), A: bpfTestReg(0), B: bpfTestImm(3)},
				},
				Term: Term{Kind: TermExit, Value: bpfTestReg(0)},
			}}},
		},
	}
	code, _, _, _, _, err := encodeBPFModule(m)
	if err != nil {
		t.Fatal(err)
	}
	bpfTestExpect(t, code,
		[]byte{0xb7, 0x01, 0, 0, 0, 0, 0, 0}, // r1 = 0
		[]byte{0x85, 0x10, 0, 0, 2, 0, 0, 0}, // call +2 (src=BPF_PSEUDO_CALL; worker at insn 4)
		[]byte{0x07, 0x00, 0, 0, 3, 0, 0, 0}, // r0 += 3
		bpfTestExitInsn,
		bpfTestMovR0x1, // worker
		bpfTestExitInsn,
	)
}

func TestBPFEncodeFusedCompareBranchFallsThroughToThen(t *testing.T) {
	code := bpfTestEncode(t,
		Block{
			Label: "entry",
			Insts: []Inst{{Op: OpMov, Dst: bpfTestReg(0), A: bpfTestImm(3)}},
			Term:  Term{Kind: TermIf, Cmp: CondLt, A: bpfTestReg(0), B: bpfTestImm(5), Then: "small", Else: "big"},
		},
		bpfTestExit("small", 1),
		bpfTestExit("big", 2),
	)
	bpfTestExpect(t, code,
		bpfTestMovR0x3,
		[]byte{0x75, 0x00, 0x02, 0x00, 0x05, 0, 0, 0}, // if r0 s>= 5 goto +2
		bpfTestMovR0x1,
		bpfTestExitInsn,
		bpfTestMovR0x2,
		bpfTestExitInsn,
	)
}

func TestBPFEncodeFusedCompareBranchSwapsImmediateOperand(t *testing.T) {
	code := bpfTestEncode(t,
		Block{
			Label: "entry",
			Insts: []Inst{{Op: OpMov, Dst: bpfTestReg(2), A: bpfTestImm(3)}},
			Term:  Term{Kind: TermIf, Cmp: CondGt, A: bpfTestImm(5), B: bpfTestReg(2), Then: "then", Else: "else"},
		},
		bpfTestExit("mid", 3),
		bpfTestExit("then", 1),
		bpfTestExit("else", 2),
	)
	bpfTestExpect(t, code,
		[]byte{0xb7, 0x01, 0, 0, 0x03, 0, 0, 0},       // r1 = 3
		[]byte{0xc5, 0x01, 0x03, 0x00, 0x05, 0, 0, 0}, // if r1 s< 5 goto +3
		[]byte{0x05, 0x00, 0x04, 0x00, 0, 0, 0, 0},    // goto +4
		bpfTestMovR0x3,
		bpfTestExitInsn,
		bpfTestMovR0x1,
		bpfTestExitInsn,
		bpfTestMovR0x2,
		bpfTestExitInsn,
	)
}

func TestBPFEncodeNonZeroBranchFromSpillSlot(t *testing.T) {
	code := bpfTestEncode(t,
		Block{
			Label: "entry",
			Insts: []Inst{{Op: OpMov, Dst: bpfTestReg(0), A: bpfTestSlot(8)}},
			Term:  Term{Kind: TermIf, Cmp: CondNZ, A: bpfTestReg(0), Then: "yes", Else: "no"},
		},
		bpfTestExit("yes", 1),
		bpfTestExit("no", 2),
	)
	bpfTestExpect(t, code,
		[]byte{0x79, 0xa0, 0xf0, 0xff, 0, 0, 0, 0},    // r0 = *(u64 *)(r10 - 16)
		[]byte{0x15, 0x00, 0x02, 0x00, 0x00, 0, 0, 0}, // if r0 == 0 goto +2
		bpfTestMovR0x1,
		bpfTestExitInsn,
		bpfTestMovR0x2,
		bpfTestExitInsn,
	)
}

func TestBPFEncodeStaticBranchOnImmediates(t *testing.T) {
	code := bpfTestEncode(t,
		Block{
			Label: "entry",
			Term:  Term{Kind: TermIf, Cmp: CondEq, A: bpfTestImm(1), B: bpfTestImm(1), Then: "taken", Else: "skipped"},
		},
		bpfTestExit("skipped", 2),
		bpfTestExit("taken", 1),
	)
	bpfTestExpect(t, code,
		[]byte{0x05, 0x00, 0x02, 0x00, 0, 0, 0, 0}, // goto +2
		bpfTestMovR0x2,
		bpfTestExitInsn,
		bpfTestMovR0x1,
		bpfTestExitInsn,
	)
}

func TestBPFEncodeArithmeticShiftRight(t *testing.T) {
	code := bpfTestEncode(t, Block{
		Label: "entry",
		Insts: []Inst{
			{Op: OpMov, Dst: bpfTestReg(1), A: bpfTestImm(9)},
			{Op: OpMov, Dst: bpfTestReg(2), A: bpfTestImm(2)},
			{Op: OpSar, Dst: bpfTestReg(2), A: bpfTestReg(2), B: bpfTestImm(3)},
			{Op: OpMov, Dst: bpfTestReg(0), A: bpfTestReg(2)},
			// B aliases Dst, so the shift is computed in r5.
			{Op: OpSar, Dst: bpfTestReg(0), A: bpfTestReg(1), B: bpfTestReg(0)},
		},
		Term: Term{Kind: TermExit, Value: bpfTestReg(0)},
	})
	bpfTestExpect(t, code,
		[]byte{0xb7, 0x07, 0, 0, 0x09, 0, 0, 0}, // r7 = 9
		[]byte{0xb7, 0x01, 0, 0, 0x02, 0, 0, 0}, // r1 = 2
		[]byte{0xc7, 0x01, 0, 0, 0x03, 0, 0, 0}, // r1 s>>= 3
		[]byte{0xbf, 0x10, 0, 0, 0, 0, 0, 0},    // r0 = r1
		[]byte{0xbf, 0x75, 0, 0, 0, 0, 0, 0},    // r5 = r7
		[]byte{0xcf, 0x05, 0, 0, 0, 0, 0, 0},    // r5 s>>= r0
		[]byte{0xbf, 0x50, 0, 0, 0, 0, 0, 0},    // r0 = r5
		bpfTestExitInsn,
	)
}

func TestBPFEncodeSignedDivision(t *testing.T) {
	code := bpfTestEncode(t, Block{
		Label: "entry",
		Insts: []Inst{
			{Op: OpMov, Dst: bpfTestReg(2), A: bpfTestImm(5)},
			{Op: OpMov, Dst: bpfTestReg(3), A: bpfTestImm(2)},
			{Op: OpDiv, Dst: bpfTestReg(2), A: bpfTestReg(2), B: bpfTestReg(3)},
			{Op: OpMod, Dst: bpfTestReg(2), A: bpfTestReg(2), B: bpfTestImm(5)},
		},
		Term: Term{Kind: TermExit, Value: bpfTestReg(2)},
	})
	bpfTestExpect(t, code,
		[]byte{0xb7, 0x01, 0, 0, 0x05, 0, 0, 0},       // r1 = 5
		[]byte{0xb7, 0x02, 0, 0, 0x02, 0, 0, 0},       // r2 = 2
		[]byte{0x3f, 0x21, 0x01, 0x00, 0, 0, 0, 0},    // r1 s/= r2
		[]byte{0x97, 0x01, 0x01, 0x00, 0x05, 0, 0, 0}, // r1 s%= 5
		[]byte{0xbf, 0x10, 0, 0, 0, 0, 0, 0},          // r0 = r1
		bpfTestExitInsn,
	)
}

func TestBPFEncodeSignedSetLess(t *testing.T) {
	code := bpfTestEncode(t, Block{
		Label: "entry",
		Insts: []Inst{
			{Op: OpMov, Dst: bpfTestReg(2), A: bpfTestImm(4)},
			{Op: OpSetLt, Dst: bpfTestReg(2), A: bpfTestSlot(0), B: bpfTestReg(2)},
		},
		Term: Term{Kind: TermExit, Value: bpfTestReg(2)},
	})
	bpfTestExpect(t, code,
		[]byte{0xb7, 0x01, 0, 0, 0x04, 0, 0, 0},    // r1 = 4
		[]byte{0x79, 0xa4, 0xf8, 0xff, 0, 0, 0, 0}, // r4 = *(u64 *)(r10 - 8)
		[]byte{0xcd, 0x14, 0x02, 0x00, 0, 0, 0, 0}, // if r4 s< r1 goto +2
		[]byte{0xb7, 0x01, 0, 0, 0, 0, 0, 0},       // r1 = 0
		[]byte{0x05, 0x00, 0x01, 0x00, 0, 0, 0, 0}, // goto +1
		[]byte{0xb7, 0x01, 0, 0, 0x01, 0, 0, 0},    // r1 = 1
		[]byte{0xbf, 0x10, 0, 0, 0, 0, 0, 0},       // r0 = r1
		bpfTestExitInsn,
	)
	if got := bpfTestWord(t, code, 2); byte(got) != bpfJSLT|bpfX {
		t.Fatalf("SetLt must use the signed JSLT, got %#x", got)
	}
}

func TestBPFEncodeSelectNonZeroWithDstAliasingTrueArm(t *testing.T) {
	code := bpfTestEncode(t, Block{
		Label: "entry",
		Insts: []Inst{
			{Op: OpSelect, Cmp: CondNZ, Dst: bpfTestReg(2), A: bpfTestReg(3), C: bpfTestReg(2), D: bpfTestImm(7)},
		},
		Term: Term{Kind: TermExit, Value: bpfTestReg(2)},
	})
	bpfTestExpect(t, code,
		[]byte{0x55, 0x02, 0x01, 0x00, 0, 0, 0, 0}, // if r2 != 0 goto +1
		[]byte{0xb7, 0x01, 0, 0, 0x07, 0, 0, 0},    // r1 = 7
		[]byte{0xbf, 0x10, 0, 0, 0, 0, 0, 0},       // r0 = r1
		bpfTestExitInsn,
	)
}

func TestBPFEncodeSelectDstAliasingFalseArmInvertsCompare(t *testing.T) {
	code := bpfTestEncode(t, Block{
		Label: "entry",
		Insts: []Inst{
			{Op: OpSelect, Cmp: CondLt, Dst: bpfTestReg(2), A: bpfTestSlot(0), B: bpfTestImm(5), C: bpfTestImm(1), D: bpfTestReg(2)},
		},
		Term: Term{Kind: TermExit, Value: bpfTestReg(2)},
	})
	bpfTestExpect(t, code,
		[]byte{0x79, 0xa4, 0xf8, 0xff, 0, 0, 0, 0},    // r4 = *(u64 *)(r10 - 8)
		[]byte{0x75, 0x04, 0x01, 0x00, 0x05, 0, 0, 0}, // if r4 s>= 5 goto +1
		[]byte{0xb7, 0x01, 0, 0, 0x01, 0, 0, 0},       // r1 = 1
		[]byte{0xbf, 0x10, 0, 0, 0, 0, 0, 0},          // r0 = r1
		bpfTestExitInsn,
	)
}

func TestBPFEncodeSelectSignedCompareBothArms(t *testing.T) {
	code := bpfTestEncode(t, Block{
		Label: "entry",
		Insts: []Inst{
			{Op: OpSelect, Cmp: CondGt, Dst: bpfTestReg(0), A: bpfTestReg(2), B: bpfTestReg(3), C: bpfTestImm(3), D: bpfTestSlot(8)},
		},
		Term: Term{Kind: TermExit, Value: bpfTestReg(0)},
	})
	bpfTestExpect(t, code,
		[]byte{0x6d, 0x21, 0x02, 0x00, 0, 0, 0, 0}, // if r1 s> r2 goto +2
		[]byte{0x79, 0xa0, 0xf0, 0xff, 0, 0, 0, 0}, // r0 = *(u64 *)(r10 - 16)
		[]byte{0x05, 0x00, 0x01, 0x00, 0, 0, 0, 0}, // goto +1
		bpfTestMovR0x3, // r0 = 3
		bpfTestExitInsn,
	)
}

func TestBPFEncodeRejectsPhi(t *testing.T) {
	_, _, _, _, _, err := encodeBPFModule(&Module{
		Entry: "main", Target: BPF,
		Functions: []Function{{Name: "main", Blocks: []Block{{
			Label: "entry",
			Insts: []Inst{{Op: OpPhi, Dst: bpfTestReg(0), Phi: []PhiArg{{Pred: "entry", Value: bpfTestImm(1)}}}},
			Term:  Term{Kind: TermExit, Value: bpfTestReg(0)},
		}}}},
	})
	if err == nil || !strings.Contains(err.Error(), "phi") {
		t.Fatalf("want phi rejection, got %v", err)
	}
}

// TestBPFEncodeCallBreaksArgumentCycle: arguments move into r1–r5 as one
// parallel copy; a cycle (r1 ↔ r2) is broken by parking r1 in r0, which
// the call clobbers anyway, never by xor exchanges: the verifier rejects
// xor on a context or map pointer.
func TestBPFEncodeCallBreaksArgumentCycle(t *testing.T) {
	code, _, _, _, _, err := encodeBPFModule(&Module{Entry: "main", Target: BPF, Functions: []Function{
		{Name: "main", Blocks: []Block{{Label: "entry", Insts: []Inst{
			{Op: OpCall, Dst: bpfTestReg(0), Target: "worker", Args: []Value{bpfTestReg(3), bpfTestReg(2), bpfTestImm(7)}},
		}, Term: Term{Kind: TermExit, Value: bpfTestReg(0)}}}},
		{Name: "worker", Params: []Class{ClassInt, ClassInt, ClassInt}, Result: ClassInt,
			Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: bpfTestImm(0)}}}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	bpfTestExpect(t, code,
		[]byte{0xb7, 0x03, 0, 0, 0x07, 0, 0, 0}, // r3 = 7
		[]byte{0xbf, 0x10, 0, 0, 0, 0, 0, 0},    // r0 = r1
		[]byte{0xbf, 0x21, 0, 0, 0, 0, 0, 0},    // r1 = r2
		[]byte{0xbf, 0x02, 0, 0, 0, 0, 0, 0},    // r2 = r0
		[]byte{0x85, 0x10, 0, 0, 0x01, 0, 0, 0}, // call worker (pc-relative +1)
		bpfTestExitInsn,
		[]byte{0xb7, 0x00, 0, 0, 0, 0, 0, 0}, // worker: r0 = 0
		bpfTestExitInsn,
	)
}
