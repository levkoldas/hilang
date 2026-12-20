package backend

import (
	"encoding/binary"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func armWordAt(t *testing.T, code []byte, word int) uint32 {
	t.Helper()
	at := word * 4
	if at+4 > len(code) {
		t.Fatalf("word %d out of range (code has %d words)", word, len(code)/4)
	}
	return binary.LittleEndian.Uint32(code[at:])
}

// armX is machine register x<n> as an allocated operand (colors are
// hardware register numbers).
func armX(n int) Value            { return Value{Kind: VReg, ID: n} }
func armImmediate(v uint64) Value { return Value{Kind: Immediate, Imm: v} }
func armStackSlot(id int) Value   { return Value{Kind: StackSlot, ID: id} }

// listFunction encodes fn (named "f") beside a trivial entry and returns
// the listing lines of f after its label: instructions indented by a
// tab, local labels flush left.
func listFunction(t *testing.T, target Target, fn Function) []string {
	t.Helper()
	fn.Name = "f"
	m := &Module{Entry: "main", Target: target, Functions: []Function{
		{Name: "main", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermExit, Value: armImmediate(0)}}}},
		fn,
	}}
	obj, err := EncodeObject(m)
	if err != nil {
		t.Fatal(err)
	}
	text, err := Listing(obj.Target, obj.Text, obj.Funcs, obj.Relocs)
	if err != nil {
		t.Fatal(err)
	}
	_, body, ok := strings.Cut(text, "\nf:\n")
	if !ok {
		t.Fatalf("no f in\n%s", text)
	}
	body, _, _ = strings.Cut(body, "\n\n")
	return strings.Split(strings.TrimRight(body, "\n"), "\n")
}

func expectListing(t *testing.T, got []string, want ...string) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}

func TestEncodeArm64ModuleEntryFirstAndCallPatch(t *testing.T) {
	m := &Module{
		Entry:  "entry",
		Target: AArch64,
		Functions: []Function{
			{
				Name: "worker", Params: make([]Class, 1),
				Blocks: []Block{{
					Label: "start",
					Insts: []Inst{
						{Op: OpAdd, Dst: armX(1), A: armX(0), B: armX(2)},
					},
					Term: Term{Kind: TermReturn, Value: armX(1)},
				}},
			},
			{
				Name: "entry",
				Blocks: []Block{{
					Label: "entry",
					Insts: []Inst{
						{Op: OpCall, Dst: armX(0), Args: []Value{armX(0)}, Target: "worker"},
					},
					Term: Term{Kind: TermExit, Value: armX(0)},
				}},
			},
		},
	}
	obj, err := EncodeObject(m)
	if err != nil {
		t.Fatal(err)
	}
	if obj.Funcs[0].Name != "entry" || obj.Funcs[0].Start != 0 {
		t.Fatalf("entry not first: %+v", obj.Funcs)
	}
	text, err := Listing(obj.Target, obj.Text, obj.Funcs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, "\tbl worker\n") || !strings.Contains(text, "\tadd x1, x0, x2\n") {
		t.Fatalf("listing:\n%s", text)
	}
}

func TestEncodeArm64TermIf(t *testing.T) {
	exit := func(label string, code uint64) Block {
		return Block{Label: label, Term: Term{Kind: TermExit, Value: armImmediate(code)}}
	}
	tests := []struct {
		name   string
		term   Term
		layout []Block // blocks after the first, in physical order
		want   []string
	}{
		{
			name:   "cmp then falls through",
			term:   Term{Kind: TermIf, Cmp: CondLt, A: armX(0), B: armX(1), Then: "then", Else: "else"},
			layout: []Block{exit("then", 1), exit("else", 0)},
			want:   []string{"\tcmp x0, x1", "\tb.ge .Lf.2"},
		},
		{
			name:   "cmp else falls through",
			term:   Term{Kind: TermIf, Cmp: CondLt, A: armX(0), B: armX(1), Then: "then", Else: "else"},
			layout: []Block{exit("else", 0), exit("then", 1)},
			want:   []string{"\tcmp x0, x1", "\tb.lt .Lf.2"},
		},
		{
			name:   "nonzero test",
			term:   Term{Kind: TermIf, Cmp: CondNZ, A: armX(0), Then: "then", Else: "else"},
			layout: []Block{exit("then", 1), exit("else", 0)},
			want:   []string{"\tcbz x0, .Lf.2"},
		},
		{
			name:   "equality with zero",
			term:   Term{Kind: TermIf, Cmp: CondEq, A: armImmediate(0), B: armX(1), Then: "then", Else: "else"},
			layout: []Block{exit("then", 1), exit("else", 0)},
			want:   []string{"\tcbnz x1, .Lf.2"},
		},
		{
			name:   "static outcome",
			term:   Term{Kind: TermIf, Cmp: CondLt, A: armImmediate(1), B: armImmediate(2), Then: "then", Else: "else"},
			layout: []Block{exit("then", 1), exit("else", 0)},
			want:   nil,
		},
		{
			name:   "neither target next, immediate compare",
			term:   Term{Kind: TermIf, Cmp: CondGe, A: armX(0), B: armImmediate(7), Then: "then", Else: "else"},
			layout: []Block{exit("mid", 2), exit("then", 1), exit("else", 0)},
			want:   []string{"\tcmp x0, #0x7", "\tb.ge .Lf.2", "\tb .Lf.3"},
		},
		{
			name:   "negative immediate compares with cmn",
			term:   Term{Kind: TermIf, Cmp: CondLt, A: armX(0), B: armImmediate(^uint64(4)), Then: "then", Else: "else"},
			layout: []Block{exit("then", 1), exit("else", 0)},
			want:   []string{"\tcmn x0, #0x5", "\tb.ge .Lf.2"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			blocks := append([]Block{{Label: "first", Term: tc.term}}, tc.layout...)
			got := listFunction(t, AArch64, Function{Blocks: blocks})
			want := tc.want
			for i, blk := range tc.layout {
				want = append(want, fmt.Sprintf(".Lf.%d:", i+1), fmt.Sprintf("\tmov x0, #%#x", blk.Term.Value.Imm), "\tmov x8, #0x5e", "\tsvc #0x0", "\tbrk #0x0")
			}
			if tc.want == nil {
				want = want[1:] // the first block is empty: the next one starts f
			}
			expectListing(t, got, want...)
		})
	}
}

func TestEncodeArm64ImmediateForms(t *testing.T) {
	got := listFunction(t, AArch64, Function{Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpSar, Dst: armX(1), A: armX(0), B: armX(2)},
			{Op: OpSar, Dst: armX(3), A: armX(1), B: armImmediate(5)},
			{Op: OpShl, Dst: armX(3), A: armX(3), B: armImmediate(3)},
			{Op: OpAdd, Dst: armX(3), A: armX(3), B: armImmediate(4095)},
			{Op: OpAdd, Dst: armX(3), A: armX(3), B: armImmediate(^uint64(0))},
			{Op: OpSub, Dst: armX(3), A: armX(3), B: armImmediate(0x5000)},
			{Op: OpAnd, Dst: armX(3), A: armX(3), B: armImmediate(0xff00ff00ff00ff00)},
			{Op: OpXor, Dst: armX(3), A: armImmediate(0x5555555555555555), B: armX(3)},
			{Op: OpOr, Dst: armX(3), A: armX(3), B: armImmediate(0x1234)},
			{Op: OpSetLt, Dst: armX(0), A: armX(1), B: armImmediate(5)},
			{Op: OpAdd, Dst: armX(0), A: armX(0), B: armX(3)},
		},
		Term: Term{Kind: TermReturn, Value: armX(0)},
	}}})
	expectListing(t, got,
		"\tasr x1, x0, x2",
		"\tasr x3, x1, #5",
		"\tlsl x3, x3, #3",
		"\tadd x3, x3, #0xfff",
		"\tsub x3, x3, #0x1",
		"\tsub x3, x3, #0x5, lsl #12",
		"\tand x3, x3, #0xff00ff00ff00ff00",
		"\teor x3, x3, #0x5555555555555555",
		"\tmov x17, #0x1234",
		"\torr x3, x3, x17",
		"\tcmp x1, #0x5",
		"\tcset w0, lt",
		"\tadd x0, x0, x3",
		"\tret")
}

func TestEncodeArm64MovImmediates(t *testing.T) {
	cases := map[uint64][]string{
		0:                  {"\tmov x0, #0x0"},
		^uint64(0):         {"\tmov x0, #0xffffffffffffffff"},
		^uint64(0x1234):    {"\tmov x0, #0xffffffffffffedcb"},
		0x5555555555555555: {"\tmov x0, #0x5555555555555555"},
		0x12340000ffff:     {"\tmov x0, #0xffff", "\tmovk x0, #0x1234, lsl #32"},
		0xffff1234ffff5678: {"\tmov x0, #0xffffffffffff5678", "\tmovk x0, #0x1234, lsl #32"},
	}
	for v, want := range cases {
		got := listFunction(t, AArch64, Function{Blocks: []Block{{
			Label: "entry",
			Term:  Term{Kind: TermReturn, Value: armImmediate(v)},
		}}})
		expectListing(t, got, append(want, "\tret")...)
	}
}

func TestEncodeArm64Select(t *testing.T) {
	got := listFunction(t, AArch64, Function{Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			// Dst aliases C; immediate D.
			{Op: OpSelect, Cmp: CondNZ, Dst: armX(1), A: armX(0), C: armX(1), D: armImmediate(7)},
			// Dst aliases D; immediate B and C.
			{Op: OpSelect, Cmp: CondLt, Dst: armX(2), A: armX(1), B: armImmediate(5), C: armImmediate(9), D: armX(2)},
		},
		Term: Term{Kind: TermReturn, Value: armX(0)},
	}}})
	expectListing(t, got,
		"\tcmp x0, #0x0",
		"\tmov x17, #0x7",
		"\tcsel x1, x1, x17, ne",
		"\tcmp x1, #0x5",
		"\tmov x16, #0x9",
		"\tcsel x2, x16, x2, lt",
		"\tret")
}

func TestEncodeArm64DivMod(t *testing.T) {
	tests := []struct {
		name string
		inst Inst
		want []string
	}{
		{
			// Build guards OpDiv's operands: SDIV alone is exact.
			name: "register divisor",
			inst: Inst{Op: OpDiv, Dst: armX(1), A: armX(0), B: armX(2)},
			want: []string{"\tsdiv x8, x0, x2", "\tmov x1, x8", "\tmov x0, x1", "\tret"},
		},
		{
			name: "immediate divisor",
			inst: Inst{Op: OpMod, Dst: armX(1), A: armX(0), B: armImmediate(7)},
			want: []string{"\tmov x17, #0x7", "\tsdiv x8, x0, x17", "\tmsub x16, x8, x17, x0", "\tmov x1, x16", "\tmov x0, x1", "\tret"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := listFunction(t, AArch64, Function{Blocks: []Block{{
				Label: "entry",
				Insts: []Inst{tc.inst},
				Term:  Term{Kind: TermReturn, Value: armX(1)},
			}}})
			expectListing(t, got, tc.want...)
		})
	}
}

// TestEncodeArm64Checked checks the overflow tests of checked arithmetic:
// ADDS/SUBS (register or immediate) with B.VS, SMULH against the
// product's sign with B.NE, all branching to one out-of-line exit with
// overflowExitCode.
func TestEncodeArm64Checked(t *testing.T) {
	exit := []string{".Lf.10:", "\tmov x0, #0x4a", "\tmov x8, #0x5e", "\tsvc #0x0", "\tbrk #0x0"}
	tests := []struct {
		name string
		inst Inst
		want []string
	}{
		{
			name: "add",
			inst: Inst{Op: OpAddChecked, Dst: armX(1), A: armX(0), B: armX(2)},
			want: []string{"\tadds x1, x0, x2", "\tb.vs .Lf.10", "\tmov x0, x1", "\tret"},
		},
		{
			name: "sub immediate",
			inst: Inst{Op: OpSubChecked, Dst: armX(1), A: armX(0), B: armImmediate(3)},
			want: []string{"\tsubs x1, x0, #0x3", "\tb.vs .Lf.10", "\tmov x0, x1", "\tret"},
		},
		{
			name: "add negative immediate",
			inst: Inst{Op: OpAddChecked, Dst: armX(1), A: armImmediate(^uint64(2)), B: armX(0)},
			want: []string{"\tsubs x1, x0, #0x3", "\tb.vs .Lf.10", "\tmov x0, x1", "\tret"},
		},
		{
			name: "mul",
			inst: Inst{Op: OpMulChecked, Dst: armX(1), A: armX(0), B: armX(2)},
			want: []string{"\tsmulh x8, x0, x2", "\tmul x1, x0, x2", "\tcmp x8, x1, asr #63", "\tb.ne .Lf.18", "\tmov x0, x1", "\tret"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := listFunction(t, AArch64, Function{Blocks: []Block{{
				Label: "entry",
				Insts: []Inst{tc.inst},
				Term:  Term{Kind: TermReturn, Value: armX(1)},
			}}})
			want := tc.want
			stub := exit
			if tc.inst.Op == OpMulChecked {
				stub = append([]string{".Lf.18:"}, exit[1:]...)
			}
			expectListing(t, got, append(want, stub...)...)
		})
	}
}

func TestEncodeArm64RejectsPhi(t *testing.T) {
	m := &Module{Entry: "entry", Target: AArch64, Functions: []Function{{Name: "entry", Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{{Op: OpPhi, Dst: armX(0)}},
		Term:  Term{Kind: TermReturn, Value: armX(0)},
	}}}}}
	if _, _, _, _, _, err := encodeArm64Module(m); err == nil {
		t.Error("expected phi to be rejected")
	}
}

func TestEncodeArm64SpillSlotsAndSetcc(t *testing.T) {
	got := listFunction(t, AArch64, Function{Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpMov, Dst: armStackSlot(0), A: armImmediate(42)},
			{Op: OpSetEq, Dst: armStackSlot(8), A: armStackSlot(0), B: armImmediate(7)},
		},
		Term: Term{Kind: TermReturn, Value: armStackSlot(8)},
	}}})
	expectListing(t, got,
		"\tsub sp, sp, #0x10",
		".Lf.0:",
		"\tmov x16, #0x2a",
		"\tstr x16, [sp]",
		"\tldr x16, [sp]",
		"\tcmp x16, #0x7",
		"\tcset w16, eq",
		"\tstr x16, [sp,#8]",
		"\tldr x0, [sp,#8]",
		"\tadd sp, sp, #0x10",
		"\tret")
}

// TestEncodeArm64CalleeSavedPairs: a function that writes callee-saved
// registers and calls saves them (and x30) in stp pairs, moves its
// parameters into place as one parallel copy and its call arguments as
// another, breaking the cycle x0 ↔ x1 through x17. A function whose only
// call is a tail call keeps x30 for the callee and needs no frame: it
// places the arguments and branches.
func TestEncodeArm64CalleeSavedPairs(t *testing.T) {
	got := listFunction(t, AArch64, Function{Params: make([]Class, 2), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: armX(19), B: armImmediate(0)},
			{Op: OpLoadParam, Dst: armX(20), B: armImmediate(1)},
			{Op: OpCall, Dst: armX(21), Target: "f", Args: []Value{armX(20), armX(19)}},
			{Op: OpAdd, Dst: armX(0), A: armX(21), B: armX(19)},
		},
		Term: Term{Kind: TermReturn, Value: armX(0)},
	}}})
	expectListing(t, got,
		"\tsub sp, sp, #0x20",
		"\tstp x19, x20, [sp]",
		"\tstp x21, x30, [sp,#16]",
		"\tmov x19, x0",
		"\tmov x20, x1",
		".Lf.0:",
		"\tmov x0, x20",
		"\tmov x1, x19",
		"\tbl f",
		"\tmov x21, x0",
		"\tadd x0, x21, x19",
		"\tldp x19, x20, [sp]",
		"\tldp x21, x30, [sp,#16]",
		"\tadd sp, sp, #0x20",
		"\tret")
	got = listFunction(t, AArch64, Function{Params: make([]Class, 2), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: armX(0), B: armImmediate(0)},
			{Op: OpLoadParam, Dst: armX(1), B: armImmediate(1)},
			{Op: OpCall, Dst: armX(0), Target: "f", Args: []Value{armX(1), armX(0)}},
		},
		Term: Term{Kind: TermReturn, Value: armX(0)},
	}}})
	expectListing(t, got,
		"\tmov x17, x1",
		"\tmov x1, x0",
		"\tmov x0, x17",
		"\tb f")
}

func TestEncodeArm64RelocationErrors(t *testing.T) {
	buf := make([]byte, 4)
	binary.LittleEndian.PutUint32(buf, 0x14000000)
	if err := patchArm64Word(buf, 0, 1<<30, armPatchBranch26); err == nil {
		t.Error("expected out-of-range branch error")
	}
	if err := patchArm64Word(buf, 0, 1, armPatchBranch26); err == nil {
		t.Error("expected unaligned branch error")
	}
	binary.LittleEndian.PutUint32(buf, 0x54000000)
	if err := patchArm64Word(buf, 0, 1<<22, armPatchCond19); err == nil {
		t.Error("expected out-of-range conditional branch error")
	}

	m := &Module{
		Entry:     "entry",
		Target:    AArch64,
		Functions: []Function{{Name: "entry", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermBranch, Then: "missing"}}}}},
	}
	if _, _, _, _, _, err := encodeArm64Module(m); err == nil {
		t.Error("expected unresolved label error")
	}
}

// TestArmBitmaskImmediates checks the logical-immediate encoder against
// the decoder on every encodable pattern family and on values that have
// no encoding.
func TestArmBitmaskImmediates(t *testing.T) {
	for size := uint(2); size <= 64; size *= 2 {
		for run := uint(1); run < size; run++ {
			for rot := uint(0); rot < size; rot++ {
				elem := uint64(1)<<run - 1
				if rot != 0 {
					mask := ^uint64(0) >> (64 - size)
					elem = (elem>>rot | elem<<(size-rot)) & mask
				}
				v := uint64(0)
				for i := uint(0); i < 64; i += size {
					v |= elem << i
				}
				f, ok := armBitmask(v)
				if !ok {
					t.Fatalf("%#x (size %d) has no encoding", v, size)
				}
				if got, ok := armDecodeBitmask(f>>12, f>>6&63, f&63); !ok || got != v {
					t.Fatalf("%#x encodes as %#x, which decodes to %#x", v, f, got)
				}
			}
		}
	}
	for _, v := range []uint64{0, ^uint64(0), 0x1234, 0x8000000000000003 | 0x10} {
		if _, ok := armBitmask(v); ok {
			t.Errorf("%#x encoded", v)
		}
	}
}
