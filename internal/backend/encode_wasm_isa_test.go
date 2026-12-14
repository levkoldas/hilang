package backend

import (
	"bytes"
	"strings"
	"testing"
)

func wasmSectionIDs(t *testing.T, module []byte) []byte {
	t.Helper()
	if len(module) < 8 || !bytes.Equal(module[:4], []byte{0, 0x61, 0x73, 0x6d}) {
		t.Fatal("missing Wasm magic")
	}
	pos := 8
	var ids []byte
	for pos < len(module) {
		id := module[pos]
		pos++
		size := 0
		shift := uint(0)
		for {
			b := module[pos]
			pos++
			size |= int(b&0x7f) << shift
			if b&0x80 == 0 {
				break
			}
			shift += 7
		}
		pos += size
		ids = append(ids, id)
	}
	return ids
}

func wasmReg(id int) Value    { return Value{Kind: VReg, ID: id} }
func wasmImm(v uint64) Value  { return Value{Kind: Immediate, Imm: v} }
func wasmSlot(off int) Value  { return Value{Kind: StackSlot, ID: off} }
func wasmExit(v Value) Term   { return Term{Kind: TermExit, Value: v} }
func wasmReturn(v Value) Term { return Term{Kind: TermReturn, Value: v} }

func TestEncodeWasmModuleStructure(t *testing.T) {
	m := &Module{
		Entry: "main", Target: WASM32,
		Functions: []Function{{
			Name:   "main",
			Blocks: []Block{{Label: "entry", Term: wasmExit(wasmImm(12))}},
		}},
	}
	code, err := encodeWasmModule(m, false)
	if err != nil {
		t.Fatal(err)
	}
	ids := wasmSectionIDs(t, code)
	want := []byte{1, 2, 3, 5, 7, 10, 0}
	if !bytes.Equal(ids, want) {
		t.Fatalf("sections = %v, want %v", ids, want)
	}
}

func TestEncodeWasmExitBody(t *testing.T) {
	fn := Function{Name: "main", Blocks: []Block{{Label: "entry", Term: wasmExit(wasmImm(12))}}}
	body, err := encodeWasmFunction(fn, map[string]uint32{"main": 1}, false, wasmSysEnv{})
	if err != nil {
		t.Fatal(err)
	}
	// no locals; i64.const 12; i32.wrap_i64; call 0; unreachable; unreachable; end
	want := []byte{0x00, 0x42, 0x0c, 0xa7, 0x10, 0x00, 0x00, 0x00, 0x0b}
	if !bytes.Equal(body, want) {
		t.Fatalf("body = % x, want % x", body, want)
	}
}

func TestEncodeWasmSetAndSar(t *testing.T) {
	fn := Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: wasmReg(0), B: wasmImm(0)},
			{Op: OpSar, Dst: wasmReg(1), A: wasmReg(0), B: wasmImm(3)},
			{Op: OpSetLe, Dst: wasmSlot(8), A: wasmReg(1), B: wasmImm(5)},
		},
		Term: wasmReturn(wasmSlot(8)),
	}}}
	body, err := encodeWasmFunction(fn, map[string]uint32{"f": 1}, false, wasmSysEnv{})
	if err != nil {
		t.Fatal(err)
	}
	// locals: param 0, vregs 1..2, slots 3..4 => 4 declared i64 locals.
	want := []byte{
		0x01, 0x04, 0x7e,
		0x20, 0x00, 0x21, 0x01, // local.get 0; local.set r0
		0x20, 0x01, 0x42, 0x03, 0x87, 0x21, 0x02, // r1 = r0 >>s 3
		0x20, 0x02, 0x42, 0x05, 0x57, 0xad, 0x21, 0x04, // slot8 = r1 <=s 5
		0x20, 0x04, 0x0f, // return slot8
		0x00, 0x0b,
	}
	if !bytes.Equal(body, want) {
		t.Fatalf("body = % x, want % x", body, want)
	}
}

func wasmBin(op Opcode, dst, a, b Value) Inst { return Inst{Op: op, Dst: dst, A: a, B: b} }
func wasmBr(to string) Term                   { return Term{Kind: TermBranch, Then: to} }
func wasmIf(c Cond, a, b Value, then, els string) Term {
	return Term{Kind: TermIf, Cmp: c, A: a, B: b, Then: then, Else: els}
}

// wasmCountingLoop sums n + (n-1) + ... + 1. The exit block is laid out
// before the loop body to exercise layout-independent lowering.
func wasmCountingLoop() Function {
	return Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: wasmReg(1), B: wasmImm(0)},
			{Op: OpMov, Dst: wasmReg(0), A: wasmImm(0)},
		}, Term: wasmBr("head")},
		{Label: "head", Term: wasmIf(CondGt, wasmReg(1), wasmImm(0), "body", "done")},
		{Label: "done", Term: wasmReturn(wasmReg(0))},
		{Label: "body", Insts: []Inst{
			wasmBin(OpAdd, wasmReg(0), wasmReg(0), wasmReg(1)),
			wasmBin(OpSub, wasmReg(1), wasmReg(1), wasmImm(1)),
		}, Term: wasmBr("head")},
	}}
}

// wasmDiamond returns 1 when n < 5, 2 when n == 7 and 3 otherwise through a
// nested if-else diamond joining in one block.
func wasmDiamond() Function {
	return Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: wasmReg(0), B: wasmImm(0)}},
			Term: wasmIf(CondLt, wasmReg(0), wasmImm(5), "a", "b")},
		{Label: "join", Term: wasmReturn(wasmReg(1))},
		{Label: "a", Insts: []Inst{{Op: OpMov, Dst: wasmReg(1), A: wasmImm(1)}}, Term: wasmBr("join")},
		{Label: "b", Term: wasmIf(CondEq, wasmReg(0), wasmImm(7), "c", "d")},
		{Label: "c", Insts: []Inst{{Op: OpMov, Dst: wasmReg(1), A: wasmImm(2)}}, Term: wasmBr("join")},
		{Label: "d", Insts: []Inst{{Op: OpMov, Dst: wasmReg(1), A: wasmImm(3)}}, Term: wasmBr("join")},
	}}
}

// wasmLoopWithIf sums the even numbers in 1..n.
func wasmLoopWithIf() Function {
	return Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: wasmReg(1), B: wasmImm(0)},
			{Op: OpMov, Dst: wasmReg(0), A: wasmImm(0)},
		}, Term: wasmBr("head")},
		{Label: "head", Term: wasmIf(CondEq, wasmReg(1), wasmImm(0), "done", "body")},
		{Label: "latch", Insts: []Inst{wasmBin(OpSub, wasmReg(1), wasmReg(1), wasmImm(1))}, Term: wasmBr("head")},
		{Label: "body", Insts: []Inst{wasmBin(OpAnd, wasmReg(2), wasmReg(1), wasmImm(1))},
			Term: wasmIf(CondNZ, wasmReg(2), Value{}, "latch", "add")},
		{Label: "add", Insts: []Inst{wasmBin(OpAdd, wasmReg(0), wasmReg(0), wasmReg(1))}, Term: wasmBr("latch")},
		{Label: "done", Term: wasmReturn(wasmReg(0))},
	}}
}

// The expected bodies below were validated and executed with node's
// WebAssembly engine: f(10) = 55, the diamond yields 1/2/3 and f(10) = 30.
func TestEncodeWasmStructuredControlFlow(t *testing.T) {
	cases := []struct {
		name string
		fn   Function
		want []byte
	}{
		{
			name: "counting-loop",
			fn:   wasmCountingLoop(),
			want: []byte{
				0x01, 0x02, 0x7e,
				0x20, 0x00, 0x21, 0x02, 0x42, 0x00, 0x21, 0x01, // entry
				0x03, 0x40, // loop head
				0x20, 0x02, 0x42, 0x00, 0x55, 0x04, 0x40, // if r1 >s 0
				0x20, 0x01, 0x20, 0x02, 0x7c, 0x21, 0x01, // r0 += r1
				0x20, 0x02, 0x42, 0x01, 0x7d, 0x21, 0x02, // r1 -= 1
				0x0c, 0x01, // br head
				0x05, 0x20, 0x01, 0x0f, 0x0b, // else return r0
				0x0b, 0x00, 0x0b,
			},
		},
		{
			name: "nested-diamond",
			fn:   wasmDiamond(),
			want: []byte{
				0x01, 0x02, 0x7e,
				0x02, 0x40, // block followed by join
				0x20, 0x00, 0x21, 0x01,
				0x20, 0x01, 0x42, 0x05, 0x53, 0x04, 0x40, // if r0 <s 5
				0x42, 0x01, 0x21, 0x02, // a (falls to join)
				0x05, 0x20, 0x01, 0x42, 0x07, 0x51, 0x04, 0x40, // else if r0 == 7
				0x42, 0x02, 0x21, 0x02, // c
				0x05, 0x42, 0x03, 0x21, 0x02, // d
				0x0b, 0x0b, 0x0b,
				0x20, 0x02, 0x0f, // join
				0x00, 0x0b,
			},
		},
		{
			name: "loop-with-if",
			fn:   wasmLoopWithIf(),
			want: []byte{
				0x01, 0x03, 0x7e,
				0x20, 0x00, 0x21, 0x02, 0x42, 0x00, 0x21, 0x01, // entry
				0x03, 0x40, // loop head
				0x20, 0x02, 0x42, 0x00, 0x51, 0x04, 0x40, // if r1 == 0
				0x20, 0x01, 0x0f, // done
				0x05, 0x02, 0x40, // else; block followed by latch
				0x20, 0x02, 0x42, 0x01, 0x83, 0x21, 0x03, // r2 = r1 & 1
				0x20, 0x03, 0x50, 0x45, 0x0d, 0x00, // br_if latch when r2 != 0
				0x20, 0x01, 0x20, 0x02, 0x7c, 0x21, 0x01, // add (falls to latch)
				0x0b,
				0x20, 0x02, 0x42, 0x01, 0x7d, 0x21, 0x02, 0x0c, 0x01, // latch; br head
				0x0b, 0x0b, 0x00, 0x0b,
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body, err := encodeWasmFunction(tc.fn, map[string]uint32{"f": 1}, false, wasmSysEnv{})
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(body, tc.want) {
				t.Fatalf("body = % x, want % x", body, tc.want)
			}
		})
	}
}

func TestEncodeWasmStaticIf(t *testing.T) {
	fn := Function{Name: "f", Blocks: []Block{
		{Label: "entry", Term: wasmIf(CondGe, wasmImm(3), wasmImm(2), "then", "else")},
		{Label: "else", Term: wasmReturn(wasmImm(2))},
		{Label: "then", Term: wasmReturn(wasmImm(1))},
	}}
	body, err := encodeWasmFunction(fn, map[string]uint32{"f": 1}, false, wasmSysEnv{})
	if err != nil {
		t.Fatal(err)
	}
	want := []byte{0x00, 0x42, 0x01, 0x0f, 0x00, 0x0b}
	if !bytes.Equal(body, want) {
		t.Fatalf("body = % x, want % x", body, want)
	}
}

func TestEncodeWasmChecksTargetsAfterFolding(t *testing.T) {
	fn := Function{Name: "f", Blocks: []Block{
		{Label: "entry", Term: wasmIf(CondNZ, wasmImm(1), Value{}, "done", "not-taken")},
		{Label: "done", Term: wasmReturn(wasmImm(1))},
	}}
	body, err := encodeWasmFunction(fn, nil, false, wasmSysEnv{})
	if want := []byte{0, 0x42, 1, 0x0f, 0, 0x0b}; err != nil || !bytes.Equal(body, want) {
		t.Fatalf("folded conditional: body % x, error %v", body, err)
	}
	fn.Blocks = append(fn.Blocks, Block{Label: "dead", Term: wasmBr("missing")})
	if _, err := encodeWasmFunction(fn, nil, false, wasmSysEnv{}); err == nil ||
		!strings.Contains(err.Error(), `unresolved Wasm branch target "missing"`) {
		t.Fatalf("unresolved edge in an unreachable block: %v", err)
	}
}

func TestEncodeWasmRejectsIrreducible(t *testing.T) {
	fn := Function{Name: "f", Blocks: []Block{
		{Label: "entry", Term: wasmIf(CondNZ, wasmReg(0), Value{}, "a", "b")},
		{Label: "a", Term: wasmBr("b")},
		{Label: "b", Term: wasmIf(CondNZ, wasmReg(0), Value{}, "a", "exit")},
		{Label: "exit", Term: wasmReturn(wasmImm(0))},
	}}
	if _, err := encodeWasmFunction(fn, map[string]uint32{"f": 1}, false, wasmSysEnv{}); err == nil {
		t.Fatal("expected irreducible control flow to be rejected")
	}
}

func TestEncodeWasmRejectsPhi(t *testing.T) {
	fn := Function{Name: "f", Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{{Op: OpPhi, Dst: wasmReg(0)}},
		Term:  wasmReturn(wasmReg(0)),
	}}}
	if _, err := encodeWasmFunction(fn, map[string]uint32{"f": 1}, false, wasmSysEnv{}); err == nil {
		t.Fatal("expected phi to be rejected")
	}
}

// wasmThreeArgModule calls g(a, b, c) = a*b - c from main and exits with
// the result; main exits with 3*5 - 4 = 11 (validated and run with node).
func wasmThreeArgModule() *Module {
	return &Module{Entry: "main", Target: WASM32, Functions: []Function{
		{Name: "main", Blocks: []Block{{
			Label: "entry",
			Insts: []Inst{{Op: OpCall, Dst: wasmReg(0), Target: "g", Args: []Value{wasmImm(3), wasmImm(5), wasmImm(4)}}},
			Term:  wasmExit(wasmReg(0)),
		}}},
		{Name: "g", Params: make([]Class, 3), Blocks: []Block{{
			Label: "entry",
			Insts: []Inst{
				{Op: OpLoadParam, Dst: wasmReg(0), B: wasmImm(0)},
				{Op: OpLoadParam, Dst: wasmReg(1), B: wasmImm(1)},
				{Op: OpLoadParam, Dst: wasmReg(2), B: wasmImm(2)},
				wasmBin(OpMul, wasmReg(0), wasmReg(0), wasmReg(1)),
				wasmBin(OpSub, wasmReg(0), wasmReg(0), wasmReg(2)),
			},
			Term: wasmReturn(wasmReg(0)),
		}}},
	}}
}

func TestEncodeWasmSignatureTypes(t *testing.T) {
	code, err := encodeWasmModule(wasmThreeArgModule(), false)
	if err != nil {
		t.Fatal(err)
	}
	// type section: (i32)->() for proc_exit, ()->() for the entry (WASI
	// _start), (i64,i64,i64)->i64.
	types := []byte{0x01, 0x0f, 0x03,
		0x60, 0x01, 0x7f, 0x00,
		0x60, 0x00, 0x00,
		0x60, 0x03, 0x7e, 0x7e, 0x7e, 0x01, 0x7e}
	if !bytes.Equal(code[8:8+len(types)], types) {
		t.Fatalf("type section = % x, want % x", code[8:8+len(types)], types)
	}
	// function section: main -> type 1, g -> type 2.
	if !bytes.Contains(code, []byte{0x03, 0x03, 0x02, 0x01, 0x02}) {
		t.Fatal("function section does not map main and g to types 1 and 2")
	}
}

func TestEncodeWasmRejectsUnknownCall(t *testing.T) {
	m := &Module{
		Entry: "main", Target: WASM64,
		Functions: []Function{{
			Name: "main",
			Blocks: []Block{{
				Label: "entry",
				Insts: []Inst{{Op: OpCall, Dst: wasmReg(0), A: wasmImm(0), Target: "missing"}},
				Term:  wasmExit(wasmReg(0)),
			}},
		}},
	}
	if _, err := encodeWasmModule(m, true); err == nil {
		t.Fatal("expected unresolved call to be rejected")
	}
}

// wasmSelectFn computes r0 = n <s 5 ? 100 : n (Dst aliases D, immediate C),
// r1 = (r0&1) != 0 ? r0&1 : 42 (CondNZ, Dst aliases A and C, immediate D),
// and returns r1 + r0. Validated and run with node: f(3) = 142, f(-1) = 142,
// f(7) = 8, f(8) = 50.
func wasmSelectFn() Function {
	return Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: wasmReg(0), B: wasmImm(0)},
			{Op: OpSelect, Cmp: CondLt, Dst: wasmReg(0), A: wasmReg(0), B: wasmImm(5), C: wasmImm(100), D: wasmReg(0)},
			wasmBin(OpAnd, wasmReg(1), wasmReg(0), wasmImm(1)),
			{Op: OpSelect, Cmp: CondNZ, Dst: wasmReg(1), A: wasmReg(1), C: wasmReg(1), D: wasmImm(42)},
			wasmBin(OpAdd, wasmReg(1), wasmReg(1), wasmReg(0)),
		},
		Term: wasmReturn(wasmReg(1)),
	}}}
}

func TestEncodeWasmSelect(t *testing.T) {
	body, err := encodeWasmFunction(wasmSelectFn(), map[string]uint32{"f": 1}, false, wasmSysEnv{})
	if err != nil {
		t.Fatal(err)
	}
	want := []byte{
		0x01, 0x02, 0x7e,
		0x20, 0x00, 0x21, 0x01, // r0 = param 0
		// r0 = (r0 <s 5) ? 100 : r0
		0x42, 0xe4, 0x00, 0x20, 0x01, 0x20, 0x01, 0x42, 0x05, 0x53, 0x1b, 0x21, 0x01,
		0x20, 0x01, 0x42, 0x01, 0x83, 0x21, 0x02, // r1 = r0 & 1
		// r1 = (r1 != 0) ? r1 : 42
		0x20, 0x02, 0x42, 0x2a, 0x20, 0x02, 0x50, 0x45, 0x1b, 0x21, 0x02,
		0x20, 0x02, 0x20, 0x01, 0x7c, 0x21, 0x02, // r1 += r0
		0x20, 0x02, 0x0f, // return r1
		0x00, 0x0b,
	}
	if !bytes.Equal(body, want) {
		t.Fatalf("body = % x, want % x", body, want)
	}
}
