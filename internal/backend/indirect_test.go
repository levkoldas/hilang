package backend

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"

	"golang.org/x/arch/arm64/arm64asm"
	"golang.org/x/arch/riscv64/riscv64asm"
)

// indirectModule is an allocated module on target whose function f (one
// parameter, in arg) takes its own address into code, calls it
// indirectly with its parameter, reads a 4-byte device register at the
// result into dev, writes its low 2 bytes back, orders device accesses
// and returns dev. main is a trivial entry.
func indirectModule(target Target, arg, code, dev, result int) *Module {
	reg := func(c int) Value { return Value{Kind: VReg, ID: c} }
	f := Function{Name: "f", Params: []Class{ClassInt}, Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: reg(arg), B: immediate(0)},
			{Op: OpFuncAddr, Dst: reg(code), Target: "f"},
			{Op: OpCallIndirect, Dst: reg(result), A: reg(code), Args: []Value{reg(arg)}, Target: "(int) -> int ! {io}"},
			{Op: OpMMIORead, Dst: reg(dev), A: reg(result), B: immediate(4)},
			{Op: OpMMIOWrite, A: reg(result), B: immediate(2), C: reg(dev)},
			{Op: OpFence, Target: fenceIO},
		},
		Term: Term{Kind: TermReturn, Value: reg(dev)},
	}}}
	main := Function{Name: "main", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermExit, Value: immediate(0)}}}}
	return &Module{Entry: "main", Target: target, Functions: []Function{main, f}}
}

// funcMap is the FuncMap of name.
func funcMap(t *testing.T, maps []FuncMap, name string) FuncMap {
	t.Helper()
	for _, fm := range maps {
		if fm.Name == name {
			return fm
		}
	}
	t.Fatalf("no function %s", name)
	return FuncMap{}
}

// The encoded indirect call, function address and device accesses are
// recorded in f's FuncMap, and an independent decoder reads them as the
// expected instructions: adrp/add, blr, ldr w/strh and dmb sy on
// AArch64; auipc/addi, jalr, lwu/sh and fence iorw,iorw on RISC-V.
func TestIndirectAndMMIOEncodings(t *testing.T) {
	for _, tc := range []struct {
		target Target
		m      *Module
		want   []string
	}{
		{AArch64, indirectModule(AArch64, armX0, armX9, armX10, armX0), []string{"ADRP", "ADD", "BLR", "LDR", "STRH", "DMB"}},
		{RISCV64, indirectModule(RISCV64, riscvA0, riscvT3, riscvT4, riscvA0), []string{"AUIPC", "ADDI", "JALR", "LWU", "SH", "FENCE"}},
	} {
		obj, err := EncodeObject(tc.m)
		if err != nil {
			t.Fatalf("%s: %v", tc.target, err)
		}
		fm := funcMap(t, obj.Funcs, "f")
		var ops []string
		for at := fm.Start; at < fm.End; at += 4 {
			word := obj.Text[at : at+4]
			if tc.target == AArch64 {
				inst, err := arm64asm.Decode(word)
				if err != nil {
					t.Fatalf("%s: word %#08x at %#x: %v", tc.target, binary.LittleEndian.Uint32(word), at, err)
				}
				ops = append(ops, inst.Op.String())
				continue
			}
			inst, err := riscv64asm.Decode(word)
			if err != nil {
				t.Fatalf("%s: word %#08x at %#x: %v", tc.target, binary.LittleEndian.Uint32(word), at, err)
			}
			ops = append(ops, inst.Op.String())
		}
		for i, rest := 0, ops; i < len(tc.want); i++ {
			k := slices.Index(rest, tc.want[i])
			if k < 0 {
				t.Fatalf("%s: f is %v, missing %s in order %v", tc.target, ops, tc.want[i], tc.want)
			}
			rest = rest[k+1:]
		}
		if len(fm.Funcs) != 1 || len(fm.Indirect) != 1 || len(fm.MMIO) != 3 {
			t.Errorf("%s: records Funcs %v Indirect %v MMIO %v, want one address, one indirect call, three device accesses", tc.target, fm.Funcs, fm.Indirect, fm.MMIO)
		}
		for _, sig := range fm.Indirect {
			if sig != "(int) -> int ! {io}" {
				t.Errorf("%s: indirect call recorded as %q", tc.target, sig)
			}
		}
	}
	// AArch64 leaves the address to the linker: adrp/add relocations
	// against f's own symbol.
	obj, err := EncodeObject(indirectModule(AArch64, armX0, armX9, armX10, armX0))
	if err != nil {
		t.Fatal(err)
	}
	var kinds []RelocKind
	for _, r := range obj.Relocs {
		if r.Symbol == "f" {
			kinds = append(kinds, r.Kind)
		}
	}
	if !slices.Equal(kinds, []RelocKind{RelocA64AdrPage, RelocA64AddLo12}) {
		t.Errorf("relocations against f: %v", kinds)
	}
}

// Each native target's lifter reads f's machine code back as its
// allocated MIR — the function address, the indirect call with its
// declared row, the device accesses at their widths and the device fence
// — and the value graphs prove equal. On x86-64 this also pins that a
// device access's record survives the encoder's code layout (a dropped
// record leaves mov [r10] an ordinary store, and the proof fails).
func TestIndirectAndMMIOLift(t *testing.T) {
	for _, m := range []*Module{
		indirectModule(X86_64, x86RDI, x86RBX, x86RCX, x86RAX),
		indirectModule(AArch64, armX0, armX9, armX10, armX0),
		indirectModule(RISCV64, riscvA0, riscvT3, riscvT4, riscvA0),
	} {
		obj, err := EncodeObject(m)
		if err != nil {
			t.Fatalf("%s: %v", m.Target, err)
		}
		if fm := funcMap(t, obj.Funcs, "f"); len(fm.MMIO) != 3 || len(fm.Indirect) != 1 {
			t.Fatalf("%s: records MMIO %v Indirect %v", m.Target, fm.MMIO, fm.Indirect)
		}
		var rep Report
		if err := validateMachine(m, obj.Text, obj.Funcs, &rep); err != nil {
			t.Fatalf("%s: %v", m.Target, err)
		}
		if !slices.Contains(rep.MachineProved, "f") {
			t.Errorf("%s: f not machine-proved: %v", m.Target, rep.MachineDecoded)
		}
	}
}

// Wasm takes a function's address as its slot in the module's funcref
// table and calls through it with the arity's type, f's call in tail
// position with return_call_indirect; the module validates, its table
// holds exactly the address-taken function, and the lifted body proves
// equal to the MIR.
func TestIndirectWasmTable(t *testing.T) {
	reg := func(c int) Value { return Value{Kind: VReg, ID: c} }
	f := Function{Name: "f", Params: []Class{ClassInt}, Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: reg(0), B: immediate(0)},
			{Op: OpFuncAddr, Dst: reg(1), Target: "f"},
			{Op: OpCallIndirect, Dst: reg(2), A: reg(1), Args: []Value{reg(0)}, Target: "(int) -> int"},
		},
		Term: Term{Kind: TermReturn, Value: reg(2)},
	}}}
	main := Function{Name: "main", Blocks: []Block{{Label: "entry",
		Insts: []Inst{{Op: OpCall, Dst: reg(0), Args: []Value{immediate(3)}, Target: "f"}},
		Term:  Term{Kind: TermExit, Value: reg(0)}}}}
	m := &Module{Entry: "main", Target: WASM32, Functions: []Function{main, f}}
	code, err := encodeWasmModule(m, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := validateWasmBinary(code); err != nil {
		t.Fatal(err)
	}
	// main is function 1 (after proc_exit), f function 2: the element
	// segment fills slot 0 with f.
	if !bytes.Contains(code, []byte{9, 7, 1, 0x00, 0x41, 0x00, 0x0b, 1, 2}) {
		t.Errorf("no element segment placing f in slot 0:\n% x", code)
	}
	if !bytes.Contains(code, []byte{0xa7, 0x13}) {
		t.Errorf("no i32.wrap_i64; return_call_indirect in\n% x", code)
	}
	var rep Report
	if err := validateWasmModule(m, code, &rep); err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(rep.MachineProved, "f") {
		t.Errorf("f not machine-proved: %v", rep.MachineDecoded)
	}
}

// eBPF has no indirect calls: taking a function's address or calling
// through one is the declared limit indirect-calls, not a defect.
func TestIndirectCallsAreAnEBPFLimit(t *testing.T) {
	for _, inst := range []Inst{
		{Op: OpFuncAddr, Dst: Value{Kind: VReg, ID: 1}, Target: "f"},
		{Op: OpCallIndirect, Dst: Value{Kind: VReg, ID: 0}, A: Value{Kind: VReg, ID: 1}, Target: "() -> int"},
	} {
		err := (&bpfEncoder{}).instruction(inst)
		if c, ok := Limit(err); !ok || c != CapIndirectCalls {
			t.Errorf("%v: %v, want the %s limit", inst.Op, err, CapIndirectCalls)
		}
	}
}
