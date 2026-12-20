package backend_test

import (
	"bytes"
	"debug/elf"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/codegen"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// llcObject lowers testdata fact.hi for baseline x86-64 and compiles its
// LLVM IR with llc, skipping when llc is not installed.
func llcObject(t *testing.T) (*backend.Module, []byte) {
	t.Helper()
	return llcObjectOf(t, "fact.hi", 2)
}

// llcObjectOf lowers testdata file at opt for baseline x86-64 and
// compiles its LLVM IR with llc.
func llcObjectOf(t *testing.T, file string, opt int) (*backend.Module, []byte) {
	t.Helper()
	return llcObjectFor(t, file, opt, "x86-64")
}

// llcObjectFor lowers testdata file at opt for the x86-64 CPU level cpu
// and compiles its LLVM IR with llc.
func llcObjectFor(t *testing.T, file string, opt int, cpu string) (*backend.Module, []byte) {
	t.Helper()
	return llcObjectTarget(t, file, opt, backend.X86_64, cpu, "x86_64-unknown-linux-gnu")
}

// llcObjectTarget lowers testdata file at opt for target (triple) at CPU
// level cpu and compiles its LLVM IR with llc.
func llcObjectTarget(t *testing.T, file string, opt int, target backend.Target, cpu, triple string) (*backend.Module, []byte) {
	t.Helper()
	features, err := backend.ParseCPU(target, cpu, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := exec.LookPath("llc"); err != nil {
		t.Skip("llc not installed")
	}
	src, err := os.ReadFile("../../testdata/" + file)
	if err != nil {
		t.Fatal(err)
	}
	cm, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(cm)
	if err != nil {
		t.Fatal(err)
	}
	store, err := query.NewStore("")
	if err != nil {
		t.Fatal(err)
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	m, _, err := backend.Lower(md, hash.Hash{}, backend.Options{Target: target, CPU: features, Opt: opt}, engine)
	if err != nil {
		t.Fatal(err)
	}
	ir, err := codegen.LLVM(m, triple, nil)
	if err != nil {
		t.Fatal(err)
	}
	obj, err := codegen.LLVMObject(ir, triple)
	if err != nil {
		t.Fatal(err)
	}
	return m, obj
}

// llc's code of every function is proved equal to its MIR; code changed
// after llc (a compared constant) is not, and a changed runtime helper
// fails the validation.
func TestLLVMObjectValidation(t *testing.T) {
	m, obj := llcObject(t)
	var rep backend.Report
	if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.MachineDecoded) != 0 || len(rep.MachineProved) != len(m.Functions) {
		t.Fatalf("proved %v, not proved %v", rep.MachineProved, rep.MachineDecoded)
	}

	// cmpq $2, (%rax): the entry's test of argc.
	tampered := slices.Clone(obj)
	at := bytes.Index(tampered, []byte{0x48, 0x83, 0x38, 0x02})
	if at < 0 {
		t.Fatal("no cmpq $2, (%rax) in llc's code")
	}
	tampered[at+3] = 3
	rep = backend.Report{}
	if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.MachineDecoded) == 0 {
		t.Fatal("a changed comparison was proved equal to the MIR")
	}

	// hi.addck's addq %rsi, %rax made a subtraction.
	tampered = slices.Clone(obj)
	at = bytes.Index(tampered, []byte{0x48, 0x01, 0xf0})
	if at < 0 {
		t.Fatal("no addq %rsi, %rax in the runtime")
	}
	tampered[at+1] = 0x29
	if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &backend.Report{}); err == nil {
		t.Fatal("a changed runtime helper was accepted")
	}
}

// Every function of these programs proves at opt 4, each exercising a
// form llc writes differently from the MIR: props a range check whose
// lea displacements are negative disp32s (sign-extended), sevenargs a
// stack argument pushed from a stack word addressed before the push,
// logical a small-range membership test ((x − 4) ∧ −2 = 0), shader the
// high word of −x and a choice between constants computed from setcc,
// hi0 the output runtime, whose joins of three or more paths (choices)
// llc orders differently. Changing props's lower bound in llc's code
// (lea −1000000 to −999999) does not prove.
func TestLLVMLiftsCorpus(t *testing.T) {
	for _, file := range []string{"props.hi", "sevenargs.hi", "logical.hi", "shader.hi", "hi0.hi"} {
		t.Run(file, func(t *testing.T) {
			m, obj := llcObjectOf(t, file, 4)
			var rep backend.Report
			if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
				t.Fatal(err)
			}
			if len(rep.MachineDecoded) != 0 || len(rep.MachineProved) != len(m.Functions) {
				t.Fatalf("proved %v, not proved %v", rep.MachineProved, rep.MachineDecoded)
			}
			if file != "props.hi" {
				return
			}
			// lea −0xf4240(%rax), %r8: disp32 −1000000.
			tampered := slices.Clone(obj)
			at := bytes.Index(tampered, []byte{0xc0, 0xbd, 0xf0, 0xff})
			if at < 0 {
				t.Fatal("no disp32 −1000000 in llc's code")
			}
			tampered[at]++
			rep = backend.Report{}
			if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &rep); err != nil {
				t.Fatal(err)
			}
			if len(rep.MachineDecoded) == 0 {
				t.Fatal("a changed bound was proved equal to the MIR")
			}
		})
	}
}

// Under tailcc, llc makes every musttail call a jump, here ones passing
// more stack words than their caller received (callee-pops: the
// caller's return address moves down and the callee's ret imm16 frees
// both functions' arguments), and the lifter proves each function from
// its jumps: a call in tail position that returned into the frame would
// not prove (checkTailJumps). Every function proves, even_odd's output
// runtime included.
func TestLLVMTailCallsProve(t *testing.T) {
	for _, tc := range []struct {
		file string
		want []string // nil: every function
	}{
		{"tail_stackargs.hi", nil},
		{"even_odd.hi", nil},
	} {
		t.Run(tc.file, func(t *testing.T) {
			m, obj := llcObjectOf(t, tc.file, 0)
			var rep backend.Report
			if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
				t.Fatal(err)
			}
			if tc.want == nil {
				if len(rep.MachineDecoded) != 0 || len(rep.MachineProved) != len(m.Functions) {
					t.Fatalf("proved %v, not proved %v", rep.MachineProved, rep.MachineDecoded)
				}
				return
			}
			for _, want := range tc.want {
				if !slices.Contains(rep.MachineProved, want) {
					t.Errorf("%s not proved: proved %v, not proved %v", want, rep.MachineProved, rep.MachineDecoded)
				}
			}
		})
	}
}

// For x86-64-v3, llc writes VEX encodings the lifter reads: in
// lifetimes_temporal a vbroadcastf128 of two words into both halves of
// a 256-bit register, and in bitcount BMI andn, and shlx and sarx whose
// count register is lifted in its low byte alone (and $7, %bl). Both
// prove; bitcount with its arithmetic shift made a logical one (sarx to
// shrx) does not.
func TestLLVMLiftsVEX(t *testing.T) {
	for _, file := range []string{"lifetimes_temporal.hi", "bitcount.hi"} {
		t.Run(file, func(t *testing.T) {
			m, obj := llcObjectFor(t, file, 4, "x86-64-v3")
			var rep backend.Report
			if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
				t.Fatal(err)
			}
			if len(rep.MachineDecoded) != 0 || len(rep.MachineProved) != len(m.Functions) {
				t.Fatalf("proved %v, not proved %v", rep.MachineProved, rep.MachineDecoded)
			}
			if file != "bitcount.hi" {
				return
			}
			// sarx %rbx, %rax, %rsi: VEX pp 2 (F3); pp 3 (F2) is shrx.
			tampered := slices.Clone(obj)
			at := bytes.Index(tampered, []byte{0xc4, 0xe2, 0xe2, 0xf7, 0xf0})
			if at < 0 {
				t.Fatal("no sarx in llc's code")
			}
			tampered[at+2] = 0xe3
			rep = backend.Report{}
			if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &rep); err != nil {
				t.Fatal(err)
			}
			if len(rep.MachineDecoded) == 0 {
				t.Fatal("shrx for sarx proved equal to the MIR")
			}
		})
	}
}

// llcObjectAArch64 lowers testdata file at opt 4 for baseline AArch64
// (armv8-a, or cpu) and compiles its LLVM IR with llc.
func llcObjectAArch64(t *testing.T, file, cpu string) (*backend.Module, []byte) {
	t.Helper()
	return llcObjectTarget(t, file, 4, backend.AArch64, cpu, "aarch64-unknown-linux-gnu")
}

// llc's AArch64 code is lifted (mclift_llvm_aarch64.go) and proved:
// every function of these programs, each exercising argument parsing
// llc threads past its join (match, operators), a register returned
// where a branch found it 0 (cost), and hi0's output flush, whose lock
// is exclusive pairs (ldaxr … stlxr) lifted as compare-and-swap and
// add; at armv8.1-a the same lock is LSE's casal and ldaddal. Changed
// code is not proved: a compared constant, the flush's atomic decrement
// made one of 2; and a changed runtime helper is rejected.
func TestLLVMLiftsCorpusAArch64(t *testing.T) {
	for _, tc := range []struct {
		file, cpu string
		want      []string // nil: every function
	}{
		{"fact.hi", "armv8-a", nil},
		{"match.hi", "armv8-a", nil},
		{"operators.hi", "armv8-a", nil},
		{"cost.hi", "armv8-a", nil},
		{"hi0.hi", "armv8-a", []string{"hi%flush"}},
		{"hi0.hi", "armv8.1-a", []string{"hi%flush"}},
	} {
		t.Run(tc.file+"/"+tc.cpu, func(t *testing.T) {
			m, obj := llcObjectAArch64(t, tc.file, tc.cpu)
			var rep backend.Report
			if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
				t.Fatal(err)
			}
			if tc.want == nil && (len(rep.MachineDecoded) != 0 || len(rep.MachineProved) != len(m.Functions)) {
				t.Fatalf("proved %v, not proved %v", rep.MachineProved, rep.MachineDecoded)
			}
			for _, want := range tc.want {
				if !slices.Contains(rep.MachineProved, want) {
					t.Fatalf("%s not proved: proved %v, not proved %v", want, rep.MachineProved, rep.MachineDecoded)
				}
			}
		})
	}
}

func TestLLVMAArch64Mutations(t *testing.T) {
	notProved := func(t *testing.T, m *backend.Module, obj []byte, fn string) {
		t.Helper()
		var rep backend.Report
		if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
			t.Fatal(err)
		}
		if slices.Contains(rep.MachineProved, fn) {
			t.Fatalf("changed code of %s proved equal to the MIR", fn)
		}
	}
	m, obj := llcObjectAArch64(t, "fact.hi", "armv8-a")
	// cmp x9, #2: the entry's test of argc, made #3.
	tampered := slices.Clone(obj)
	at := bytes.Index(tampered, []byte{0x3f, 0x09, 0x00, 0xf1})
	if at < 0 {
		t.Fatal("no cmp x9, #2 in llc's code")
	}
	tampered[at+1] = 0x0d
	notProved(t, m, tampered, m.Entry)

	// hi.addck's adds x0, x0, x1 made subs.
	tampered = slices.Clone(obj)
	at = bytes.Index(tampered, []byte{0x00, 0x00, 0x01, 0xab})
	if at < 0 {
		t.Fatal("no adds x0, x0, x1 in the runtime")
	}
	tampered[at+3] = 0xeb
	if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &backend.Report{}); err == nil {
		t.Fatal("a changed runtime helper was accepted")
	}

	// hi%flush's subs x8, x8, #1 inside its exclusive pair (the lock's
	// release) made #2.
	m, obj = llcObjectAArch64(t, "hi0.hi", "armv8-a")
	tampered = bytes.ReplaceAll(obj, []byte{0x08, 0x05, 0x00, 0xf1}, []byte{0x08, 0x09, 0x00, 0xf1})
	if bytes.Equal(tampered, obj) {
		t.Fatal("no subs x8, x8, #1 in llc's code")
	}
	notProved(t, m, tampered, "hi%flush")
}

// llcObjectRISCV lowers testdata file at opt 4 for baseline RISC-V
// (rv64gc) and compiles its LLVM IR with llc.
func llcObjectRISCV(t *testing.T, file string) (*backend.Module, []byte) {
	t.Helper()
	return llcObjectTarget(t, file, 4, backend.RISCV64, "rv64gc", "riscv64-unknown-linux-gnu")
}

// llc's RISC-V code is lifted (mclift_llvm_rv64.go) and proved: every
// function of these programs, compressed instructions throughout,
// argument parsing whose multiplication by 10 llc writes as shifted
// copies added, and cost's recursion.
func TestLLVMLiftsCorpusRISCV(t *testing.T) {
	for _, file := range []string{"fact.hi", "match.hi", "operators.hi", "cost.hi"} {
		t.Run(file, func(t *testing.T) {
			m, obj := llcObjectRISCV(t, file)
			var rep backend.Report
			if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
				t.Fatal(err)
			}
			if len(rep.MachineDecoded) != 0 || len(rep.MachineProved) != len(m.Functions) {
				t.Fatalf("proved %v, not proved %v", rep.MachineProved, rep.MachineDecoded)
			}
		})
	}
}

func TestLLVMLiftsRVV(t *testing.T) {
	m, obj := llcObjectTarget(t, "lifetimes_temporal.hi", 4, backend.RISCV64, "rva23u64", "riscv64-unknown-linux-gnu")
	var rep backend.Report
	if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.MachineDecoded) != 0 || len(rep.MachineProved) != len(m.Functions) {
		t.Fatalf("proved %v, not proved %v", rep.MachineProved, rep.MachineDecoded)
	}
	at := bytes.Index(obj, []byte{0x57, 0x70, 0x92, 0xcd})
	if at < 0 {
		t.Fatal("no vsetivli zero, 4, e64, m2, ta, ma in llc's code")
	}
	tampered := slices.Clone(obj)
	tampered[at+1], tampered[at+2] = 0xf0, 0x91
	rep = backend.Report{}
	if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.MachineDecoded) != 1 || rep.MachineDecoded[0].Function != m.Entry || !strings.Contains(rep.MachineDecoded[0].Reason, "value graphs") {
		t.Fatalf("expected a value graph mismatch for the shortened vector store, got %v", rep.MachineDecoded)
	}
	cpu, err := backend.ParseCPU(backend.RISCV64, "rva23u64,-v", nil)
	if err != nil {
		t.Fatal(err)
	}
	m.CPU = cpu
	rep = backend.Report{}
	if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.MachineDecoded) != 1 || rep.MachineDecoded[0].Function != m.Entry || !strings.Contains(rep.MachineDecoded[0].Reason, "without V") {
		t.Fatalf("expected RVV instructions rejected without V, got %v", rep.MachineDecoded)
	}
}

func TestLLVMRVVState(t *testing.T) {
	if _, err := exec.LookPath("llc"); err != nil {
		t.Skip("llc not installed")
	}
	cpu, err := backend.ParseCPU(backend.RISCV64, "rva23u64", nil)
	if err != nil {
		t.Fatal(err)
	}
	const triple = "riscv64-unknown-linux-gnu"
	const set = "vsetivli zero, 1, e64, m2, ta, ma; "
	const init = set + "vmv.v.i v8, 1; "
	const four = "vsetivli zero, 4, e64, m2, ta, ma; "
	const slide = four + "vslide1down.vx v8, v8, zero; "
	const read = "vmv.x.s a0, v8"
	const call = "li a0, 0; li a1, 0; call hi.addck; "
	const ecall = "li a0, 0; li a7, 57; ecall; "
	cases := []struct{ name, asm, reject string }{
		{"undisturbed", four + "vid.v v8; vsetivli zero, 1, e64, m2, tu, ma; vmv.v.i v8, 7; " + slide + read, ""},
		{"agnostic", four + "vid.v v8; " + init + slide + read, "v8 element 1 holds no lifted value"},
		{"zero", init + "vsetivli zero, 0, e64, m2, ta, ma; vmv.v.x v8, t1; vle64.v v8, (t2); " + read, ""},
		{"register", "li t0, 1; vsetvli t1, t0, e64, m2, ta, ma; vmv.v.x v8, t1; " + read, ""},
		{"keepVL", init + "vsetvli zero, zero, e64, m2, tu, ma; vadd.vi v8, v8, 0; " + read, ""},
		{"changeVLMax", init + "vsetvli zero, zero, e64, m1, tu, ma; " + read, "changes VLMAX"},
		{"unknownVL", "vsetvli t0, zero, e64, m2, ta, ma; " + init + read, "vector length not a constant"},
		{"scalar", set + "li t0, 1; vmv.s.x v9, t0; vmv.x.s a0, v9", ""},
		{"high", set + "li t0, 1; vmv.s.x v9, t0; vzext.vf2 v8, v9; " + read, ""},
		{"low", init + "vzext.vf2 v8, v8; " + read, "invalid vector extension overlap"},
		{"fractional", set + "li t0, 1; vmv.s.x v9, t0; vzext.vf4 v8, v9; " + read, "invalid vector extension overlap"},
		{"sourceEMUL", "vsetivli zero, 1, e64, m4, ta, ma; vzext.vf2 v8, v13; " + read, "misaligned vector group"},
		{"signed", set + "li t0, 255; vmv.s.x v12, t0; vsext.vf8 v8, v12; vadd.vi v8, v8, 2; " + read, ""},
		{"prefix", four + "vmv.v.i v8, 1; vmv.s.x v9, zero; " + read, ""},
		{"alias", four + "vmv.v.i v8, 1; vmv.s.x v9, zero; " + slide + read, "v8 element 2 holds no lifted value"},
		{"destination", set + "vmv.v.i v31, 1; vmv.x.s a0, v31", "misaligned vector group"},
		{"source1", init + "vadd.vv v8, v8, v9; " + read, "misaligned vector group"},
		{"source2", init + "vadd.vv v8, v9, v8; " + read, "misaligned vector group"},
		{"load", init + "vle64.v v9, (sp); " + read, "misaligned vector group"},
		{"store", init + "vse64.v v9, (sp); " + read, "misaligned vector group"},
		{"masked", init + "vadd.vi v8, v8, 0, v0.t; " + read, "masked vector instruction"},
		{"maskedStore", init + "vse64.v v8, (sp), v0.t; " + read, "masked vector access"},
		{"vlmax", "vsetivli zero, 3, e64, m1, ta, ma; " + init + read, "vector length 3 above 2"},
		{"limit", "vsetivli zero, 5, e64, m4, ta, ma; " + init + read, "above 4 tracked elements"},
		{"callType", init + call + read, "unknown vector type"},
		{"callData", init + call + set + read, "v8 element 0 holds no lifted value"},
		{"syscallType", init + ecall + read, "unknown vector type"},
		{"syscallData", init + ecall + set + read, "v8 element 0 holds no lifted value"},
	}
	m := &backend.Module{Entry: cases[0].name, Target: backend.RISCV64, CPU: cpu}
	one := backend.Term{Kind: backend.TermReturn, Value: backend.Value{Kind: backend.Immediate, Imm: 1}}
	for _, tc := range cases {
		m.Functions = append(m.Functions, backend.Function{Name: tc.name, Result: backend.ClassInt, Blocks: []backend.Block{{Label: "entry", Term: one}}})
	}
	ir, err := codegen.LLVM(m, triple, nil)
	if err != nil {
		t.Fatal(err)
	}
	var asm bytes.Buffer
	for _, tc := range cases {
		before, rest, ok := bytes.Cut(ir, []byte("ret i64 1\n"))
		if !ok {
			t.Fatal("missing constant return in LLVM IR")
		}
		asm.Write(before)
		asm.WriteString(`%out = call i64 asm sideeffect "` + tc.asm + `", "={x10}"()` + "\n  ret i64 %out\n")
		ir = rest
	}
	asm.Write(ir)
	obj, err := codegen.LLVMObject(asm.Bytes(), triple)
	if err != nil {
		t.Fatal(err)
	}
	var rep backend.Report
	if err := backend.ValidateLLVMObject(m, obj, codegen.LLVMSymbols(m), &rep); err != nil {
		t.Fatal(err)
	}
	reasons := map[string]string{}
	for _, gap := range rep.MachineDecoded {
		reasons[gap.Function] = gap.Reason
	}
	for _, tc := range cases {
		if slices.Contains(rep.MachineProved, tc.name) != (tc.reject == "") || !strings.Contains(reasons[tc.name], tc.reject) {
			t.Errorf("%s: got %q, want %q", tc.name, reasons[tc.name], tc.reject)
		}
	}
}

// Changed RISC-V code is not proved: the entry's test of argc (c.li a2,
// 2 made 3); and a changed runtime helper (hi.addck's add made sub) is
// rejected.
func TestLLVMRISCVMutations(t *testing.T) {
	m, obj := llcObjectRISCV(t, "fact.hi")
	f, err := elf.NewFile(bytes.NewReader(obj))
	if err != nil {
		t.Fatal(err)
	}
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	text := f.Section(".text")
	entry := -1
	for _, s := range syms {
		if s.Name == "hi.entry" {
			entry = int(text.Offset + s.Value)
		}
	}
	if entry < 0 {
		t.Fatal("no hi.entry")
	}
	tampered := slices.Clone(obj)
	at := bytes.Index(tampered[entry:], []byte{0x09, 0x46}) // c.li a2, 2
	if at < 0 {
		t.Fatal("no c.li a2, 2 in hi.entry")
	}
	tampered[entry+at] = 0x0d // c.li a2, 3
	var rep backend.Report
	if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &rep); err != nil {
		t.Fatal(err)
	}
	if slices.Contains(rep.MachineProved, m.Entry) {
		t.Fatal("a changed comparison was proved equal to the MIR")
	}

	tampered = slices.Clone(obj)
	at = bytes.Index(tampered, []byte{0xb3, 0x02, 0xb5, 0x00}) // add t0, a0, a1
	if at < 0 {
		t.Fatal("no add t0, a0, a1 in the runtime")
	}
	tampered[at+3] = 0x40 // sub t0, a0, a1
	if err := backend.ValidateLLVMObject(m, tampered, codegen.LLVMSymbols(m), &backend.Report{}); err == nil {
		t.Fatal("a changed runtime helper was accepted")
	}
}
