package verify

import (
	"encoding/binary"
	"os"
	"strings"
	"testing"

	"hilang/internal/compiler"
)

func TestBPFVMExecutesCompiledProgramsAndMatchesNative(t *testing.T) {
	t.Parallel()
	files := []string{
		"../../testdata/answer.hi",
		"../../testdata/fact.hi",
		"../../testdata/operators.hi",
		// main stays in .text and calls a function after it there.
		"../../testdata/bitcount.hi",
	}
	for _, path := range files {
		t.Run(path, func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			p := Program{Path: path, Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
			want, err := p.Native()
			if err != nil {
				t.Fatalf("native run failed: %v", err)
			}
			bpfObj, err := p.Build("bpfel-unknown-none", nil)
			if err != nil {
				t.Fatalf("bpf build failed: %v", err)
			}
			got, err := Run("bpfel-unknown-none", bpfObj)
			if err != nil {
				t.Fatalf("bpf vm failed: %v", err)
			}
			if !outcomesEqual(got, want) {
				t.Fatalf("bpf outcome %s != native %s", describe(got), describe(want))
			}
		})
	}
}

func TestBPFStaticVerifierRejectsUnsafePrograms(t *testing.T) {
	t.Parallel()
	insn := func(op, dst, src byte, off int16, imm int32) []byte {
		var b [8]byte
		b[0] = op
		b[1] = (src << 4) | (dst & 0xf)
		binary.LittleEndian.PutUint16(b[2:], uint16(off))
		binary.LittleEndian.PutUint32(b[4:], uint32(imm))
		return b[:]
	}
	tests := []struct {
		name string
		code []byte
	}{
		{
			name: "write-r10",
			code: append(insn(bpfClsALU64|bpfOpMOV|bpfSrcK, 10, 0, 0, 1), insn(bpfClsJMP|bpfJmpEXIT, 0, 0, 0, 0)...),
		},
		{
			name: "stack-oob",
			code: append(insn(bpfClsSTX|bpfSizeDW|bpfModeMEM, 10, 1, -520, 0), insn(bpfClsJMP|bpfJmpEXIT, 0, 0, 0, 0)...),
		},
		{
			name: "jump-oob",
			code: append(insn(bpfClsJMP|bpfJmpJA, 0, 0, 10, 0), insn(bpfClsJMP|bpfJmpEXIT, 0, 0, 0, 0)...),
		},
		{
			name: "no-exit-fallthrough",
			code: insn(bpfClsALU64|bpfOpMOV|bpfSrcK, 0, 0, 0, 42),
		},
		{
			name: "truncated-lddw",
			code: insn(bpfClsLD|bpfSizeDW|bpfModeIMM, 0, 0, 0, 1),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if err := VerifyBPF(tc.code); err == nil {
				t.Fatalf("VerifyBPF accepted unsafe program %s", tc.name)
			}
		})
	}
}

func TestFreestandingX86EmulatorMatchesNative(t *testing.T) {
	t.Parallel()
	files := []string{
		"../../testdata/answer.hi",
		"../../testdata/fact.hi",
		"../../testdata/operators.hi",
		"../../testdata/floats.hi",
		"../../testdata/reduce.hi",
	}
	for _, path := range files {
		t.Run(path, func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			p := Program{Path: path, Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
			want, err := p.Native()
			if err != nil {
				t.Fatalf("native run failed: %v", err)
			}
			elfImg, err := p.Build("x86_64-unknown-none-elf", nil)
			if err != nil {
				t.Fatalf("freestanding build failed: %v", err)
			}
			got, err := Run("x86_64-unknown-none-elf", elfImg)
			if err != nil {
				t.Fatalf("freestanding emulator failed: %v", err)
			}
			if !outcomesEqual(got, want) {
				t.Fatalf("freestanding %s != native %s", describe(got), describe(want))
			}
		})
	}
}

func TestFreestandingX86COM1UARTAndFirmwareImages(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::uart where
  fn main : Int =
    let u = print_string "hello-uart\n" in
    let v = print_int 1234 in
    7
`)
	// 1. ELF execution via COM1 UART + isa-debug-exit.
	elfImg, rep, err := compiler.Compile(src, compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Solver: "both", SourcePath: "uart.hi",
	})
	if err != nil {
		t.Fatalf("elf compile: %v (%v)", err, rep.Diagnostics)
	}
	got, err := RunFreestandingX86(elfImg)
	if err != nil {
		t.Fatalf("elf run: %v", err)
	}
	if got.Exit != 7 || got.Stdout != "hello-uart\n1234\n" {
		t.Fatalf("elf got %s, want exit 7 stdout %q", describe(got), "hello-uart\n1234\n")
	}

	// 2. Raw binary firmware image (--image=bin) round-trip execution.
	binImg, rep, err := compiler.Compile(src, compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Image: "bin", Solver: "both", SourcePath: "uart.hi",
	})
	if err != nil {
		t.Fatalf("bin compile: %v (%v)", err, rep.Diagnostics)
	}
	gotBin, err := RunFreestandingX86Raw(binImg)
	if err != nil {
		t.Fatalf("bin run: %v", err)
	}
	if !outcomesEqual(gotBin, got) {
		t.Fatalf("bin image %s != elf %s", describe(gotBin), describe(got))
	}

	// 3. Intel HEX firmware image (--image=hex) round-trip execution.
	hexImg, rep, err := compiler.Compile(src, compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Image: "hex", Solver: "both", SourcePath: "uart.hi",
	})
	if err != nil {
		t.Fatalf("hex compile: %v (%v)", err, rep.Diagnostics)
	}
	gotHex, err := RunFreestandingX86Hex(hexImg)
	if err != nil {
		t.Fatalf("hex run: %v", err)
	}
	if !outcomesEqual(gotHex, got) {
		t.Fatalf("hex image %s != elf %s", describe(gotHex), describe(got))
	}
}

func TestFreestandingX86IDTInterruptDeliveryAndUnhandledHalt(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::irq where
  handler onIRQ : interrupt<32> where
    op fire => ()

  fn main : Int =
    let u = print_string "main\n" in
    42
`)
	elfImg, rep, err := compiler.Compile(src, compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Solver: "both", SourcePath: "irq.hi",
	})
	if err != nil {
		t.Fatalf("compile: %v (%v)", err, rep.Diagnostics)
	}

	// Case 1: Inject declared external interrupt vector 32 once IDT & IF are armed.
	m := NewX86Machine()
	if err := m.LoadELF(elfImg); err != nil {
		t.Fatal(err)
	}
	if err := m.RunUntil(1_000_000, func(m *X86Machine) bool {
		return m.IDTLoaded && (m.RFLAGS&x86FlagIF != 0)
	}); err != nil {
		t.Fatal(err)
	}
	if !m.IDTLoaded || m.RFLAGS&x86FlagIF == 0 {
		t.Fatalf("runtime did not load IDT and enable interrupts (IDTLoaded=%v IF=%v)", m.IDTLoaded, m.RFLAGS&x86FlagIF != 0)
	}
	gate32, err := m.IDTGateAddress(32)
	if err != nil {
		t.Fatal(err)
	}
	gate33, err := m.IDTGateAddress(33)
	if err != nil {
		t.Fatal(err)
	}
	if gate32 == gate33 {
		t.Fatalf("declared vector 32 and unhandled vector 33 share the same gate %#x", gate32)
	}
	savedRIP := m.RIP
	m.Regs[11] = 0xdeadbeefcafebabe
	m.XMM[0] = [2]uint64{0x1122334455667788, 0x99aabbccddeeff00}
	if err := m.InjectInterrupt(32, false, 0); err != nil {
		t.Fatal(err)
	}
	stepsBefore := m.Steps
	if err := m.RunUntil(1_000_000, func(m *X86Machine) bool {
		return m.RIP == savedRIP
	}); err != nil {
		t.Fatal(err)
	}
	if m.RIP != savedRIP || m.Steps <= stepsBefore+10 {
		t.Fatalf("IRETQ did not execute stub & return to %#x (RIP=%#x steps=%d)", savedRIP, m.RIP, m.Steps-stepsBefore)
	}
	if m.Regs[11] != 0xdeadbeefcafebabe {
		t.Fatalf("interrupt stub clobbered R11: got %#x", m.Regs[11])
	}
	if m.XMM[0] != ([2]uint64{0x1122334455667788, 0x99aabbccddeeff00}) {
		t.Fatalf("interrupt stub clobbered XMM0: got %#x", m.XMM[0])
	}
	if err := m.Run(1_000_000); err != nil {
		t.Fatal(err)
	}
	if m.ExitCode != 42 || m.Stdout.String() != "main\n" {
		t.Fatalf("after irq: exit=%d stdout=%q", m.ExitCode, m.Stdout.String())
	}

	// Case 2: Inject unhandled interrupt vector 33 -> must halt with code 78.
	m2 := NewX86Machine()
	if err := m2.LoadELF(elfImg); err != nil {
		t.Fatal(err)
	}
	if err := m2.RunUntil(1_000_000, func(m *X86Machine) bool {
		return m.IDTLoaded && (m.RFLAGS&x86FlagIF != 0)
	}); err != nil {
		t.Fatal(err)
	}
	if err := m2.InjectInterrupt(33, false, 0); err != nil {
		t.Fatal(err)
	}
	if err := m2.Run(1_000_000); err != nil {
		t.Fatal(err)
	}
	if m2.ExitCode != 78 {
		t.Fatalf("unhandled interrupt exited %d, want 78", m2.ExitCode)
	}
}

func TestDifferentialExecutionMatrixAllTargetsAndCPULevels(t *testing.T) {
	t.Parallel()
	cases := []struct {
		file string
		args []string
	}{
		{"../../testdata/fact.hi", nil},
		{"../../testdata/operators.hi", nil},
		{"../../testdata/reduce.hi", nil},
		{"../../testdata/floats.hi", nil},
	}
	for _, tc := range cases {
		t.Run(tc.file, func(t *testing.T) {
			t.Parallel()
			src, err := os.ReadFile(tc.file)
			if err != nil {
				t.Fatal(err)
			}
			p := Program{Path: tc.file, Src: src, Opt: compiler.Options{Solver: "both", Opt: 4, OptSet: true}}
			results := DifferentialMatrix(p, tc.args...)
			passed := map[string]bool{}
			for _, r := range results {
				if r.Status == "fail" {
					t.Errorf("%s [%s] %s failed: %s", tc.file, r.Mode, r.Target, r.Detail)
				}
				if r.Status == "pass" {
					passed[r.Target] = true
				}
			}
			// Verify key matrix targets actually executed and passed.
			for _, must := range []string{"x86_64-unknown-none-elf", "wasm32-wasi", "wasm64-wasi", "interpreter"} {
				if !passed[must] {
					t.Errorf("%s: expected target %q to execute and pass (results: %+v)", tc.file, must, results)
				}
			}
			if !strings.HasSuffix(tc.file, "reduce.hi") {
				if !passed["custom/llvm"] {
					t.Errorf("%s: expected custom/llvm to pass", tc.file)
				}
			}
			if strings.HasSuffix(tc.file, "fact.hi") || strings.HasSuffix(tc.file, "operators.hi") {
				if !passed["bpfel-unknown-none"] {
					t.Errorf("%s: expected bpfel-unknown-none to pass", tc.file)
				}
			}
		})
	}
}
