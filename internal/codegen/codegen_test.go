package codegen

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/hash"
	"hilang/internal/link"
)

// helloObject is an x86-64 entry that writes a constant-pool string and
// exits with 7: the string's address is a PC32 relocation.
func helloObject() *backend.Object {
	code := []byte{
		0x48, 0x8d, 0x35, 0, 0, 0, 0, // lea rsi, [rip+str]
		0xbf, 1, 0, 0, 0, // mov edi, 1
		0xba, 6, 0, 0, 0, // mov edx, 6
		0xb8, 1, 0, 0, 0, // mov eax, 1 (write)
		0x0f, 0x05, // syscall
		0xbf, 7, 0, 0, 0, // mov edi, 7
		0xb8, 231, 0, 0, 0, // mov eax, exit_group
		0x0f, 0x05, // syscall
	}
	rodata := binary.LittleEndian.AppendUint64(nil, 6)
	rodata = append(rodata, "hello\n\x00\x00"...)
	return &backend.Object{
		Target: backend.X86_64, Entry: "main", Text: code,
		Funcs:    []backend.FuncMap{{Name: "main", Start: 0, End: len(code), Entry: true}},
		Rodata:   rodata,
		DataSyms: []backend.DataSym{{Name: ".Lstr.hello", Offset: 8, Size: 7}},
		Relocs:   []backend.Reloc{{Offset: 3, Kind: backend.RelocX86PC32, Symbol: ".Lstr.hello", Addend: -4}},
	}
}

func TestExecutableResolvesConstantsAndRuns(t *testing.T) {
	v3, err := backend.ParseCPU(backend.X86_64, "x86-64-v3", nil)
	if err != nil {
		t.Fatal(err)
	}
	u := Unit{Triple: "x86_64-unknown-linux-gnu", Object: helloObject(), Manifest: []byte("manifest"), CPU: v3}
	exe, err := Executable(u, nil)
	if err != nil {
		t.Fatal(err)
	}
	again, err := Executable(u, nil)
	if err != nil || !bytes.Equal(exe, again) {
		t.Fatalf("executables differ between identical builds (%v)", err)
	}
	f, err := elf.NewFile(bytes.NewReader(exe))
	if err != nil {
		t.Fatal(err)
	}
	if f.Type != elf.ET_DYN || f.Section(".rodata") == nil {
		t.Fatalf("type %s, sections %v", f.Type, f.Sections)
	}
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	var start uint64
	for _, s := range syms {
		if s.Name == StartSymbol {
			start = s.Value
		}
	}
	if start == 0 || start != f.Entry {
		t.Fatalf("_start %#x, entry %#x", start, f.Entry)
	}
	note, err := f.Section(".note.gnu.build-id").Data()
	if err != nil {
		t.Fatal(err)
	}
	if id := hash.Bytes(u.Manifest); !bytes.Equal(note[16:], id[:]) {
		t.Fatalf("build-id %x is not the manifest's address", note[16:])
	}
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("running needs an x86-64 Linux host")
	}
	path := filepath.Join(t.TempDir(), "hello")
	if err := os.WriteFile(path, exe, 0o755); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(path).Output()
	ee, ok := err.(*exec.ExitError)
	if !ok || ee.ExitCode() != 7 || string(out) != "hello\n" {
		t.Fatalf("run: %v, output %q", err, out)
	}
}

func TestObjectKeepsRelocations(t *testing.T) {
	obj := helloObject()
	// A call to a function another object defines.
	obj.Text = append(obj.Text, 0xe8, 0, 0, 0, 0)
	obj.Funcs[0].End = len(obj.Text)
	obj.Relocs = append(obj.Relocs, backend.Reloc{Offset: len(obj.Text) - 4, Kind: backend.RelocX86PLT32, Symbol: "util::f", Addend: -4})
	data, err := Object(Unit{Triple: "x86_64-unknown-linux-gnu", Object: obj, Manifest: []byte("m")})
	if err != nil {
		t.Fatal(err)
	}
	o, err := link.Read("hello.o", data)
	if err != nil {
		t.Fatal(err)
	}
	text := o.Sections[o.Section(".text")]
	if len(text.Relocs) != 2 {
		t.Fatalf("relocations %+v", text.Relocs)
	}
	want := map[uint32]string{2: ".Lstr.hello", 4: "util::f"} // R_X86_64_PC32, R_X86_64_PLT32
	for _, r := range text.Relocs {
		if s := o.Symbols[r.Symbol]; want[r.Type] != s.Name || (r.Type == 4) != (s.Section == link.Undef) {
			t.Fatalf("relocation %+v against %+v", r, s)
		}
	}
	if _, err := Link("x86_64-unknown-linux-gnu", []string{"hello.o"}, [][]byte{data}, nil); err == nil || !strings.Contains(err.Error(), "util::f") {
		t.Fatalf("linking without util::f: %v", err)
	}
}

func TestFreestandingImageStartsWithStartup(t *testing.T) {
	// hi_main: mov w0, #3; ret
	code := binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, 0x52800060), 0xd65f03c0)
	obj := &backend.Object{Target: backend.AArch64, Entry: "main", Text: code,
		Funcs: []backend.FuncMap{{Name: "main", Start: 0, End: len(code), Entry: true}}}
	const arena = 3 << 20 // the program's arena, not the default
	exe, err := Executable(Unit{Triple: "aarch64-unknown-none-elf", Object: obj, Manifest: []byte("m"), Arena: arena}, nil)
	if err != nil {
		t.Fatal(err)
	}
	f, err := elf.NewFile(bytes.NewReader(exe))
	if err != nil {
		t.Fatal(err)
	}
	if f.Type != elf.ET_EXEC || f.Entry != 0x40080000 {
		t.Fatalf("type %s entry %#x", f.Type, f.Entry)
	}
	for _, p := range f.Progs {
		if p.Type == elf.PT_INTERP || p.Type == elf.PT_DYNAMIC {
			t.Fatalf("freestanding image has %s", p.Type)
		}
	}
	if bss := f.Section(".bss"); bss == nil || bss.Size < rtStackSize+arena || bss.Size >= rtStackSize+DefaultArenaBytes {
		t.Fatalf(".bss %+v", bss)
	}
	bin, err := Image(exe, "bin")
	if err != nil {
		t.Fatal(err)
	}
	// The image starts with _start, which first enables the FP/SIMD unit:
	// mov x0, #(3 << 20); msr cpacr_el1, x0.
	if w0, w1 := binary.LittleEndian.Uint32(bin), binary.LittleEndian.Uint32(bin[4:]); w0 != 0xd2a00600 || w1 != 0xd5181040 {
		t.Fatalf("image starts with %#08x %#08x, not _start's CPACR_EL1 setup", w0, w1)
	}
	hex, err := Image(exe, "hex")
	if err != nil || !bytes.HasPrefix(hex, []byte(":020000044008")) || !bytes.HasSuffix(hex, []byte(":00000001FF\n")) {
		t.Fatalf("Intel HEX: %v\n%s", err, hex[:min(len(hex), 64)])
	}
}

func TestLLVMIRAssemblesAndRuns(t *testing.T) {
	v := func(id int) backend.Value { return backend.Value{Kind: backend.VReg, ID: id} }
	imm := func(x uint64) backend.Value { return backend.Value{Kind: backend.Immediate, Imm: x} }
	m := &backend.Module{Entry: "main", Target: backend.X86_64, Functions: []backend.Function{{
		Name: "main",
		Blocks: []backend.Block{{Label: "entry", Insts: []backend.Inst{
			{Op: backend.OpArgv, Dst: v(0)},
			{Op: backend.OpLoad, Dst: v(1), A: v(0), B: imm(0)}, // argc
			{Op: backend.OpDiv, Dst: v(2), A: imm(84), B: v(1)},
		}, Term: backend.Term{Kind: backend.TermExit, Value: v(2)}}},
	}}}
	ir, err := LLVM(m, "x86_64-unknown-linux-gnu", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := exec.LookPath("llvm-as"); err != nil {
		t.Skip("llvm-as is not installed")
	}
	dir := t.TempDir()
	ll := filepath.Join(dir, "m.ll")
	if err := os.WriteFile(ll, ir, 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("llvm-as", ll, "-o", filepath.Join(dir, "m.bc")).CombinedOutput(); err != nil {
		t.Fatalf("llvm-as: %v\n%s\n%s", err, out, ir)
	}
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("running needs an x86-64 Linux host")
	}
	obj, err := LLVMObject(ir, "x86_64-unknown-linux-gnu")
	if err != nil {
		t.Skipf("llc: %v", err)
	}
	exe, err := LLVMLink(obj, "x86_64-unknown-linux-gnu", "elf", []byte("m"), hash.Hash{})
	if err != nil {
		t.Skipf("llc/ld.lld: %v", err)
	}
	path := filepath.Join(dir, "prog")
	if err := os.WriteFile(path, exe, 0o755); err != nil {
		t.Fatal(err)
	}
	for args, want := range map[string]int{"": 84, "x": 42, "a b c": 21} {
		err := exec.Command(path, strings.Fields(args)...).Run()
		if ee, ok := err.(*exec.ExitError); !ok || ee.ExitCode() != want {
			t.Fatalf("%q: %v, want exit %d", args, err, want)
		}
	}
}

// RISC-V's LLVM has no tailcc: mutual musttail calls between functions
// of different signatures, one with more words than argument registers
// and float parameters, must still be accepted by llc and become jumps.
func TestLLVMRISCVTailCallsWithoutTailcc(t *testing.T) {
	v := func(id int) backend.Value { return backend.Value{Kind: backend.VReg, ID: id} }
	imm := func(x uint64) backend.Value { return backend.Value{Kind: backend.Immediate, Imm: x} }
	wide := make([]backend.Class, 11)
	wide[10] = backend.ClassFloat
	args := make([]backend.Value, 11)
	for i := range args {
		args[i] = imm(uint64(i))
	}
	m := &backend.Module{Entry: "main", Target: backend.RISCV64, Functions: []backend.Function{
		{Name: "main", Blocks: []backend.Block{{Label: "entry", Insts: []backend.Inst{
			{Op: backend.OpCall, Dst: v(0), Target: "g", Args: []backend.Value{imm(5)}},
		}, Term: backend.Term{Kind: backend.TermExit, Value: v(0)}}}},
		{Name: "wide", Params: wide, Blocks: []backend.Block{{Label: "entry", Insts: []backend.Inst{
			{Op: backend.OpLoadParam, Dst: v(0), B: imm(9)},
			{Op: backend.OpCall, Dst: v(1), Target: "g", Args: []backend.Value{v(0)}},
		}, Term: backend.Term{Kind: backend.TermReturn, Value: v(1)}}}},
		{Name: "g", Params: []backend.Class{backend.ClassInt}, Blocks: []backend.Block{
			{Label: "entry", Insts: []backend.Inst{{Op: backend.OpLoadParam, Dst: v(0), B: imm(0)}},
				Term: backend.Term{Kind: backend.TermIf, Cmp: backend.CondEq, A: v(0), B: imm(0), Then: "done", Else: "more"}},
			{Label: "done", Term: backend.Term{Kind: backend.TermReturn, Value: imm(0)}},
			{Label: "more", Insts: []backend.Inst{
				{Op: backend.OpCall, Dst: v(1), Target: "wide", Args: args},
			}, Term: backend.Term{Kind: backend.TermReturn, Value: v(1)}},
		}},
	}}
	ir, err := LLVM(m, "riscv64-unknown-linux-gnu", nil)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(ir), "tailcc") || strings.Count(string(ir), "musttail call") != 2 {
		t.Fatalf("want two musttail calls under the C convention:\n%s", ir)
	}
	if _, err := exec.LookPath("llc"); err != nil {
		t.Skip("llc is not installed")
	}
	if _, err := LLVMObject(ir, "riscv64-unknown-linux-gnu"); err != nil {
		t.Fatalf("llc: %v\n%s", err, ir)
	}
}
