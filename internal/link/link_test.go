package link

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
)

// twoObjects is a program split over two x86-64 objects: main.o prints a
// string from its .rodata, increments a .data counter, calls helper in
// lib.o and exits with helper's result plus the counter.
func twoObjects() (*Object, *Object) {
	main := &Object{Name: "main.o", Machine: EMX86_64}
	code := []byte{
		0x48, 0x8d, 0x35, 0, 0, 0, 0, // lea rsi, [rip+msg]
		0xbf, 1, 0, 0, 0, // mov edi, 1
		0xba, 6, 0, 0, 0, // mov edx, 6
		0xb8, 1, 0, 0, 0, // mov eax, 1 (write)
		0x0f, 0x05, // syscall
		0xe8, 0, 0, 0, 0, // call helper
		0x48, 0x8b, 0x0d, 0, 0, 0, 0, // mov rcx, [rip+counter]
		0x48, 0x8d, 0x3c, 0x08, // lea rdi, [rax+rcx]
		0xb8, 60, 0, 0, 0, // mov eax, 60 (exit)
		0x0f, 0x05, // syscall
	}
	text := main.AddSection(&Section{Name: ".text", Type: SHTProgBits, Flags: SHFAlloc | SHFExec, Data: code, Align: 16})
	ro := main.AddSection(&Section{Name: ".rodata", Type: SHTProgBits, Flags: SHFAlloc, Data: []byte("hello\n"), Align: 8})
	data := main.AddSection(&Section{Name: ".data", Type: SHTProgBits, Flags: SHFAlloc | SHFWrite, Data: binary.LittleEndian.AppendUint64(nil, 7), Align: 8})
	main.AddSection(&Section{Name: ".bss", Type: SHTNoBits, Flags: SHFAlloc | SHFWrite, Size: 64, Align: 16})
	msg := main.AddSymbol(Symbol{Name: "msg", Section: ro, Size: 6, Type: STTObject})
	counter := main.AddSymbol(Symbol{Name: "counter", Section: data, Size: 8, Type: STTObject})
	main.AddSymbol(Symbol{Name: "_start", Section: text, Size: uint64(len(code)), Global: true, Type: STTFunc})
	helper := main.AddSymbol(Symbol{Name: "helper", Section: Undef, Global: true})
	main.Sections[text].Relocs = []Reloc{
		{Offset: 3, Type: 2, Symbol: msg, Addend: -4},
		{Offset: 25, Type: 4, Symbol: helper, Addend: -4},
		{Offset: 32, Type: 2, Symbol: counter, Addend: -4},
	}
	lib := &Object{Name: "lib.o", Machine: EMX86_64}
	ltext := lib.AddSection(&Section{Name: ".text", Type: SHTProgBits, Flags: SHFAlloc | SHFExec, Data: []byte{0xb8, 35, 0, 0, 0, 0xc3}, Align: 16})
	lib.AddSymbol(Symbol{Name: "helper", Section: ltext, Size: 6, Global: true, Type: STTFunc})
	return main, lib
}

func TestObjectRoundTrip(t *testing.T) {
	main, _ := twoObjects()
	blob, err := main.Write()
	if err != nil {
		t.Fatal(err)
	}
	back, err := Read("main.o", blob)
	if err != nil {
		t.Fatal(err)
	}
	again, err := back.Write()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(blob, again) {
		t.Fatal("writing a read object changes it")
	}
	if i := back.Section(".text"); i < 0 || len(back.Sections[i].Relocs) != 3 {
		t.Fatalf("relocations lost: %+v", back.Sections)
	}
}

func TestLinkTwoObjectsRuns(t *testing.T) {
	main, lib := twoObjects()
	var objs []*Object
	for _, o := range []*Object{main, lib} {
		blob, err := o.Write()
		if err != nil {
			t.Fatal(err)
		}
		r, err := Read(o.Name, blob)
		if err != nil {
			t.Fatal(err)
		}
		objs = append(objs, r)
	}
	exe, err := Link(objs, Options{Entry: "_start"})
	if err != nil {
		t.Fatal(err)
	}
	again, err := Link(objs, Options{Entry: "_start"})
	if err != nil || !bytes.Equal(exe, again) {
		t.Fatalf("link is not deterministic: %v", err)
	}
	f, err := elf.NewFile(bytes.NewReader(exe))
	if err != nil {
		t.Fatal(err)
	}
	if f.Type != elf.ET_DYN {
		t.Fatalf("type %s, want a static PIE", f.Type)
	}
	for _, p := range f.Progs {
		if p.Type == elf.PT_INTERP || p.Type == elf.PT_DYNAMIC {
			t.Fatalf("static PIE has %s", p.Type)
		}
	}
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]uint64{}
	for _, s := range syms {
		names[s.Name] = s.Value
	}
	if names["_start"] != f.Entry || names["helper"] == 0 || names["msg"] == 0 {
		t.Fatalf("symbols %v, entry %#x", names, f.Entry)
	}
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("running needs an x86-64 Linux host")
	}
	path := filepath.Join(t.TempDir(), "two")
	if err := os.WriteFile(path, exe, 0o755); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(path).Output()
	ee, ok := err.(*exec.ExitError)
	if !ok || ee.ExitCode() != 42 || string(out) != "hello\n" {
		t.Fatalf("run: %v, output %q", err, out)
	}
}

func TestUndefinedAndDuplicateSymbols(t *testing.T) {
	main, lib := twoObjects()
	if _, err := Link([]*Object{main}, Options{Entry: "_start"}); err == nil || !bytes.Contains([]byte(err.Error()), []byte(`"helper"`)) {
		t.Fatalf("missing helper: %v", err)
	}
	if _, err := Link([]*Object{main, lib, lib}, Options{Entry: "_start"}); err == nil {
		t.Fatal("duplicate helper accepted")
	}
}

func TestRelocationEncodings(t *testing.T) {
	word := func(machine uint16, typ uint32, insn uint32, S, P uint64, A int64) uint32 {
		t.Helper()
		data := binary.LittleEndian.AppendUint32(nil, insn)
		data = binary.LittleEndian.AppendUint32(data, 0x00008067) // jalr for CALL
		c := relocContext{data: data, S: S, A: A, P: P}
		if err := applyReloc(machine, typ, &c); err != nil {
			t.Fatal(err)
		}
		return binary.LittleEndian.Uint32(data)
	}
	// adrp x0, page(0x12345678) at 0x1000: immhi:immlo = 0x12344.
	if got := word(EMAArch64, 275, 0x90000000, 0x12345678, 0x1000, 0); got != 0x90000000|(0x12344&3)<<29|(0x12344>>2)<<5 {
		t.Fatalf("ADR_PREL_PG_HI21: %#x", got)
	}
	if got := word(EMAArch64, 277, 0x91000000, 0x12345678, 0, 0); got != 0x91000000|0x678<<10 {
		t.Fatalf("ADD_ABS_LO12_NC: %#x", got)
	}
	if got := word(EMAArch64, 283, 0x94000000, 0x1000, 0x2000, 0); got != 0x94000000|(0x04000000-0x400) {
		t.Fatalf("CALL26: %#x", got)
	}
	// auipc: v = 0x1800 rounds up to hi 2, lo -0x800.
	if got := word(EMRISCV, rvPCRelHi20, 0x00000517, 0x2800, 0x1000, 0); got != 0x00000517|2<<12 {
		t.Fatalf("PCREL_HI20: %#x", got)
	}
	c := relocContext{data: binary.LittleEndian.AppendUint32(nil, 0x00050513), hiValue: 0x1800}
	if err := applyReloc(EMRISCV, rvPCRelLo12I, &c); err != nil || binary.LittleEndian.Uint32(c.data) != 0x80050513 {
		t.Fatalf("PCREL_LO12_I: %#x %v", binary.LittleEndian.Uint32(c.data), err)
	}
}
