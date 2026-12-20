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

// compileC compiles C sources with the system's cc into objects (skipping
// the test without one) and returns their contents by name.
func compileC(t *testing.T, flags []string, sources map[string]string) map[string][]byte {
	t.Helper()
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("no C compiler (cc) on PATH")
	}
	dir := t.TempDir()
	out := map[string][]byte{}
	for name, src := range sources {
		c := filepath.Join(dir, name+".c")
		o := filepath.Join(dir, name+".o")
		if err := os.WriteFile(c, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		args := append(append([]string{"-c", "-O2"}, flags...), c, "-o", o)
		if msg, err := exec.Command(cc, args...).CombinedOutput(); err != nil {
			t.Fatalf("cc %s: %v\n%s", name, err, msg)
		}
		data, err := os.ReadFile(o)
		if err != nil {
			t.Fatal(err)
		}
		out[name] = data
	}
	return out
}

// archive packs members into an ar(1) archive with the system's ar.
func archive(t *testing.T, members map[string][]byte) []byte {
	t.Helper()
	ar, err := exec.LookPath("ar")
	if err != nil {
		t.Skip("no archiver (ar) on PATH")
	}
	dir := t.TempDir()
	args := []string{"rcs", filepath.Join(dir, "lib.a")}
	for name, data := range members {
		p := filepath.Join(dir, name+".o")
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
		args = append(args, p)
	}
	if msg, err := exec.Command(ar, args...).CombinedOutput(); err != nil {
		t.Fatalf("ar: %v\n%s", err, msg)
	}
	data, err := os.ReadFile(filepath.Join(dir, "lib.a"))
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// x86Start is an x86-64 _start that installs the main thread's TLS the
// way the foreign-code startup object does (copy the image to the static
// block, point FS at the thread control block, whose first word points
// at itself), calls compute and exits with its result.
func x86Start() *Object {
	o := &Object{Name: "start.o", Machine: EMX86_64}
	code := []byte{
		0x48, 0x8d, 0x3d, 0, 0, 0, 0, // lea rdi, [rip+__hi_tls_block]
		0x48, 0x8d, 0x35, 0, 0, 0, 0, // lea rsi, [rip+__hi_tls_image]
		0x48, 0x8d, 0x0d, 0, 0, 0, 0, // lea rcx, [rip+__hi_tls_image_end]
		0x48, 0x29, 0xf1, // sub rcx, rsi
		0xf3, 0xa4, // rep movsb
		0x48, 0x8d, 0x35, 0, 0, 0, 0, // lea rsi, [rip+__hi_tls_tp]
		0x48, 0x89, 0x36, // mov [rsi], rsi
		0xbf, 0x02, 0x10, 0, 0, // mov edi, ARCH_SET_FS
		0xb8, 158, 0, 0, 0, // mov eax, arch_prctl
		0x0f, 0x05, // syscall
		0xe8, 0, 0, 0, 0, // call compute
		0x89, 0xc7, // mov edi, eax
		0xb8, 231, 0, 0, 0, // mov eax, exit_group
		0x0f, 0x05, // syscall
	}
	text := o.AddSection(&Section{Name: ".text", Type: SHTProgBits, Flags: SHFAlloc | SHFExec, Data: code, Align: 16})
	o.AddSymbol(Symbol{Name: "_start", Section: text, Size: uint64(len(code)), Global: true, Type: STTFunc})
	ref := func(name string, at uint64, typ uint32) {
		s := o.AddSymbol(Symbol{Name: name, Section: Undef, Global: true})
		o.Sections[text].Relocs = append(o.Sections[text].Relocs, Reloc{Offset: at, Type: typ, Symbol: s, Addend: -4})
	}
	ref("__hi_tls_block", 3, 2)
	ref("__hi_tls_image", 10, 2)
	ref("__hi_tls_image_end", 17, 2)
	ref("__hi_tls_tp", 29, 2)
	ref("compute", 49, 4)
	return o
}

const foreignMain = `
int counter = 3;
static __thread int local_tls = 5;
extern __thread int shared_tls;
extern int other;
extern int maybe(void) __attribute__((weak));
static int add1(int x) { return x + 1; }
static int add2(int x) { return x + 2; }
int (*const table[])(int) = { add1, add2 };
int bump(void);
long compute(void) {
	local_tls += 1;
	bump();
	return counter + local_tls + shared_tls + table[1](other) + (maybe ? maybe() : 100);
}
`

const foreignLib = `
int other = 10;
__thread int shared_tls = 6;
int bump(void) { return shared_tls++; }
`

// TestLinkForeignCObjects links objects a C compiler wrote (position
// independent by default, so extern data goes through GOTPCRELX and
// thread-locals through initial-exec GOTTPOFF), with the library half in
// a static archive: the GOT references are relaxed, the TLS accesses
// become local-exec, the undefined weak function reads 0, and the
// function-pointer table (absolute relocations in .data.rel.ro) makes the
// image a fixed-address static executable.
func TestLinkForeignCObjects(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("needs an x86-64 Linux host")
	}
	objs := compileC(t, []string{"-fno-stack-protector"}, map[string]string{"main": foreignMain, "lib": foreignLib})
	lib := archive(t, map[string][]byte{"lib": objs["lib"]})
	if !IsArchive(lib) {
		t.Fatal("ar did not write an archive")
	}
	a, err := ReadArchive("lib.a", lib)
	if err != nil {
		t.Fatal(err)
	}
	main, err := Read("main.o", objs["main"])
	if err != nil {
		t.Fatal(err)
	}
	exe, err := Link([]*Object{x86Start(), main}, Options{Entry: "_start", Archives: []*Archive{a}})
	if err != nil {
		t.Fatal(err)
	}
	f, err := elf.NewFile(bytes.NewReader(exe))
	if err != nil {
		t.Fatal(err)
	}
	if f.Type != elf.ET_EXEC {
		t.Fatalf("type %s: an absolute function table needs a fixed-address image", f.Type)
	}
	var tls *elf.Prog
	for _, p := range f.Progs {
		switch p.Type {
		case elf.PT_INTERP, elf.PT_DYNAMIC:
			t.Fatalf("static executable has %s", p.Type)
		case elf.PT_TLS:
			tls = p
		}
	}
	if tls == nil || tls.Filesz != 8 || tls.Memsz != 8 {
		t.Fatalf("PT_TLS %+v: want the 8-byte image of local_tls and shared_tls", tls)
	}
	if got := run(t, exe); got != 3+6+7+12+100 {
		t.Fatalf("exit %d, want %d", got, 3+6+7+12+100)
	}
}

// TestLinkForeignPIE keeps a static PIE when the C code needs no
// link-time address: GOT references to defined data are relaxed to
// rip-relative addressing.
func TestLinkForeignPIE(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("needs an x86-64 Linux host")
	}
	objs := compileC(t, []string{"-fno-stack-protector", "-fPIE"}, map[string]string{"main": `
extern int other;
extern __thread int shared_tls;
int bump(void);
long compute(void) { bump(); return other + shared_tls; }
`, "lib": foreignLib})
	main, err := Read("main.o", objs["main"])
	if err != nil {
		t.Fatal(err)
	}
	lib, err := Read("lib.o", objs["lib"])
	if err != nil {
		t.Fatal(err)
	}
	exe, err := Link([]*Object{x86Start(), main, lib}, Options{Entry: "_start"})
	if err != nil {
		t.Fatal(err)
	}
	f, err := elf.NewFile(bytes.NewReader(exe))
	if err != nil {
		t.Fatal(err)
	}
	if f.Type != elf.ET_DYN {
		t.Fatalf("type %s, want a static PIE", f.Type)
	}
	if f.Section(".got") != nil {
		t.Fatal("GOT references to defined symbols were not relaxed")
	}
	if got := run(t, exe); got != 10+7 {
		t.Fatalf("exit %d, want 17", got)
	}
}

// TestArchiveMemberSelection loads exactly the members that resolve
// something, whatever their order.
func TestArchiveMemberSelection(t *testing.T) {
	objs := compileC(t, []string{"-fno-stack-protector"}, map[string]string{
		"a": "int b(void); int a(void) { return b() + 1; }",
		"b": "int b(void) { return 41; }",
		"c": "int unused(void) { return 0; }",
	})
	ar, err := ReadArchive("lib.a", archive(t, objs))
	if err != nil {
		t.Fatal(err)
	}
	user := &Object{Name: "user.o", Machine: ar.Members[0].Machine}
	user.AddSymbol(Symbol{Name: "a", Section: Undef, Global: true})
	got := selectMembers([]*Object{user}, []*Archive{ar})
	names := map[string]bool{}
	for _, o := range got[1:] {
		names[filepath.Base(o.Name)] = true
	}
	if len(got) != 3 || !names["lib.a(a.o)"] || !names["lib.a(b.o)"] {
		t.Fatalf("selected %v", names)
	}
}

// TestCommonAndWeakDefinitions: a strong definition replaces a common
// (tentative) one and a weak one; two weak definitions keep the first.
func TestCommonAndWeakDefinitions(t *testing.T) {
	if runtime.GOARCH != "amd64" || runtime.GOOS != "linux" {
		t.Skip("needs an x86-64 Linux host")
	}
	objs := compileC(t, []string{"-fno-stack-protector", "-fcommon"}, map[string]string{
		"main": `int shared; __attribute__((weak)) int pick(void) { return 1; }
long compute(void) { return shared + pick(); }`,
		"lib": `int shared = 40; int pick(void) { return 2; }`,
	})
	var in []*Object
	for _, n := range []string{"main", "lib"} {
		o, err := Read(n+".o", objs[n])
		if err != nil {
			t.Fatal(err)
		}
		in = append(in, o)
	}
	exe, err := Link(append([]*Object{x86Start()}, in...), Options{Entry: "_start"})
	if err != nil {
		t.Fatal(err)
	}
	if got := run(t, exe); got != 42 {
		t.Fatalf("exit %d, want 42", got)
	}
}

func run(t *testing.T, exe []byte) int {
	t.Helper()
	path := filepath.Join(t.TempDir(), "prog")
	if err := os.WriteFile(path, exe, 0o755); err != nil {
		t.Fatal(err)
	}
	err := exec.Command(path).Run()
	if err == nil {
		return 0
	}
	ee, ok := err.(*exec.ExitError)
	if !ok || ee.ExitCode() < 0 {
		t.Fatalf("run: %v", err)
	}
	return ee.ExitCode()
}

// TestTLSRelaxationEncodings checks the x86-64 initial-exec rewrites and
// the AArch64 GOT-pair rewrite on single instructions.
func TestTLSRelaxationEncodings(t *testing.T) {
	// mov rax, [rip+x@gottpoff] → mov rax, imm32 (tpoff −16).
	data := []byte{0x48, 0x8b, 0x05, 0, 0, 0, 0}
	c := relocContext{data: data, at: 3, S: 0x2000, A: -4, relaxed: true, tpBias: -0x2010}
	if err := applyReloc(EMX86_64, uint32(elf.R_X86_64_GOTTPOFF), &c); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(data, []byte{0x48, 0xc7, 0xc0, 0xf0, 0xff, 0xff, 0xff}) {
		t.Fatalf("IE→LE mov: % x", data)
	}
	// ldr x1, [x2, #:got_lo12:sym] → add x1, x2, #:lo12:sym.
	word := binary.LittleEndian.AppendUint32(nil, 0xf9400041)
	c = relocContext{data: word, S: 0x12345678, relaxed: true}
	if err := applyReloc(EMAArch64, uint32(elf.R_AARCH64_LD64_GOT_LO12_NC), &c); err != nil {
		t.Fatal(err)
	}
	if got := binary.LittleEndian.Uint32(word); got != 0x91000041|0x678<<10 {
		t.Fatalf("GOT ldr → add: %#08x", got)
	}
	// ld a0, lo(a0) paired with a relaxed GOT_HI20 → addi a0, a0, lo.
	word = binary.LittleEndian.AppendUint32(nil, 0x00053503)
	c = relocContext{data: word, hiValue: 0x1234, relaxed: true}
	if err := applyReloc(EMRISCV, rvPCRelLo12I, &c); err != nil {
		t.Fatal(err)
	}
	if got := binary.LittleEndian.Uint32(word); got != 0x00050513|0x234<<20 {
		t.Fatalf("GOT ld → addi: %#08x", got)
	}
}
