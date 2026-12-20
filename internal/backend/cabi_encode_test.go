package backend

import (
	"encoding/binary"
	"strings"
	"testing"

	"golang.org/x/arch/arm64/arm64asm"
	"golang.org/x/arch/riscv64/riscv64asm"
	"golang.org/x/arch/x86/x86asm"
)

// containsInOrder reports the first of want's instructions missing from
// listing in order, or "".
func containsInOrder(listing, want []string) string {
	i := 0
	for _, line := range listing {
		if i < len(want) && line == want[i] {
			i++
		}
	}
	if i < len(want) {
		return want[i]
	}
	return ""
}

func armListing(t *testing.T, words []uint32) []string {
	t.Helper()
	out := make([]string, len(words))
	for i, w := range words {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], w)
		in, err := arm64asm.Decode(b[:])
		if err != nil {
			t.Fatalf("word %d %#08x: %v", i, w, err)
		}
		out[i] = arm64asm.GNUSyntax(in)
	}
	return out
}

func riscvListing(t *testing.T, code []byte) []string {
	t.Helper()
	var out []string
	for at := 0; at < len(code); at += 4 {
		in, err := riscv64asm.Decode(code[at : at+4])
		if err != nil {
			t.Fatalf("offset %#x: %v", at, err)
		}
		out = append(out, riscv64asm.GNUSyntax(in))
	}
	return out
}

// The arena record of the running thread, decoded with golang.org/x/arch:
// tpidr_el0 − 32 on AArch64, tp − 32 on RISC-V, fs:[0] + 0x40 on x86-64.
func TestEncodeArenaRecordAddress(t *testing.T) {
	arm := &armEncoder{labels: map[string]int{}, heap: true}
	arm.cLeave()
	if miss := containsInOrder(armListing(t, arm.code), []string{
		"mrs x16, s3_3_c13_c0_2", "sub x16, x16, #0x20", "str x28, [x16]",
	}); miss != "" {
		t.Errorf("AArch64: missing %q in %q", miss, armListing(t, arm.code))
	}
	rv := &riscvEncoder{labels: map[string]int{}, heap: true}
	rv.cLeave()
	if miss := containsInOrder(riscvListing(t, rv.code), []string{"addi x5,x4,-32", "sd x27,0(x5)"}); miss != "" {
		t.Errorf("RISC-V: missing %q in %q", miss, riscvListing(t, rv.code))
	}
	x := &x86Encoder{heap: true}
	x.cLeave()
	tp, err := x86asm.Decode(x.code, 64)
	if err != nil {
		t.Fatal(err)
	}
	// mov r11, fs:[0]: the TCB's self pointer.
	if src, ok := tp.Args[1].(x86asm.Mem); tp.Op != x86asm.MOV || tp.Args[0] != x86asm.R11 || !ok ||
		src != (x86asm.Mem{Segment: x86asm.FS, Scale: 1}) || tp.MemBytes != 8 {
		t.Errorf("x86-64: thread pointer load %s", x86asm.GNUSyntax(tp, 0, nil))
	}
	store, err := x86asm.Decode(x.code[tp.Len:], 64)
	if got := x86asm.GNUSyntax(store, 0, nil); err != nil || got != "mov %r15,0x40(%r11)" {
		t.Errorf("x86-64: record store %q, %v", got, err)
	}
}

// spawn in a program that links C code gives the child a TLS area: the
// image copied to its block, CLONE_SETTLS at its thread pointer, and on
// AArch64 and RISC-V the task's word below the area.
func TestEncodeSpawnThreadArea(t *testing.T) {
	arm := &armEncoder{labels: map[string]int{}, heap: true, threadAreas: true}
	if err := arm.spawn(Inst{Op: OpSpawn, Target: "f", Args: []Value{regValue(armX9)}}); err != nil {
		t.Fatal(err)
	}
	armList := armListing(t, arm.code)
	if miss := containsInOrder(armList, []string{
		"sub x11, x11, x10",
		"and x1, x1, #0xfffffffffffff000",
		"cmp x13, x14",
		"ldrb w15, [x13],#1",
		"strb w15, [x12],#1",
		"sub x3, x3, x10",
		"add x3, x3, x1",
		"sub x1, x1, #0x10",
		"str x9, [x1]",
		"mov x2, x9",
		"mov x4, x9",
		"svc #0x0",
	}); miss != "" {
		t.Errorf("AArch64: missing %q in\n%s", miss, strings.Join(armList, "\n"))
	}
	for _, line := range armList {
		if line == "mov x3, xzr" {
			t.Errorf("AArch64: the clone's tls argument is cleared:\n%s", strings.Join(armList, "\n"))
		}
	}

	rv := &riscvEncoder{labels: map[string]int{}, heap: true, threadAreas: true}
	if err := rv.spawn(Inst{Op: OpSpawn, Target: "f", Args: []Value{regValue(riscvT3)}}); err != nil {
		t.Fatal(err)
	}
	rvList := riscvListing(t, rv.code)
	if miss := containsInOrder(rvList, []string{
		"sub x30,x30,x29",
		"and x11,x11,x5",
		"lbu x5,0(x6)",
		"sb x5,0(x31)",
		"sub x13,x13,x29",
		"add x13,x13,x11",
		"addi x11,x11,-16",
		"sd x28,0(x11)",
		"ecall",
	}); miss != "" {
		t.Errorf("RISC-V: missing %q in\n%s", miss, strings.Join(rvList, "\n"))
	}

	x := &x86Encoder{heap: true, threadAreas: true}
	x.threadArea()
	type decoded struct {
		at   int
		in   x86asm.Inst
		text string
	}
	var insts []decoded
	for at := 0; at < len(x.code); {
		in, err := x86asm.Decode(x.code[at:], 64)
		if err != nil {
			t.Fatalf("x86-64 offset %#x: %v", at, err)
		}
		insts = append(insts, decoded{at, in, x86asm.GNUSyntax(in, 0, nil)})
		at += in.Len
	}
	var listing []string
	index := map[int]int{}
	for i, d := range insts {
		listing = append(listing, d.text)
		index[d.at] = i
	}
	if miss := containsInOrder(listing, []string{
		"sub %r9,%rcx",
		"sub %rcx,%rsi",
		"and $-0x1000,%rsi",
		"cmp %r11,%r10",
		"movzbl (%r10),%eax",
		"mov %al,(%r8)",
		"mov 0x28(%r8),%rax",
		"mov %r8,(%r8)",
		"mov %rax,0x28(%r8)",
	}); miss != "" {
		t.Fatalf("x86-64: missing %q in\n%s", miss, strings.Join(listing, "\n"))
	}
	// The copy loop: jae leaves it for the thread pointer's lea, jmp
	// returns to the cmp.
	for i, d := range insts {
		rel, ok := d.in.Args[0].(x86asm.Rel)
		if !ok || d.in.Op != x86asm.JAE && d.in.Op != x86asm.JMP {
			continue
		}
		to, ok := index[d.at+d.in.Len+int(rel)]
		if !ok {
			t.Fatalf("x86-64: %s at %#x jumps between instructions", d.text, d.at)
		}
		switch {
		case d.in.Op == x86asm.JMP && insts[to].text != "cmp %r11,%r10":
			t.Errorf("x86-64: the loop's jmp returns to %q", insts[to].text)
		case d.in.Op == x86asm.JAE && (to != i+6 || insts[to].in.Op != x86asm.LEA):
			t.Errorf("x86-64: the loop's exit goes to %q", insts[to].text)
		}
	}
}
