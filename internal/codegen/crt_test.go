package codegen

import (
	"strings"
	"testing"

	"golang.org/x/arch/arm64/arm64asm"
	"golang.org/x/arch/riscv64/riscv64asm"
	"golang.org/x/arch/x86/x86asm"
)

// crtListing assembles the startup object's code for machine and
// disassembles every instruction with golang.org/x/arch, an encoder
// written independently of the hand-encoded words in crt.go.
func crtListing(t *testing.T, gen func(*asm), decode func([]byte) (string, int, error)) []string {
	t.Helper()
	var a asm
	gen(&a)
	if err := a.resolve(); err != nil {
		t.Fatal(err)
	}
	var out []string
	for at := 0; at < len(a.code); {
		text, n, err := decode(a.code[at:])
		if err != nil {
			t.Fatalf("offset %#x: %v", at, err)
		}
		out = append(out, text)
		at += n
	}
	return out
}

// wantInOrder checks that want's instructions occur in listing in order.
func wantInOrder(t *testing.T, listing, want []string) {
	t.Helper()
	i := 0
	for _, line := range listing {
		if i < len(want) && line == want[i] {
			i++
		}
	}
	if i < len(want) {
		t.Errorf("missing %q (after %q) in the listing:\n%s", want[i], want[max(i-1, 0)], strings.Join(listing, "\n"))
	}
}

func TestCRTDecodesAArch64(t *testing.T) {
	listing := crtListing(t, arm64CRT, func(b []byte) (string, int, error) {
		in, err := arm64asm.Decode(b[:4])
		return arm64asm.GNUSyntax(in), 4, err
	})
	wantInOrder(t, listing, []string{
		"mov x19, sp",
		"cmp x1, x2",
		"ldrb w3, [x1],#1",
		"strb w3, [x0],#1",
		"msr s3_3_c13_c0_2, x0", // tpidr_el0
		"ldr x0, [x19]",
		"add x1, x19, x0, lsl #3",
		"add x1, x1, #0x10",
		"ldr x2, [x1],#8",
		"ldp x2, x3, [x1],#16",
		"cmp x2, #0x19", // AT_RANDOM
		"ldr x3, [x3]",
		"and x3, x3, #0xffffffffffffff00",
		"str x3, [x4]",
		"cmp x20, x21",
		"ldr x9, [x20],#8",
		"ldr x0, [x19]",
		"add x1, x19, #0x8",
		"add x2, x1, x0, lsl #3",
		"add x2, x2, #0x8",
		"blr x9",
		"mov x0, #0x2",
		"mov x2, #0x20", // the message's length
		"mov x8, #0x40", // write
		"svc #0x0",
		"mov x0, #0x51", // stackSmashExitCode
		"mov x8, #0x5e", // exit_group
		"svc #0x0",
	})
}

func TestCRTDecodesRISCV(t *testing.T) {
	listing := crtListing(t, riscvCRT, func(b []byte) (string, int, error) {
		in, err := riscv64asm.Decode(b[:4])
		return riscv64asm.GNUSyntax(in), 4, err
	})
	wantInOrder(t, listing, []string{
		"mv x8,x2", // s0 = sp
		"lbu x5,0(x11)",
		"sb x5,0(x10)",
		"auipc x4,0x0", // tp
		"ld x10,0(x8)",
		"slli x11,x10,0x3",
		"add x11,x11,x8",
		"addi x11,x11,16",
		"li x13,25", // AT_RANDOM
		"ld x12,8(x11)",
		"ld x12,0(x12)",
		"andi x12,x12,-256",
		"sd x12,0(x13)",
		"jalr x5",
		"li x10,2",
		"li x12,32",
		"li x17,64", // write
		"ecall",
		"li x10,81",
		"li x17,94", // exit_group
		"ecall",
	})
}

func TestCRTDecodesX86(t *testing.T) {
	listing := crtListing(t, x86CRT, func(b []byte) (string, int, error) {
		in, err := x86asm.Decode(b, 64)
		return x86asm.GNUSyntax(in, 0, nil), in.Len, err
	})
	wantInOrder(t, listing, []string{
		"mov %rsp,%r12",
		"sub %rsi,%rcx",
		"rep movsb %ds:(%rsi),%es:(%rdi)",
		"mov %rbx,(%rbx)",
		"mov $0x1002,%edi", // ARCH_SET_FS
		"mov $0x9e,%eax",   // arch_prctl
		"syscall",
		"mov (%r12,%riz),%rax",
		"lea 0x10(%r12,%rax,8),%rcx",
		"cmp $0x19,%rdx",
		"mov 0x8(%rcx),%rdx",
		"xor %dl,%dl",
		"mov %rdx,0x28(%rbx)",
		"mov (%r12,%riz),%rdi",
		"lea 0x8(%r12,%riz),%rsi",
		"lea 0x8(%rsi,%rdi,8),%rdx",
		"callq *(%r13)",
		"mov $0x51,%edi",
		"mov $0xe7,%eax",
	})
}
