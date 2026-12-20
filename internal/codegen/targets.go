package codegen

import (
	"fmt"

	"hilang/internal/backend"
	"hilang/internal/link"
)

// target is a fully resolved compilation target. All fields are immutable.
type target struct {
	triple  string
	backend backend.Target
	// machine is the ELF e_machine (0 for Wasm), osabi e_ident[EI_OSABI].
	machine uint16
	osabi   byte
	// freestanding targets run without an operating system: they get the
	// startup code of runtime.go and an ET_EXEC image at base, the
	// address their boards' loaders place a kernel image at.
	freestanding bool
	base         uint64
}

var targets = []target{
	{triple: "x86_64-unknown-linux-gnu", backend: backend.X86_64, machine: link.EMX86_64, osabi: 3},
	{triple: "aarch64-unknown-linux-gnu", backend: backend.AArch64, machine: link.EMAArch64, osabi: 3},
	{triple: "riscv64-unknown-linux-gnu", backend: backend.RISCV64, machine: link.EMRISCV, osabi: 3},
	// x86-64: the 1 MiB mark (Multiboot); AArch64: the QEMU virt board's
	// kernel address (RAM at 0x40000000, 512 KiB in); RISC-V: where
	// OpenSBI jumps to on the QEMU virt board.
	{triple: "x86_64-unknown-none-elf", backend: backend.X86_64, machine: link.EMX86_64, freestanding: true, base: 0x100000},
	{triple: "aarch64-unknown-none-elf", backend: backend.AArch64, machine: link.EMAArch64, freestanding: true, base: 0x40080000},
	{triple: "riscv64-unknown-none-elf", backend: backend.RISCV64, machine: link.EMRISCV, freestanding: true, base: 0x80200000},
	{triple: "wasm32-wasi", backend: backend.WASM32},
	{triple: "wasm32-wasi-threads", backend: backend.WASM32},
	{triple: "wasm64-wasi", backend: backend.WASM64},
	{triple: "bpfel-unknown-none", backend: backend.BPF, machine: 247},
}

// Supported returns the targets implemented by this package, in the
// canonical order used by the target matrix. The returned slice is a copy.
func Supported() []string {
	out := make([]string, len(targets))
	for i := range targets {
		out[i] = targets[i].triple
	}
	return out
}

// IsSupported reports whether triple is one of the supported targets.
func IsSupported(triple string) bool {
	_, err := lookupTarget(triple)
	return err == nil
}

// IsFreestanding reports whether triple runs without an operating system.
func IsFreestanding(triple string) bool {
	t, err := lookupTarget(triple)
	return err == nil && t.freestanding
}

func lookupTarget(triple string) (*target, error) {
	for i := range targets {
		if targets[i].triple == triple {
			return &targets[i], nil
		}
	}
	return nil, fmt.Errorf("codegen: unsupported target triple %q (supported: %v)", triple, Supported())
}

func (t *target) wasm() bool { return t.backend == backend.WASM32 || t.backend == backend.WASM64 }
func (t *target) bpf() bool  { return t.backend == backend.BPF }

// native reports whether the target's objects go through internal/link.
func (t *target) native() bool { return !t.wasm() && !t.bpf() }
