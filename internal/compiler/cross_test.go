package compiler

import (
	"os/exec"
	"testing"
)

// qemuMachines are the emulated machines the cross-target tests run on:
// for each architecture the baseline CPU, emulated by a model without the
// extensions (so an instruction the baseline must not use faults), and a
// CPU with every extension the backend uses.
var qemuMachines = []struct{ triple, cpu, emulator, model string }{
	{"aarch64-unknown-linux-gnu", "armv8-a", "qemu-aarch64", "cortex-a53"},
	{"aarch64-unknown-linux-gnu", "armv8.9-a", "qemu-aarch64", "max"},
	{"riscv64-unknown-linux-gnu", "rv64gc", "qemu-riscv64", "rv64,zba=false,zbb=false,zbs=false,zicond=false"},
	{"riscv64-unknown-linux-gnu", "rva23u64", "qemu-riscv64", "max"},
}

// Every execution case runs on AArch64 and RISC-V under qemu user-mode
// emulation with the same exit code and output as on the host.
func TestCrossTargetsRunUnderQemu(t *testing.T) {
	t.Parallel()
	for _, m := range qemuMachines {
		t.Run(m.triple+"/"+m.cpu, func(t *testing.T) {
			t.Parallel()
			qemu, err := exec.LookPath(m.emulator)
			if err != nil {
				t.Skipf("%s not installed; %s not executed", m.emulator, m.triple)
			}
			for _, tc := range executionCases {
				path := compileCase(t, tc, m.triple, m.cpu)
				runExecutable(t, exec.Command(qemu, "-cpu", m.model, path), tc, m.triple+" "+m.cpu)
			}
		})
	}
}
