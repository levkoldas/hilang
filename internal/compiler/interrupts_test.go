package compiler

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// A RISC-V timer interrupt (cause 5): the entry arms the timer through
// SBI for a time already past, so the interrupt is taken as the call
// returns; the handler writes through SBI and disarms the timer before
// returning into the entry, which then writes its last line.
const timerSource = `module example::timer where
  import std::sbi

  handler onTimer (sbi : cap<SBI>) : interrupt<5> where
    op fire =>
      let u = std::sbi::consoleWrite sbi "tick\n" in
      let v = std::sbi::setTimer sbi (0 - 1) in
      ()

  fn main (sbi : cap<SBI>) : Int ! {sbi} =
    let a = std::sbi::consoleWrite sbi "armed\n" in
    let b = std::sbi::setTimer sbi 0 in
    let d = std::sbi::consoleWrite sbi "back\n" in
    0
`

// A handler for the AArch64 synchronous exception from the current EL
// (entry 4) and the x86-64 breakpoint (vector 3): neither is raised, so
// the program runs through its table and stubs untouched.
func syncSource(vector string) string {
	return `module example::sync where
  handler onSync : interrupt<` + vector + `> where
    op fire => ()

  fn main : Int = let u = print_string "ok\n" in 0
`
}

func compileFreestanding(t *testing.T, triple, cpu, src string) []byte {
	t.Helper()
	out, rep, err := Compile([]byte(src), Options{Target: triple, TargetCPU: cpu, Emit: "elf", Solver: "z3", SourcePath: "irq.hi"})
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	return out
}

// runSystem boots image under qemu-system and returns its console output;
// the test is skipped when the emulator is not installed.
func runSystem(t *testing.T, emulator string, args ...string) string {
	t.Helper()
	path, err := exec.LookPath(emulator)
	if err != nil {
		t.Skipf("%s is not installed", emulator)
	}
	cmd := exec.Command(path, args...)
	var out bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &out
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("%s: %v\n%s", emulator, err, out.String())
		}
	case <-time.After(60 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatalf("%s did not halt:\n%s", emulator, out.String())
	}
	// The serial console may end lines with CR LF.
	return strings.ReplaceAll(out.String(), "\r\n", "\n")
}

func TestInterruptTimerRISCV(t *testing.T) {
	t.Parallel()
	image := compileFreestanding(t, "riscv64-unknown-none-elf", "rv64gc", timerSource)
	path := filepath.Join(t.TempDir(), "timer.elf")
	if err := os.WriteFile(path, image, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"-M", "virt", "-nographic", "-kernel", path}
	if qemu, err := exec.LookPath("qemu-system-riscv64"); err == nil {
		// OpenSBI from the emulator's own installation when it is not in
		// the default data directory.
		if bios := filepath.Join(filepath.Dir(qemu), "..", "share", "qemu", "opensbi-riscv64-generic-fw_dynamic.bin"); fileExists(bios) {
			args = append(args, "-bios", bios)
		}
	}
	out := runSystem(t, "qemu-system-riscv64", args...)
	if !strings.Contains(out, "armed\ntick\nback\n") {
		t.Fatalf("console:\n%s", out)
	}
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

func TestInterruptVectorsBootAArch64(t *testing.T) {
	t.Parallel()
	image := compileFreestanding(t, "aarch64-unknown-none-elf", "armv8-a", syncSource("4"))
	path := filepath.Join(t.TempDir(), "sync.elf")
	if err := os.WriteFile(path, image, 0o644); err != nil {
		t.Fatal(err)
	}
	out := runSystem(t, "qemu-system-aarch64", "-M", "virt", "-cpu", "cortex-a72", "-nographic", "-net", "none", "-kernel", path)
	if !strings.Contains(out, "ok\n") {
		t.Fatalf("console:\n%s", out)
	}
}

// The vector table of each ISA: its section, alignment, symbol and
// entries, and the stub of the declared vector.
func TestInterruptVectorTables(t *testing.T) {
	t.Parallel()
	cases := []struct {
		triple, cpu, vector string
		align, size         uint64
		check               func(t *testing.T, f *elf.File, table []byte, vectors uint64)
	}{
		{"aarch64-unknown-none-elf", "armv8-a", "4", 2048, 16 * 128, func(t *testing.T, f *elf.File, table []byte, _ uint64) {
			for n := range 16 {
				w := binary.LittleEndian.Uint32(table[128*n:])
				switch {
				case n == 4 && w&0xfc000000 != 0x14000000:
					t.Errorf("entry 4 is %#x, want a branch to its stub", w)
				case n != 4 && w != 0xd28009c0:
					t.Errorf("entry %d is %#x, want mov x0, #78", n, w)
				}
			}
			stub := words(table[16*128:])
			if !containsWord(stub, 0xd69f03e0) || !containsWord(stub, 0xd5384020) {
				t.Error("the stub has no eret or does not save ELR_EL1")
			}
		}},
		{"riscv64-unknown-none-elf", "rv64gc", "5", 256, 0, func(t *testing.T, f *elf.File, table []byte, _ uint64) {
			for n := range 16 {
				if w := binary.LittleEndian.Uint32(table[4*n:]); w&0xfff != 0x06f {
					t.Errorf("entry %d is %#x, want j", n, w)
				}
			}
			stub := words(table[64:])
			if !containsWord(stub, 0x10200073) || !containsWord(stub, 0x141022f3) {
				t.Error("the stub has no sret or does not save sepc")
			}
		}},
		{"x86_64-unknown-none-elf", "x86-64", "3", 16, 0, func(t *testing.T, f *elf.File, table []byte, vectors uint64) {
			gates := map[uint64]int{}
			for n := range 256 {
				gates[binary.LittleEndian.Uint64(table[8*n:])]++
			}
			stub := binary.LittleEndian.Uint64(table[8*3:])
			if len(gates) != 2 || gates[stub] != 1 {
				t.Errorf("gates %v: want vector 3's stub and one shared unhandled stub", gates)
			}
			if stub < vectors || stub >= vectors+uint64(len(table)) {
				t.Errorf("vector 3's stub %#x is outside .text.vectors", stub)
			}
			if !bytes.Contains(table, []byte{0x48, 0xcf}) || !bytes.Contains(table, []byte{0x0f, 0x11, 0x84, 0x24}) {
				t.Error("the stub has no iretq or does not save xmm0")
			}
		}},
	}
	for _, c := range cases {
		t.Run(c.triple, func(t *testing.T) {
			t.Parallel()
			image := compileFreestanding(t, c.triple, c.cpu, syncSource(c.vector))
			f, err := elf.NewFile(bytes.NewReader(image))
			if err != nil {
				t.Fatal(err)
			}
			sec := f.Section(".text.vectors")
			if sec == nil {
				t.Fatal("no .text.vectors section")
			}
			if sec.Addr%c.align != 0 {
				t.Errorf(".text.vectors at %#x, want %d-byte alignment", sec.Addr, c.align)
			}
			syms, err := f.Symbols()
			if err != nil {
				t.Fatal(err)
			}
			found := map[string]uint64{}
			for _, s := range syms {
				found[s.Name] = s.Value
			}
			if found["__hi_vectors"] != sec.Addr {
				t.Errorf("__hi_vectors at %#x, section at %#x", found["__hi_vectors"], sec.Addr)
			}
			if _, ok := found["__hi_interrupt_"+c.vector]; !ok {
				t.Errorf("no __hi_interrupt_%s symbol", c.vector)
			}
			table, err := sec.Data()
			if err != nil {
				t.Fatal(err)
			}
			if c.size != 0 && uint64(len(table)) < c.size {
				t.Fatalf(".text.vectors holds %d bytes", len(table))
			}
			c.check(t, f, table, sec.Addr)
		})
	}
}

func words(b []byte) []uint32 {
	out := make([]uint32, len(b)/4)
	for i := range out {
		out[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return out
}

func containsWord(ws []uint32, w uint32) bool {
	for _, x := range ws {
		if x == w {
			return true
		}
	}
	return false
}

// Interrupt handlers and SBI calls the compiler rejects.
func TestInterruptRejections(t *testing.T) {
	t.Parallel()
	cases := []struct{ name, triple, cpu, src, want string }{
		{"hosted", "x86_64-unknown-linux-gnu", "x86-64", syncSource("3"), "freestanding target"},
		{"vector", "aarch64-unknown-none-elf", "armv8-a", syncSource("16"), "vectors 0..15"},
		{"parameter", "riscv64-unknown-none-elf", "rv64gc", `module example::bad where
  handler h (n : Int) : interrupt<5> where
    op fire => ()
  fn main : Int = 0
`, "is not a capability"},
		{"io", "riscv64-unknown-none-elf", "rv64gc", `module example::bad where
  handler h : interrupt<5> where
    op fire => println "x"
  fn main : Int = 0
`, "cannot perform"},
		{"duplicate", "riscv64-unknown-none-elf", "rv64gc", `module example::bad where
  handler h : interrupt<5> where
    op fire => ()
  handler g : interrupt<5> where
    op fire => ()
  fn main : Int = 0
`, "two handlers"},
		{"ambient sbi", "riscv64-unknown-none-elf", "rv64gc", `module example::bad where
  fn main : Int ! {sbi} = sbi_call 16 0 0 0 0
`, "sbi_call needs a live cap<SBI> granting X (no ambient authority)"},
		{"sbi elsewhere", "aarch64-unknown-none-elf", "armv8-a", `module example::bad where
  fn main (s : cap<SBI>) : Int ! {sbi} = sbi_call 16 0 0 0 0
`, "SBI calls exist only"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, rep, err := Compile([]byte(c.src), Options{Target: c.triple, TargetCPU: c.cpu, Emit: "elf", Solver: "z3", SourcePath: "bad.hi"})
			if err == nil {
				t.Fatal("compiled")
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Fatalf("%v (%v), want %q", err, rep.Diagnostics, c.want)
			}
		})
	}
}
