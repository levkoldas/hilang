package verify

import (
	"slices"
	"testing"

	"hilang/internal/compiler"
)

// mmioUARTDriver drives the emulator's memory-mapped 16550-style UART
// (X86MMIOUARTBase) through the capability its entry receives: each put
// reads the line status register, then writes the transmit register.
const mmioUARTDriver = `module example::mmio where
  fn ready (u : cap<MMIO(0x10000000, 8), R|W>) : Int ! {mmio}
    = mmio_read8 u 0x10000005

  fn put (u : cap<MMIO(0x10000000, 8), R|W>) (c : Int) : Int ! {mmio}
    = let s = ready u in let w = mmio_write8 u 0x10000000 c in s

  fn main (u : cap<MMIO(0x10000000, 8), R|W>) : Int ! {mmio}
    = let a = put u 79 in
      let b = put u 75 in
      let c = mmio_write16 u 0x10000002 0x1234 in
      let d = mmio_barrier u in
      let e = put u 10 in
      a + b + e
`

// A freestanding x86-64 program's device accesses reach the emulated
// UART exactly as written: every read and write, in program order, at
// its width, the transmitted bytes on the console and the line status
// read back (3 · 0x60 = 288, exit status 288 mod 256).
func TestFreestandingX86MMIOUART(t *testing.T) {
	t.Parallel()
	img, rep, err := compiler.Compile([]byte(mmioUARTDriver), compiler.Options{
		Target: "x86_64-unknown-none-elf", TargetCPU: "x86-64", Emit: "elf", Solver: "both", SourcePath: "mmio.hi",
	})
	if err != nil {
		t.Fatalf("compile: %v (%v)", err, rep.Diagnostics)
	}
	m := NewX86Machine()
	if err := m.LoadELF(img); err != nil {
		t.Fatal(err)
	}
	if err := m.Run(0); err != nil {
		t.Fatal(err)
	}
	if m.Signal != "" || m.ExitCode != 288%256 || m.Stdout.String() != "OK\n" {
		t.Fatalf("exit %d signal %q stdout %q, want exit %d and \"OK\\n\"", m.ExitCode, m.Signal, m.Stdout.String(), 288%256)
	}
	lsr, thr := X86MMIOUARTBase+5, X86MMIOUARTBase
	want := []MMIOAccess{
		{Addr: lsr, Width: 1, Value: 0x60}, {Addr: thr, Width: 1, Value: 'O', Write: true},
		{Addr: lsr, Width: 1, Value: 0x60}, {Addr: thr, Width: 1, Value: 'K', Write: true},
		{Addr: X86MMIOUARTBase + 2, Width: 2, Value: 0x1234, Write: true},
		{Addr: lsr, Width: 1, Value: 0x60}, {Addr: thr, Width: 1, Value: '\n', Write: true},
	}
	if !slices.Equal(m.MMIO, want) {
		t.Fatalf("device accesses\n%+v\nwant\n%+v", m.MMIO, want)
	}
}
