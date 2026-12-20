package backend

import (
	"encoding/binary"
	"strings"
	"testing"

	"golang.org/x/arch/x86/x86asm"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/vg"
)

// liftProver proves one function of m's encoded code against its
// allocated MIR, for code as given (so a test can mutate the bytes).
func liftProver(t *testing.T, m *Module, maps []FuncMap, target Target) func(fm FuncMap, code []byte) error {
	t.Helper()
	rf := regFileOf(m)
	starts := indexMachineFunctions(maps)
	return func(fm FuncMap, code []byte) error {
		var fn *Function
		for i := range m.Functions {
			if m.Functions[i].Name == fm.Name {
				fn = &m.Functions[i]
			}
		}
		var d machineDecoder
		insts, err := d.decode(target, code, fm.Start, fm.End)
		if err != nil {
			return err
		}
		fm.Vectors = vectorInsts(fn)
		_, _, err = proveLifted(&vg.Graph{}, fn, rf, target, func() (*Function, error) {
			return liftFunction(target, insts, fm, starts, rf)
		})
		return err
	}
}

func decodeSource(t *testing.T, text string) core.ModuleData {
	t.Helper()
	src := []byte(text)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	return md
}

// tenArgs passes ten integer arguments, more than any target's argument
// registers (six on x86-64, eight on AArch64 and RISC-V): the caller
// stores the rest in its outgoing area and the callee reads them above
// its return address. The non-tail recursion keeps f out of line and n
// from the command line keeps the arguments unknown.
const tenArgs = `module example::tenargs where
  total fn f (k : Int) (a : Int) (b : Int) (c : Int) (d : Int) (e : Int) (g : Int) (h : Int) (i : Int) (j : Int) : Int
    = if k ≤ 0 then a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * g + 7 * h + 8 * i + 9 * j else f (k - 1) a b c d e g h i j * 2 - f (k - 1) a b c d e g h i j

  total fn main (n : Int) : Int
    = f (n + 2) (n + 1) (n + 2) (n + 3) (n + 4) (n + 5) (n + 6) (n + 7) (n + 8) (n + 9)
`

// Stack-passed arguments lift on every native target: each word the
// caller stores to its outgoing area before a call is that call's
// argument, and the callee's loads above its frame are its parameters.
func TestMachineLiftsStackArguments(t *testing.T) {
	md := decodeSource(t, tenArgs)
	for _, target := range []Target{X86_64, AArch64, RISCV64} {
		t.Run(string(target), func(t *testing.T) {
			rep := emitProved(t, md, target, 0)
			for _, want := range []string{"main", "f$body"} {
				found := false
				for _, p := range rep.MachineProved {
					found = found || p == want
				}
				if !found {
					t.Errorf("%s not machine-proved (proved %v)", want, rep.MachineProved)
				}
			}
		})
	}
}

// Swapping the sources of two outgoing stack-argument stores on x86-64
// (the ModRM reg fields, REX.R included, of mov [rsp+d], r) passes the
// callee its last two arguments in the wrong order: no proof.
func TestMachineStackArgumentLiftCatchesSwap(t *testing.T) {
	m, code, maps := emitLowered(t, decodeSource(t, tenArgs), X86_64, 0)
	prove := liftProver(t, m, maps, X86_64)
	for _, fm := range maps {
		if fm.Name != "main" {
			continue
		}
		if err := prove(fm, code); err != nil {
			t.Fatalf("main: %v", err)
		}
		var d machineDecoder
		insts, err := d.decode(X86_64, code, fm.Start, fm.End)
		if err != nil {
			t.Fatal(err)
		}
		var stores []int
		for _, mi := range insts {
			mem, ok := mi.x86.Args[0].(x86asm.Mem)
			_, src := mi.x86.Args[1].(x86asm.Reg)
			if mi.x86.Op == x86asm.MOV && ok && src && mem.Base == x86asm.RSP && mem.Disp < int64(fm.SlotBase) &&
				code[mi.at]&0xf8 == 0x48 && code[mi.at+1] == 0x89 {
				stores = append(stores, mi.at)
			}
		}
		if len(stores) < 2 {
			t.Fatalf("main: %d register stores to the outgoing area, want 2", len(stores))
		}
		bad := append([]byte(nil), code...)
		reg := func(at int) byte { return code[at]>>2&1<<3 | code[at+2]>>3&7 }
		put := func(at int, r byte) {
			bad[at] = bad[at]&^4 | r>>3<<2
			bad[at+2] = bad[at+2]&^0x38 | r&7<<3
		}
		x, y := stores[0], stores[1]
		if reg(x) == reg(y) {
			t.Fatal("main: both stack arguments stored from one register")
		}
		rx, ry := reg(x), reg(y)
		put(x, ry)
		put(y, rx)
		if prove(fm, bad) == nil {
			t.Error("main: swapped stack arguments proved")
		}
		return
	}
	t.Fatal("no main")
}

// x86asm zero-extends a disp32; the decoder sign-extends it as 64-bit
// addressing does, so lea rax, [r8 − 1000000] adds −1000000.
func TestMachineDecodeSignExtendsDisp32(t *testing.T) {
	// REX.W+B 8d /r, mod 10 (disp32), reg rax, rm r8.
	code := []byte{0x49, 0x8d, 0x80, 0, 0, 0, 0}
	disp := int32(-1000000)
	binary.LittleEndian.PutUint32(code[3:], uint32(disp))
	var d machineDecoder
	insts, err := d.decode(X86_64, code, 0, len(code))
	if err != nil {
		t.Fatal(err)
	}
	if got := insts[0].x86.Args[1].(x86asm.Mem).Disp; got != -1000000 {
		t.Fatalf("disp %d, want -1000000", got)
	}
}

// props.hi's abs_nonneg bounds its argument by ±1000000: x86-64 adds the
// bounds as sign-extended disp32 lea displacements and AArch64 builds them
// with movn/movk. Both prove; changing either constant does not.
func TestMachineLiftsWideConstants(t *testing.T) {
	md := loadTestdata(t, "props.hi")
	for _, target := range []Target{X86_64, AArch64} {
		t.Run(string(target), func(t *testing.T) {
			m, code, maps := emitLowered(t, md, target, 0)
			prove := liftProver(t, m, maps, target)
			fm := maps[0]
			if err := prove(fm, code); err != nil {
				t.Fatalf("%s: %v", fm.Name, err)
			}
			var d machineDecoder
			insts, err := d.decode(target, code, fm.Start, fm.End)
			if err != nil {
				t.Fatal(err)
			}
			mutated := 0
			for _, mi := range insts {
				bad := append([]byte(nil), code...)
				switch {
				case target == X86_64 && mi.x86.Op == x86asm.LEA:
					mem, ok := mi.x86.Args[1].(x86asm.Mem)
					if !ok || mem.Disp != -1000000 && mem.Disp != 1000000 {
						continue
					}
					at := mi.at + mi.size - 4
					binary.LittleEndian.PutUint32(bad[at:], binary.LittleEndian.Uint32(bad[at:])+1)
				case target == AArch64 && mi.arm.Enc&0xff800000 == 0xf2800000: // movk
					binary.LittleEndian.PutUint32(bad[mi.at:], mi.arm.Enc^1<<5)
				default:
					continue
				}
				mutated++
				if prove(fm, bad) == nil {
					t.Errorf("%s: constant changed at %#x proved", fm.Name, mi.at)
				}
			}
			if mutated == 0 {
				t.Fatalf("%s: no wide constant to mutate", fm.Name)
			}
		})
	}
}

// A function that calls and then returns keeps its caller's return
// address: AArch64 and RISC-V save the link register (x30, ra) the call
// overwrites and reload it before the return. Saving and reloading
// another callee-saved register in its place keeps the frame and the
// epilogue matching the prologue, so only the link register check
// catches it.
func TestMachineLiftKeepsLinkRegister(t *testing.T) {
	src := []byte("module t::link where\n" +
		"  fn fib (n : Int) : Int\n    = if n < 2 then n else fib (n -% 1) +% fib (n -% 2)\n" +
		"  fn main (n : Int) : Int\n    = fib n\n")
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	for _, target := range []Target{AArch64, RISCV64} {
		lowered, code, maps := emitLowered(t, md, target, 0)
		prove := liftProver(t, lowered, maps, target)
		for _, fm := range maps {
			if fm.Name != "fib$body" {
				continue
			}
			if err := prove(fm, code); err != nil {
				t.Fatalf("%s fib$body: %v", target, err)
			}
			var d machineDecoder
			insts, err := d.decode(target, code, fm.Start, fm.End)
			if err != nil {
				t.Fatal(err)
			}
			bad := append([]byte(nil), code...)
			swapped := 0
			for _, mi := range insts {
				w := binary.LittleEndian.Uint32(code[mi.at:])
				if target == AArch64 {
					// str/ldr x30, [sp, #imm], or x30 the second register
					// of an stp/ldp pair: x26 in its place.
					onSP := w>>5&31 == armSP
					switch op := w & 0xffbfffff &^ 0x3fffff; {
					case op == 0xf9000000 && onSP && w&31 == armX30:
						w = w&^31 | 26
					case op == 0xa9000000 && onSP && w>>10&31 == armX30:
						w = w&^(31<<10) | 26<<10
					default:
						continue
					}
				} else {
					// sd/ld ra, off(sp): s9 (x25) in its place.
					switch {
					case w&0x7f == riscvOpStore && rvF3(w) == riscvF3SD && rvRs1(w) == riscvSP && rvRs2(w) == riscvRA:
						w = w&^(31<<20) | 25<<20
					case w&0x7f == riscvOpLoad && rvF3(w) == riscvF3LD && rvRs1(w) == riscvSP && rvRd(w) == riscvRA:
						w = w&^(31<<7) | 25<<7
					default:
						continue
					}
				}
				binary.LittleEndian.PutUint32(bad[mi.at:], w)
				swapped++
			}
			if swapped < 2 {
				t.Fatalf("%s fib$body: found %d saves and reloads of the link register", target, swapped)
			}
			if err := prove(fm, bad); err == nil || !strings.Contains(err.Error(), "return address is lost") {
				t.Errorf("%s fib$body: return without the link register's save: %v", target, err)
			}
		}
	}
}

// An x86-64 spill slot lies below the pushed registers and the return
// address: an access at or above rsp + frame is no slot.
func TestX86LiftSlotsStayBelowReturnAddress(t *testing.T) {
	l := &x86Lifter{frame: 16}
	if _, err := l.slot(x86asm.Mem{Base: x86asm.RSP, Disp: 8}); err != nil {
		t.Fatalf("spill slot refused: %v", err)
	}
	for _, disp := range []int64{16, 24} {
		if _, err := l.slot(x86asm.Mem{Base: x86asm.RSP, Disp: disp}); err == nil {
			t.Errorf("[rsp+%d] (the return address or above) accepted as a spill slot", disp)
		}
	}
}
