package backend

import (
	"encoding/binary"
	"testing"

	"golang.org/x/arch/riscv64/riscv64asm"
)

// Every compressed instruction riscv64asm decodes expands (rvExpand) to
// the instruction riscv64asm decodes it as, but for the encodings that
// write x0 (hints, which compute nothing), c.lui's immediate (which
// riscv64asm shows sign-extended to 32 bits) and c.j, whose offset
// riscv64asm misdecodes: those are checked against llvm-objdump's
// decoding of the same words.
func TestRVCExpansion(t *testing.T) {
	checked := 0
	for h := range 1 << 16 {
		if h&3 == 3 {
			continue
		}
		var b [2]byte
		binary.LittleEndian.PutUint16(b[:], uint16(h))
		c, err := riscv64asm.Decode(b[:])
		if err != nil {
			continue
		}
		w, ok := rvExpand(uint16(h))
		if !ok {
			t.Fatalf("%04x (%v) does not expand", h, c)
		}
		if rvRd(w) == 0 && (w&0x7f == 0x13 || w&0x7f == 0x1b || w&0x7f == 0x33 || w&0x7f == 0x37) || c.Op == riscv64asm.JAL {
			continue
		}
		var wb [4]byte
		binary.LittleEndian.PutUint32(wb[:], w)
		f, err := riscv64asm.Decode(wb[:])
		if err != nil {
			t.Fatalf("%04x expands to undecodable %08x", h, w)
		}
		if c.Op == riscv64asm.LUI && f.Op == riscv64asm.LUI && c.Args[0] == f.Args[0] &&
			c.Args[1].(riscv64asm.Uimm).Imm&0xfffff == f.Args[1].(riscv64asm.Uimm).Imm {
			continue
		}
		if c.String() != f.String() {
			t.Fatalf("%04x is %q, expands to %q", h, c, f)
		}
		checked++
	}
	if checked < 40000 {
		t.Fatalf("only %d compressed instructions compared", checked)
	}
	// c.j at 0: llvm-objdump --mattr=+c decodes a009 as j 0x2, a005 as
	// j 0x20, b7fd as j -0x2 and a8a1 as j 0x58 (offsets from it).
	for _, tc := range []struct {
		h    uint16
		want int64
	}{{0xa009, 2}, {0xa005, 0x20}, {0xbffd, -2}, {0xa8a1, 0x58}} {
		w, ok := rvExpand(tc.h)
		if !ok || w&0xfff != 0x06f || rvImmJ(w) != tc.want {
			t.Errorf("c.j %04x expands to %08x, offset %d, want jal zero, %d", tc.h, w, rvImmJ(w), tc.want)
		}
	}
}
