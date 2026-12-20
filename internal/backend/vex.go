package backend

import (
	"golang.org/x/arch/x86/x86asm"
)

// VEX-encoded instructions (Intel SDM vol. 2, 2.3), which x86asm v0.28.0
// does not decode ("unknown AVX Opcode"): llc emits them for a target
// CPU with AVX2, for its vector loops (256-bit registers) and its scalar
// binary64 code alike. decodeVEX reads the prefix (C5: two bytes, map
// 0F; C4: three bytes, any map), the opcode, ModRM, SIB, displacement
// and immediate; liftVEX (mclift_llvm_x86_vector.go) gives the
// instructions llc emits their meaning, and rejects every other.

// vexInst is a decoded VEX instruction.
type vexInst struct {
	m, pp, op byte // opcode map (1: 0F, 2: 0F38, 3: 0F3A), implied prefix (0, 66, F3, F2), opcode
	w, l      bool // VEX.W, VEX.L (256 bits)
	vvvv      int  // the extra source register
	reg       int  // ModRM.reg with VEX.R
	ext       int  // ModRM.reg alone: an opcode extension
	rmReg     int  // ModRM.rm with VEX.B for a register operand, else -1
	mem       x86asm.Mem
	imm       uint8
	length    int
}

// vexImm reports whether opcode op of map m has an 8-bit immediate.
func vexImm(m, op byte) bool {
	switch {
	case m == 3:
		return true
	case m == 1:
		switch op {
		case 0x70, 0x71, 0x72, 0x73, 0xc2, 0xc4, 0xc5, 0xc6:
			return true
		}
	}
	return false
}

// decodeVEX decodes the VEX instruction at the start of b.
func decodeVEX(b []byte) (*vexInst, bool) {
	if len(b) < 3 {
		return nil, false
	}
	v := &vexInst{rmReg: -1}
	var r, x, bb byte // the inverted extension bits, as set
	at := 0
	switch b[0] {
	case 0xc5:
		r, x, bb = ^b[1]>>7&1, 0, 0
		v.vvvv = int(^b[1] >> 3 & 15)
		v.l, v.pp, v.m = b[1]&4 != 0, b[1]&3, 1
		at = 2
	case 0xc4:
		if len(b) < 4 {
			return nil, false
		}
		r, x, bb = ^b[1]>>7&1, ^b[1]>>6&1, ^b[1]>>5&1
		v.m = b[1] & 31
		v.w = b[2]&0x80 != 0
		v.vvvv = int(^b[2] >> 3 & 15)
		v.l, v.pp = b[2]&4 != 0, b[2]&3
		at = 3
	default:
		return nil, false
	}
	if v.m < 1 || v.m > 3 || at+1 > len(b) {
		return nil, false
	}
	v.op = b[at]
	if v.m == 1 && v.op == 0x77 {
		// vzeroupper and vzeroall: no ModRM.
		v.length = at + 1
		return v, true
	}
	if at+2 > len(b) {
		return nil, false
	}
	modrm := b[at+1]
	at += 2
	mod, rm := modrm>>6, int(modrm&7)
	v.ext = int(modrm >> 3 & 7)
	v.reg = v.ext | int(r)<<3
	if mod == 3 {
		v.rmReg = rm | int(bb)<<3
	} else {
		gp := func(n int) x86asm.Reg { return x86asm.RAX + x86asm.Reg(n) }
		v.mem = x86asm.Mem{Scale: 1}
		dispBytes := [...]int{0, 1, 4}[mod]
		switch {
		case rm == 4:
			if at >= len(b) {
				return nil, false
			}
			sib := b[at]
			at++
			v.mem.Scale = 1 << (sib >> 6)
			if index := int(sib>>3&7) | int(x)<<3; index != 4 {
				v.mem.Index = gp(index)
			} else {
				v.mem.Scale = 0
			}
			if base := int(sib & 7); base == 5 && mod == 0 {
				dispBytes = 4
			} else {
				v.mem.Base = gp(base | int(bb)<<3)
			}
		case rm == 5 && mod == 0:
			v.mem.Base, v.mem.Scale = x86asm.RIP, 0
			dispBytes = 4
		default:
			v.mem.Base, v.mem.Scale = gp(rm|int(bb)<<3), 0
		}
		if at+dispBytes > len(b) {
			return nil, false
		}
		switch dispBytes {
		case 1:
			v.mem.Disp = int64(int8(b[at]))
		case 4:
			v.mem.Disp = int64(int32(uint32(b[at]) | uint32(b[at+1])<<8 | uint32(b[at+2])<<16 | uint32(b[at+3])<<24))
		}
		at += dispBytes
	}
	if vexImm(v.m, v.op) {
		if at >= len(b) {
			return nil, false
		}
		v.imm = b[at]
		at++
	}
	v.length = at
	return v, true
}
