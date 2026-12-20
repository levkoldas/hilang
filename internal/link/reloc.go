package link

import (
	"debug/elf"
	"fmt"
)

// RISC-V relocation types the linker treats specially.
const (
	rvGOTHi20    = uint32(elf.R_RISCV_GOT_HI20)
	rvTLSGOTHi20 = uint32(elf.R_RISCV_TLS_GOT_HI20)
	rvPCRelHi20  = uint32(elf.R_RISCV_PCREL_HI20)
	rvPCRelLo12I = uint32(elf.R_RISCV_PCREL_LO12_I)
	rvPCRelLo12S = uint32(elf.R_RISCV_PCREL_LO12_S)
	// debug/elf does not name these.
	rvSetULEB128 = elf.R_RISCV(60)
	rvSubULEB128 = elf.R_RISCV(61)
	// R_AARCH64_TLSLE_LDST8_TPREL_LO12, then _NC, LDST16, _NC, LDST32,
	// _NC, LDST64, _NC; the last local-dynamic DTPREL relocation.
	a64TLSLELdst8TPRelLo12     = elf.R_AARCH64(552)
	a64TLSLDLdst64DTPRelLo12NC = elf.R_AARCH64(538)
)

// relocClass is how plan treats a relocation type.
type relocClass uint8

const (
	// relocPlain: a value written in place (PC-relative, a TLS offset,
	// an assembler-time difference).
	relocPlain relocClass = iota
	// relocAbsolute: an absolute address, which pins the image's address
	// when it lands in an allocated section.
	relocAbsolute
	// relocGOT: the address of a GOT entry holding the symbol's address.
	relocGOT
	// relocGOTTP: the address of a GOT entry holding the symbol's offset
	// from the thread pointer (TLS initial-exec).
	relocGOTTP
	// relocDynamicTLS: general- and local-dynamic TLS and TLS
	// descriptors, which need a dynamic loader's run-time resolution.
	relocDynamicTLS
)

func relocClassOf(machine uint16, typ uint32) relocClass {
	switch machine {
	case EMX86_64:
		switch elf.R_X86_64(typ) {
		case elf.R_X86_64_64, elf.R_X86_64_32, elf.R_X86_64_32S, elf.R_X86_64_16, elf.R_X86_64_8:
			return relocAbsolute
		case elf.R_X86_64_GOTPCREL, elf.R_X86_64_GOTPCRELX, elf.R_X86_64_REX_GOTPCRELX:
			return relocGOT
		case elf.R_X86_64_GOTTPOFF:
			return relocGOTTP
		case elf.R_X86_64_TLSGD, elf.R_X86_64_TLSLD, elf.R_X86_64_GOTPC32_TLSDESC, elf.R_X86_64_TLSDESC_CALL:
			return relocDynamicTLS
		}
	case EMAArch64:
		switch r := elf.R_AARCH64(typ); {
		case r == elf.R_AARCH64_ABS64, r == elf.R_AARCH64_ABS32, r == elf.R_AARCH64_ABS16,
			r >= elf.R_AARCH64_MOVW_UABS_G0 && r <= elf.R_AARCH64_MOVW_UABS_G3:
			return relocAbsolute
		case r == elf.R_AARCH64_ADR_GOT_PAGE, r == elf.R_AARCH64_LD64_GOT_LO12_NC:
			return relocGOT
		case r == elf.R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21, r == elf.R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC:
			return relocGOTTP
		case r >= elf.R_AARCH64_TLSGD_ADR_PREL21 && r <= a64TLSLDLdst64DTPRelLo12NC,
			r >= elf.R_AARCH64_TLSDESC_LD_PREL19 && r <= elf.R_AARCH64_TLSDESC_CALL,
			r == elf.R_AARCH64_TLSLD_LDST128_DTPREL_LO12, r == elf.R_AARCH64_TLSLD_LDST128_DTPREL_LO12_NC:
			return relocDynamicTLS
		}
	case EMRISCV:
		switch elf.R_RISCV(typ) {
		case elf.R_RISCV_32, elf.R_RISCV_64, elf.R_RISCV_HI20, elf.R_RISCV_LO12_I, elf.R_RISCV_LO12_S:
			return relocAbsolute
		case elf.R_RISCV_GOT_HI20:
			return relocGOT
		case elf.R_RISCV_TLS_GOT_HI20:
			return relocGOTTP
		case elf.R_RISCV_TLS_GD_HI20:
			return relocDynamicTLS
		}
	}
	return relocPlain
}

// relaxGOT reports whether the GOT reference at offset off of an input
// section's data can address its symbol directly. On x86-64 only the
// relaxable forms (GOTPCRELX) of mov, call and jmp can: mov becomes lea,
// an indirect call or jump a direct one. AArch64 rewrites the adrp/ldr
// pair to adrp/add and RISC-V the auipc/ld pair to auipc/addi, both
// halves of a pair deciding alike (by the symbol).
func relaxGOT(machine uint16, typ uint32, data []byte, off uint64) bool {
	switch machine {
	case EMX86_64:
		if typ == uint32(elf.R_X86_64_GOTPCREL) || off < 2 {
			return false
		}
		op, modrm := data[off-2], data[off-1]
		return op == 0x8b || op == 0xff && (modrm == 0x15 || modrm == 0x25)
	case EMAArch64, EMRISCV:
		return true
	}
	return false
}

// relaxIE reports whether the TLS initial-exec access at off can load its
// constant offset directly (local-exec): x86-64's mov and add forms
// (the rewrites of lld), AArch64's adrp/ldr pair as movz/movk. RISC-V
// keeps the GOT entry, which holds the same constant.
func relaxIE(machine uint16, typ uint32, data []byte, off uint64) bool {
	switch machine {
	case EMX86_64:
		if off < 3 {
			return false
		}
		rex, op := data[off-3], data[off-2]
		return (rex == 0x48 || rex == 0x4c) && (op == 0x8b || op == 0x03)
	case EMAArch64:
		return true
	}
	return false
}

// relocContext is one relocation to apply: the place at offset at of data
// (address P), the symbol value S and addend A. G is the address of the
// relocation's GOT entry (hasGOT), relaxed says plan rewrote the GOT or
// TLS initial-exec access, tpBias and dtpBias turn an address in the TLS
// image into its offset from the thread pointer and from the image's
// start, and hiValue is, for a RISC-V PCREL_LO12, the S+A-P of the HI20
// it pairs with.
type relocContext struct {
	data    []byte
	at      uint64
	S       uint64
	A       int64
	P       uint64
	G       uint64
	hasGOT  bool
	relaxed bool
	tpBias  int64
	dtpBias int64
	hiValue int64
}

func (c *relocContext) word() uint32       { return le.Uint32(c.data[c.at:]) }
func (c *relocContext) setWord(w uint32)   { le.PutUint32(c.data[c.at:], w) }
func (c *relocContext) value() int64       { return int64(c.S) + c.A }
func (c *relocContext) pcrel() int64       { return int64(c.S) + c.A - int64(c.P) }
func (c *relocContext) gotrel() int64      { return int64(c.G) + c.A - int64(c.P) }
func (c *relocContext) tpoff() int64       { return c.value() + c.tpBias }
func (c *relocContext) dtpoff() int64      { return c.value() + c.dtpBias }
func fitsSigned(v int64, bits uint) bool   { return v >= -(1<<(bits-1)) && v < 1<<(bits-1) }
func fitsUnsigned(v int64, bits uint) bool { return v >= 0 && v < 1<<bits }

func (c *relocContext) room(n uint64) error {
	if c.at+n > uint64(len(c.data)) {
		return fmt.Errorf("%d-byte relocation past the section end", n)
	}
	return nil
}

func (c *relocContext) put64(v int64) error {
	if err := c.room(8); err != nil {
		return err
	}
	le.PutUint64(c.data[c.at:], uint64(v))
	return nil
}

func (c *relocContext) put32(v int64, ok bool) error {
	if !ok {
		return fmt.Errorf("relocation value %#x does not fit in 32 bits", v)
	}
	if err := c.room(4); err != nil {
		return err
	}
	le.PutUint32(c.data[c.at:], uint32(v))
	return nil
}

func (c *relocContext) put16(v int64, ok bool) error {
	if !ok {
		return fmt.Errorf("relocation value %#x does not fit in 16 bits", v)
	}
	if err := c.room(2); err != nil {
		return err
	}
	le.PutUint16(c.data[c.at:], uint16(v))
	return nil
}

func (c *relocContext) put8(v int64, ok bool) error {
	if !ok {
		return fmt.Errorf("relocation value %#x does not fit in 8 bits", v)
	}
	if err := c.room(1); err != nil {
		return err
	}
	c.data[c.at] = byte(v)
	return nil
}

// applyReloc writes the relocation of ELF type typ for machine.
func applyReloc(machine uint16, typ uint32, c *relocContext) error {
	var err error
	handled := true
	switch machine {
	case EMX86_64:
		err, handled = applyX86(elf.R_X86_64(typ), c)
	case EMAArch64:
		if err = c.room(4); err == nil {
			err, handled = applyAArch64(elf.R_AARCH64(typ), c)
		}
	case EMRISCV:
		err, handled = applyRISCV(elf.R_RISCV(typ), c)
	default:
		handled = false
	}
	if !handled {
		return fmt.Errorf("unsupported relocation type %d for machine %d", typ, machine)
	}
	return err
}

func applyX86(typ elf.R_X86_64, c *relocContext) (error, bool) {
	switch typ {
	case elf.R_X86_64_64:
		return c.put64(c.value()), true
	case elf.R_X86_64_PC32, elf.R_X86_64_PLT32:
		v := c.pcrel()
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_X86_64_32:
		v := c.value()
		return c.put32(v, fitsUnsigned(v, 32)), true
	case elf.R_X86_64_32S:
		v := c.value()
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_X86_64_16:
		v := c.value()
		return c.put16(v, fitsSigned(v, 16) || fitsUnsigned(v, 16)), true
	case elf.R_X86_64_8:
		v := c.value()
		return c.put8(v, fitsSigned(v, 8) || fitsUnsigned(v, 8)), true
	case elf.R_X86_64_PC64:
		return c.put64(c.pcrel()), true
	case elf.R_X86_64_PC16:
		v := c.pcrel()
		return c.put16(v, fitsSigned(v, 16)), true
	case elf.R_X86_64_PC8:
		v := c.pcrel()
		return c.put8(v, fitsSigned(v, 8)), true
	case elf.R_X86_64_GOTPCREL, elf.R_X86_64_GOTPCRELX, elf.R_X86_64_REX_GOTPCRELX:
		if !c.relaxed {
			v := c.gotrel()
			return c.put32(v, fitsSigned(v, 32)), true
		}
		v := c.pcrel()
		switch op, modrm := c.data[c.at-2], c.data[c.at-1]; {
		case op == 0x8b: // mov sym@GOTPCREL(%rip), r → lea sym(%rip), r
			c.data[c.at-2] = 0x8d
		case op == 0xff && modrm == 0x15: // call *sym@GOTPCREL(%rip) → addr32 call sym
			c.data[c.at-2], c.data[c.at-1] = 0x67, 0xe8
		case op == 0xff && modrm == 0x25: // jmp *sym@GOTPCREL(%rip) → jmp sym; nop
			c.data[c.at-2] = 0xe9
			c.at--
			if err := c.put32(v+1, fitsSigned(v+1, 32)); err != nil {
				return err, true
			}
			c.data[c.at+4] = 0x90
			return nil, true
		}
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_X86_64_GOTTPOFF:
		if !c.relaxed {
			v := c.gotrel()
			return c.put32(v, fitsSigned(v, 32)), true
		}
		// Initial-exec to local-exec (lld's rewrites): the GOT load
		// becomes an immediate move or a lea from the register.
		inst := c.data[c.at-3 : c.at]
		reg := inst[2] >> 3 & 7
		switch {
		case inst[0] == 0x48 && inst[1] == 0x03 && reg == 4: // add …, %rsp
			copy(inst, []byte{0x48, 0x81, 0xc4})
		case inst[0] == 0x4c && inst[1] == 0x03 && reg == 4: // add …, %r12
			copy(inst, []byte{0x49, 0x81, 0xc4})
		case inst[0] == 0x4c && inst[1] == 0x03: // add …, %r8–r15 → lea tpoff(%r), %r
			inst[0], inst[1], inst[2] = 0x4d, 0x8d, 0x80|reg<<3|reg
		case inst[0] == 0x48 && inst[1] == 0x03:
			inst[0], inst[1], inst[2] = 0x48, 0x8d, 0x80|reg<<3|reg
		case inst[0] == 0x4c && inst[1] == 0x8b: // mov …, %r8–r15 → mov $tpoff, %r
			inst[0], inst[1], inst[2] = 0x49, 0xc7, 0xc0|reg
		case inst[0] == 0x48 && inst[1] == 0x8b:
			inst[1], inst[2] = 0xc7, 0xc0|reg
		}
		v := c.tpoff() + 4 // the immediate is not rip-relative: undo the addend's −4 for the disp32's end
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_X86_64_TPOFF32:
		v := c.tpoff()
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_X86_64_TPOFF64:
		return c.put64(c.tpoff()), true
	case elf.R_X86_64_DTPOFF32:
		v := c.dtpoff()
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_X86_64_DTPOFF64:
		return c.put64(c.dtpoff()), true
	case elf.R_X86_64_SIZE32, elf.R_X86_64_SIZE64:
		return fmt.Errorf("symbol size relocations are not supported"), true
	}
	return nil, false
}

// a64Imm12 writes the 12-bit unsigned immediate (bits 10–21) of an
// add or load/store, scaled down by the access size.
func (c *relocContext) a64Imm12(v int64, shift uint) error {
	if v&(1<<shift-1) != 0 {
		return fmt.Errorf("offset %#x is not aligned to the %d-byte access", v, 1<<shift)
	}
	c.setWord(c.word()&^(0xfff<<10) | uint32(v>>shift&0xfff)<<10)
	return nil
}

// a64Movw writes a 16-bit move-wide immediate (bits 5–20).
func (c *relocContext) a64Movw(v int64) {
	c.setWord(c.word()&^(0xffff<<5) | uint32(v&0xffff)<<5)
}

// a64Page writes the page displacement of an adrp.
func (c *relocContext) a64Page(target int64, check bool) error {
	v := (target &^ 0xfff) - (int64(c.P) &^ 0xfff)
	imm := v >> 12
	if check && !fitsSigned(imm, 21) {
		return fmt.Errorf("ADR_PREL_PG_HI21 out of range (%#x)", v)
	}
	c.setWord(c.word()&^(3<<29|0x7ffff<<5) | uint32(imm&3)<<29 | uint32((imm>>2)&0x7ffff)<<5)
	return nil
}

func applyAArch64(typ elf.R_AARCH64, c *relocContext) (error, bool) {
	switch typ {
	case elf.R_AARCH64_ABS64:
		return c.put64(c.value()), true
	case elf.R_AARCH64_ABS32:
		v := c.value()
		return c.put32(v, fitsSigned(v, 32) || fitsUnsigned(v, 32)), true
	case elf.R_AARCH64_ABS16:
		v := c.value()
		return c.put16(v, fitsSigned(v, 16) || fitsUnsigned(v, 16)), true
	case elf.R_AARCH64_PREL64:
		return c.put64(c.pcrel()), true
	case elf.R_AARCH64_PREL32:
		v := c.pcrel()
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_AARCH64_PREL16:
		v := c.pcrel()
		return c.put16(v, fitsSigned(v, 16)), true
	case elf.R_AARCH64_ADR_PREL_PG_HI21:
		return c.a64Page(c.value(), true), true
	case elf.R_AARCH64_ADR_PREL_PG_HI21_NC:
		return c.a64Page(c.value(), false), true
	case elf.R_AARCH64_ADR_PREL_LO21:
		v := c.pcrel()
		if !fitsSigned(v, 21) {
			return fmt.Errorf("ADR_PREL_LO21 out of range (%#x)", v), true
		}
		c.setWord(c.word()&^(3<<29|0x7ffff<<5) | uint32(v&3)<<29 | uint32((v>>2)&0x7ffff)<<5)
		return nil, true
	case elf.R_AARCH64_ADD_ABS_LO12_NC, elf.R_AARCH64_LDST8_ABS_LO12_NC:
		return c.a64Imm12(c.value()&0xfff, 0), true
	case elf.R_AARCH64_LDST16_ABS_LO12_NC:
		return c.a64Imm12(c.value()&0xfff, 1), true
	case elf.R_AARCH64_LDST32_ABS_LO12_NC:
		return c.a64Imm12(c.value()&0xfff, 2), true
	case elf.R_AARCH64_LDST64_ABS_LO12_NC:
		return c.a64Imm12(c.value()&0xfff, 3), true
	case elf.R_AARCH64_LDST128_ABS_LO12_NC:
		return c.a64Imm12(c.value()&0xfff, 4), true
	case elf.R_AARCH64_JUMP26, elf.R_AARCH64_CALL26:
		v := c.pcrel()
		if v%4 != 0 || !fitsSigned(v, 28) {
			return fmt.Errorf("branch out of range (%#x)", v), true
		}
		c.setWord(c.word()&^0x03ffffff | uint32(v>>2)&0x03ffffff)
		return nil, true
	case elf.R_AARCH64_CONDBR19, elf.R_AARCH64_LD_PREL_LO19:
		v := c.pcrel()
		if v%4 != 0 || !fitsSigned(v, 21) {
			return fmt.Errorf("19-bit branch or literal out of range (%#x)", v), true
		}
		c.setWord(c.word()&^(0x7ffff<<5) | uint32(v>>2&0x7ffff)<<5)
		return nil, true
	case elf.R_AARCH64_TSTBR14:
		v := c.pcrel()
		if v%4 != 0 || !fitsSigned(v, 16) {
			return fmt.Errorf("test-and-branch out of range (%#x)", v), true
		}
		c.setWord(c.word()&^(0x3fff<<5) | uint32(v>>2&0x3fff)<<5)
		return nil, true
	case elf.R_AARCH64_MOVW_UABS_G0, elf.R_AARCH64_MOVW_UABS_G0_NC:
		c.a64Movw(c.value())
		return nil, true
	case elf.R_AARCH64_MOVW_UABS_G1, elf.R_AARCH64_MOVW_UABS_G1_NC:
		c.a64Movw(c.value() >> 16)
		return nil, true
	case elf.R_AARCH64_MOVW_UABS_G2, elf.R_AARCH64_MOVW_UABS_G2_NC:
		c.a64Movw(c.value() >> 32)
		return nil, true
	case elf.R_AARCH64_MOVW_UABS_G3:
		c.a64Movw(c.value() >> 48)
		return nil, true
	case elf.R_AARCH64_ADR_GOT_PAGE:
		if c.relaxed {
			return c.a64Page(c.value(), true), true
		}
		return c.a64Page(int64(c.G), true), true
	case elf.R_AARCH64_LD64_GOT_LO12_NC:
		if !c.relaxed {
			return c.a64Imm12(int64(c.G)&0xfff, 3), true
		}
		w := c.word()
		if w&0xffc00000 != 0xf9400000 {
			return fmt.Errorf("LD64_GOT_LO12_NC on %#08x, not a 64-bit ldr", w), true
		}
		// ldr xt, [xn, #:got_lo12:sym] → add xt, xn, #:lo12:sym
		c.setWord(0x91000000 | w&0x3ff | uint32(c.value()&0xfff)<<10)
		return nil, true
	case elf.R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21:
		if !c.relaxed {
			return c.a64Page(int64(c.G), true), true
		}
		v := c.tpoff()
		if !fitsUnsigned(v, 32) {
			return fmt.Errorf("TLS offset %#x beyond 4 GiB", v), true
		}
		c.setWord(0xd2a00000 | c.word()&0x1f | uint32(v>>16&0xffff)<<5) // movz xd, #hi, lsl #16
		return nil, true
	case elf.R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC:
		if !c.relaxed {
			return c.a64Imm12(int64(c.G)&0xfff, 3), true
		}
		c.setWord(0xf2800000 | c.word()&0x1f | uint32(c.tpoff()&0xffff)<<5) // movk xd, #lo
		return nil, true
	case elf.R_AARCH64_TLSLE_ADD_TPREL_HI12:
		v := c.tpoff()
		if !fitsUnsigned(v, 24) {
			return fmt.Errorf("TLS offset %#x beyond 16 MiB", v), true
		}
		c.setWord(c.word()&^(0xfff<<10) | uint32(v>>12&0xfff)<<10)
		return nil, true
	case elf.R_AARCH64_TLSLE_ADD_TPREL_LO12, elf.R_AARCH64_TLSLE_ADD_TPREL_LO12_NC, a64TLSLELdst8TPRelLo12,
		a64TLSLELdst8TPRelLo12 + 1:
		return c.a64Imm12(c.tpoff()&0xfff, 0), true
	case a64TLSLELdst8TPRelLo12 + 2, a64TLSLELdst8TPRelLo12 + 3:
		return c.a64Imm12(c.tpoff()&0xfff, 1), true
	case a64TLSLELdst8TPRelLo12 + 4, a64TLSLELdst8TPRelLo12 + 5:
		return c.a64Imm12(c.tpoff()&0xfff, 2), true
	case a64TLSLELdst8TPRelLo12 + 6, a64TLSLELdst8TPRelLo12 + 7:
		return c.a64Imm12(c.tpoff()&0xfff, 3), true
	case elf.R_AARCH64_TLSLE_LDST128_TPREL_LO12, elf.R_AARCH64_TLSLE_LDST128_TPREL_LO12_NC:
		return c.a64Imm12(c.tpoff()&0xfff, 4), true
	case elf.R_AARCH64_TLSLE_MOVW_TPREL_G0, elf.R_AARCH64_TLSLE_MOVW_TPREL_G0_NC:
		c.a64Movw(c.tpoff())
		return nil, true
	case elf.R_AARCH64_TLSLE_MOVW_TPREL_G1, elf.R_AARCH64_TLSLE_MOVW_TPREL_G1_NC:
		c.a64Movw(c.tpoff() >> 16)
		return nil, true
	case elf.R_AARCH64_TLSLE_MOVW_TPREL_G2:
		c.a64Movw(c.tpoff() >> 32)
		return nil, true
	}
	return nil, false
}

// rvUType writes the upper 20 bits of an auipc or lui for value v, with
// the rounding that makes the following 12-bit signed low part exact.
func (c *relocContext) rvUType(v int64) error {
	hi := (v + 0x800) >> 12
	if !fitsSigned(hi, 20) {
		return fmt.Errorf("HI20 value out of range (%#x)", v)
	}
	if err := c.room(4); err != nil {
		return err
	}
	c.setWord(c.word()&0xfff | uint32(hi&0xfffff)<<12)
	return nil
}

func (c *relocContext) rvIType(lo int64) error {
	if err := c.room(4); err != nil {
		return err
	}
	c.setWord(c.word()&0xfffff | uint32(lo&0xfff)<<20)
	return nil
}

func (c *relocContext) rvSType(lo int64) error {
	if err := c.room(4); err != nil {
		return err
	}
	c.setWord(c.word()&^(0x7f<<25|0x1f<<7) | uint32(lo>>5&0x7f)<<25 | uint32(lo&0x1f)<<7)
	return nil
}

// rvLow is the signed 12-bit low part of v that pairs with rvUType.
func rvLow(v int64) int64 { return v - ((v+0x800)>>12)<<12 }

func applyRISCV(typ elf.R_RISCV, c *relocContext) (error, bool) {
	switch typ {
	case elf.R_RISCV_32:
		v := c.value()
		return c.put32(v, fitsSigned(v, 32) || fitsUnsigned(v, 32)), true
	case elf.R_RISCV_64:
		return c.put64(c.value()), true
	case elf.R_RISCV_32_PCREL:
		v := c.pcrel()
		return c.put32(v, fitsSigned(v, 32)), true
	case elf.R_RISCV_PCREL_HI20:
		return c.rvUType(c.pcrel()), true
	case elf.R_RISCV_GOT_HI20:
		if c.relaxed {
			return c.rvUType(c.pcrel()), true
		}
		return c.rvUType(c.gotrel()), true
	case elf.R_RISCV_TLS_GOT_HI20:
		return c.rvUType(c.gotrel()), true
	case elf.R_RISCV_PCREL_LO12_I:
		if c.relaxed {
			// The pair's ld of the GOT entry becomes an addi of the
			// symbol's address: same registers, opcode OP-IMM, ADDI.
			if err := c.room(4); err != nil {
				return err, true
			}
			w := c.word()
			if w&0x707f != 0x3003 {
				return fmt.Errorf("GOT pair's low part on %#08x, not an ld", w), true
			}
			c.setWord(w&^0x707f | 0x13)
		}
		return c.rvIType(rvLow(c.hiValue)), true
	case elf.R_RISCV_PCREL_LO12_S:
		return c.rvSType(rvLow(c.hiValue)), true
	case elf.R_RISCV_HI20:
		return c.rvUType(c.value()), true
	case elf.R_RISCV_LO12_I:
		return c.rvIType(rvLow(c.value())), true
	case elf.R_RISCV_LO12_S:
		return c.rvSType(rvLow(c.value())), true
	case elf.R_RISCV_TPREL_HI20:
		return c.rvUType(c.tpoff()), true
	case elf.R_RISCV_TPREL_LO12_I:
		return c.rvIType(rvLow(c.tpoff())), true
	case elf.R_RISCV_TPREL_LO12_S:
		return c.rvSType(rvLow(c.tpoff())), true
	case elf.R_RISCV_TPREL_ADD, elf.R_RISCV_RELAX, elf.R_RISCV_ALIGN:
		return nil, true // hints for a relaxing linker; the code is complete without
	case elf.R_RISCV_CALL, elf.R_RISCV_CALL_PLT: // auipc + jalr
		v := c.pcrel()
		if err := c.room(8); err != nil {
			return err, true
		}
		if err := c.rvUType(v); err != nil {
			return err, true
		}
		jalr := le.Uint32(c.data[c.at+4:])
		le.PutUint32(c.data[c.at+4:], jalr&0xfffff|uint32(rvLow(v)&0xfff)<<20)
		return nil, true
	case elf.R_RISCV_JAL:
		v := c.pcrel()
		if v&1 != 0 || !fitsSigned(v, 21) {
			return fmt.Errorf("jal out of range (%#x)", v), true
		}
		if err := c.room(4); err != nil {
			return err, true
		}
		imm := uint32(v)
		c.setWord(c.word()&0xfff | (imm>>20&1)<<31 | (imm>>1&0x3ff)<<21 | (imm>>11&1)<<20 | (imm>>12&0xff)<<12)
		return nil, true
	case elf.R_RISCV_BRANCH:
		v := c.pcrel()
		if v&1 != 0 || !fitsSigned(v, 13) {
			return fmt.Errorf("branch out of range (%#x)", v), true
		}
		if err := c.room(4); err != nil {
			return err, true
		}
		imm := uint32(v)
		c.setWord(c.word()&0x1fff07f | (imm>>12&1)<<31 | (imm>>5&0x3f)<<25 | (imm>>1&0xf)<<8 | (imm>>11&1)<<7)
		return nil, true
	case elf.R_RISCV_RVC_BRANCH:
		v := c.pcrel()
		if v&1 != 0 || !fitsSigned(v, 9) {
			return fmt.Errorf("compressed branch out of range (%#x)", v), true
		}
		if err := c.room(2); err != nil {
			return err, true
		}
		imm := uint16(v)
		h := le.Uint16(c.data[c.at:])&0xe383 | (imm>>8&1)<<12 | (imm>>3&3)<<10 | (imm>>6&3)<<5 | (imm>>1&3)<<3 | (imm>>5&1)<<2
		le.PutUint16(c.data[c.at:], h)
		return nil, true
	case elf.R_RISCV_RVC_JUMP:
		v := c.pcrel()
		if v&1 != 0 || !fitsSigned(v, 12) {
			return fmt.Errorf("compressed jump out of range (%#x)", v), true
		}
		if err := c.room(2); err != nil {
			return err, true
		}
		imm := uint16(v)
		h := le.Uint16(c.data[c.at:])&0xe003 | (imm>>11&1)<<12 | (imm>>4&1)<<11 | (imm>>8&3)<<9 | (imm>>10&1)<<8 |
			(imm>>6&1)<<7 | (imm>>7&1)<<6 | (imm>>1&7)<<3 | (imm>>5&1)<<2
		le.PutUint16(c.data[c.at:], h)
		return nil, true
	case elf.R_RISCV_ADD8, elf.R_RISCV_SUB8, elf.R_RISCV_SET8:
		if err := c.room(1); err != nil {
			return err, true
		}
		c.data[c.at] = byte(rvArith(typ, int64(c.data[c.at]), c.value()))
		return nil, true
	case elf.R_RISCV_ADD16, elf.R_RISCV_SUB16, elf.R_RISCV_SET16:
		if err := c.room(2); err != nil {
			return err, true
		}
		le.PutUint16(c.data[c.at:], uint16(rvArith(typ, int64(le.Uint16(c.data[c.at:])), c.value())))
		return nil, true
	case elf.R_RISCV_ADD32, elf.R_RISCV_SUB32, elf.R_RISCV_SET32:
		if err := c.room(4); err != nil {
			return err, true
		}
		le.PutUint32(c.data[c.at:], uint32(rvArith(typ, int64(le.Uint32(c.data[c.at:])), c.value())))
		return nil, true
	case elf.R_RISCV_ADD64, elf.R_RISCV_SUB64:
		if err := c.room(8); err != nil {
			return err, true
		}
		le.PutUint64(c.data[c.at:], uint64(rvArith(typ, int64(le.Uint64(c.data[c.at:])), c.value())))
		return nil, true
	case elf.R_RISCV_SUB6, elf.R_RISCV_SET6:
		if err := c.room(1); err != nil {
			return err, true
		}
		b := c.data[c.at]
		c.data[c.at] = b&0xc0 | byte(rvArith(typ, int64(b&0x3f), c.value()))&0x3f
		return nil, true
	case rvSetULEB128, rvSubULEB128:
		return c.rvULEB(typ), true
	}
	return nil, false
}

// rvArith applies RISC-V's assembler-difference relocations: ADD adds
// S+A to the field, SUB subtracts it, SET replaces it.
func rvArith(typ elf.R_RISCV, field, v int64) int64 {
	switch typ {
	case elf.R_RISCV_ADD8, elf.R_RISCV_ADD16, elf.R_RISCV_ADD32, elf.R_RISCV_ADD64:
		return field + v
	case elf.R_RISCV_SUB6, elf.R_RISCV_SUB8, elf.R_RISCV_SUB16, elf.R_RISCV_SUB32, elf.R_RISCV_SUB64:
		return field - v
	}
	return v
}

// rvULEB rewrites the ULEB128 at the place, keeping its encoded length:
// SET stores S+A, SUB subtracts S+A from it.
func (c *relocContext) rvULEB(typ elf.R_RISCV) error {
	n := uint64(0)
	var cur uint64
	for shift := uint(0); ; shift += 7 {
		if c.at+n >= uint64(len(c.data)) {
			return fmt.Errorf("ULEB128 relocation past the section end")
		}
		b := c.data[c.at+n]
		cur |= uint64(b&0x7f) << shift
		n++
		if b&0x80 == 0 {
			break
		}
	}
	v := uint64(c.value())
	if typ == rvSubULEB128 {
		v = cur - v
	}
	for i := uint64(0); i < n; i++ {
		b := byte(v & 0x7f)
		v >>= 7
		if i+1 < n {
			b |= 0x80
		}
		c.data[c.at+i] = b
	}
	if v != 0 {
		return fmt.Errorf("ULEB128 value does not fit its %d bytes", n)
	}
	return nil
}
