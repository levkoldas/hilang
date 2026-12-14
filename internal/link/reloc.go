package link

import "fmt"

// RISC-V relocation types the linker treats specially.
const (
	rvPCRelHi20  = 23
	rvPCRelLo12I = 24
)

// relocContext is one relocation to apply: the place at offset at of data
// (address P), the symbol value S and addend A; hiValue is, for a RISC-V
// PCREL_LO12_I, the S+A-P of the PCREL_HI20 it pairs with.
type relocContext struct {
	data    []byte
	at      uint64
	S       uint64
	A       int64
	P       uint64
	hiValue int64
}

func (c *relocContext) word() uint32       { return le.Uint32(c.data[c.at:]) }
func (c *relocContext) setWord(w uint32)   { le.PutUint32(c.data[c.at:], w) }
func (c *relocContext) value() int64       { return int64(c.S) + c.A }
func (c *relocContext) pcrel() int64       { return int64(c.S) + c.A - int64(c.P) }
func fitsSigned(v int64, bits uint) bool   { return v >= -(1<<(bits-1)) && v < 1<<(bits-1) }
func fitsUnsigned(v int64, bits uint) bool { return v >= 0 && v < 1<<bits }

func (c *relocContext) put64(v int64) error {
	if c.at+8 > uint64(len(c.data)) {
		return fmt.Errorf("64-bit relocation past the section end")
	}
	le.PutUint64(c.data[c.at:], uint64(v))
	return nil
}

func (c *relocContext) put32(v int64, ok bool) error {
	if !ok {
		return fmt.Errorf("relocation value %#x does not fit in 32 bits", v)
	}
	le.PutUint32(c.data[c.at:], uint32(v))
	return nil
}

// applyReloc writes the relocation of ELF type typ for machine.
func applyReloc(machine uint16, typ uint32, c *relocContext) error {
	switch machine {
	case EMX86_64:
		switch typ {
		case 1: // R_X86_64_64
			return c.put64(c.value())
		case 2, 4: // R_X86_64_PC32, R_X86_64_PLT32
			v := c.pcrel()
			return c.put32(v, fitsSigned(v, 32))
		case 10: // R_X86_64_32
			v := c.value()
			return c.put32(v, fitsUnsigned(v, 32))
		case 11: // R_X86_64_32S
			v := c.value()
			return c.put32(v, fitsSigned(v, 32))
		case 24: // R_X86_64_PC64
			return c.put64(c.pcrel())
		}
	case EMAArch64:
		switch typ {
		case 257: // R_AARCH64_ABS64
			return c.put64(c.value())
		case 258: // R_AARCH64_ABS32
			v := c.value()
			return c.put32(v, fitsSigned(v, 32) || fitsUnsigned(v, 32))
		case 260: // R_AARCH64_PREL64
			return c.put64(c.pcrel())
		case 261: // R_AARCH64_PREL32
			v := c.pcrel()
			return c.put32(v, fitsSigned(v, 32))
		case 275: // R_AARCH64_ADR_PREL_PG_HI21
			v := (c.value() &^ 0xfff) - (int64(c.P) &^ 0xfff)
			imm := v >> 12
			if !fitsSigned(imm, 21) {
				return fmt.Errorf("ADR_PREL_PG_HI21 out of range (%#x)", v)
			}
			w := c.word() &^ (3<<29 | 0x7ffff<<5)
			c.setWord(w | uint32(imm&3)<<29 | uint32((imm>>2)&0x7ffff)<<5)
			return nil
		case 277: // R_AARCH64_ADD_ABS_LO12_NC
			c.setWord(c.word()&^(0xfff<<10) | uint32(c.value()&0xfff)<<10)
			return nil
		case 282, 283: // R_AARCH64_JUMP26, R_AARCH64_CALL26
			v := c.pcrel()
			if v%4 != 0 || !fitsSigned(v, 28) {
				return fmt.Errorf("branch out of range (%#x)", v)
			}
			c.setWord(c.word()&^0x03ffffff | uint32(v>>2)&0x03ffffff)
			return nil
		}
	case EMRISCV:
		switch typ {
		case 1: // R_RISCV_32
			v := c.value()
			return c.put32(v, fitsSigned(v, 32) || fitsUnsigned(v, 32))
		case 2: // R_RISCV_64
			return c.put64(c.value())
		case 57: // R_RISCV_32_PCREL
			v := c.pcrel()
			return c.put32(v, fitsSigned(v, 32))
		case rvPCRelHi20:
			v := c.pcrel()
			hi := (v + 0x800) >> 12
			if !fitsSigned(hi, 20) {
				return fmt.Errorf("PCREL_HI20 out of range (%#x)", v)
			}
			c.setWord(c.word()&0xfff | uint32(hi&0xfffff)<<12)
			return nil
		case rvPCRelLo12I:
			c.setWord(c.word()&0xfffff | uint32(c.hiValue&0xfff)<<20)
			return nil
		case 18, 19: // R_RISCV_CALL, R_RISCV_CALL_PLT: auipc + jalr
			v := c.pcrel()
			hi := (v + 0x800) >> 12
			if !fitsSigned(hi, 20) {
				return fmt.Errorf("call out of range (%#x)", v)
			}
			if c.at+8 > uint64(len(c.data)) {
				return fmt.Errorf("CALL relocation past the section end")
			}
			lo := v - hi<<12
			c.setWord(c.word()&0xfff | uint32(hi&0xfffff)<<12)
			jalr := le.Uint32(c.data[c.at+4:])
			le.PutUint32(c.data[c.at+4:], jalr&0xfffff|uint32(lo&0xfff)<<20)
			return nil
		case 51: // R_RISCV_RELAX: a hint, no relaxation is done
			return nil
		}
	}
	return fmt.Errorf("unsupported relocation type %d for machine %d", typ, machine)
}
