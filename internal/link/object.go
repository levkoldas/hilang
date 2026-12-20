// Package link is HILANG's linker (implementation.md §23.2): it reads ELF64
// relocatable objects — one per separately compiled module — and links
// them into one executable. Its design follows mold: one pass collects the
// input sections into output sections by name, a second resolves every
// global symbol, a third lays the output out deterministically (input
// order, no hash-map iteration, no timestamps), and the last copies the
// section contents into the output buffer and applies the relocations in
// place.
//
// Hosted executables are static PIEs: ET_DYN images with no PT_INTERP and
// no PT_DYNAMIC. Every relocation the HILANG encoders emit is PC-relative, so
// the kernel maps the image at a random base and jumps to the entry with
// nothing left to relocate. Freestanding images are ET_EXEC at a fixed
// base, the address the board's loader places them at.
package link

import (
	"encoding/binary"
	"fmt"
)

// ELF constants used by the reader, the writers and the linker.
const (
	EMX86_64  = 62
	EMAArch64 = 183
	EMRISCV   = 243

	etREL  = 1
	etEXEC = 2
	etDYN  = 3

	SHTProgBits = 1
	SHTSymTab   = 2
	SHTStrTab   = 3
	SHTRela     = 4
	// SHTRel is SHT_REL: relocations without addends, which the eBPF
	// ABI uses (libbpf reads no other kind).
	SHTRel    = 9
	SHTNote   = 7
	SHTNoBits = 8
	// SHTInitArray, SHTFiniArray and SHTPreinitArray hold the addresses
	// of a foreign object's constructors and destructors (crt.go in
	// internal/codegen runs the constructors).
	SHTInitArray    = 14
	SHTFiniArray    = 15
	SHTPreinitArray = 16
	shtGroup        = 17
	// shtX86Unwind is SHT_X86_64_UNWIND, the type clang gives .eh_frame.
	shtX86Unwind = 0x70000001

	SHFWrite     = 0x1
	SHFAlloc     = 0x2
	SHFExec      = 0x4
	SHFMerge     = 0x10
	SHFStrings   = 0x20
	SHFInfoLink  = 0x40
	shfGroup     = 0x200
	SHFTLS       = 0x400
	shnUndef     = 0
	shnAbs       = 0xfff1
	shnCommon    = 0xfff2
	STTNoType    = 0
	STTObject    = 1
	STTFunc      = 2
	STTSection   = 3
	STTFile      = 4
	STTTLS       = 6
	stbLocal     = 0
	stbGlobal    = 1
	stbWeak      = 2
	ehdrSize     = 64
	phdrSize     = 56
	shdrSize     = 64
	symSize      = 24
	relaSize     = 24
	relSize      = 16
	ptLoad       = 1
	ptNote       = 4
	ptPhdr       = 6
	ptTLS        = 7
	ptGNUEHFrame = 0x6474e550
	ptGNUStack   = 0x6474e551
	ptGNUProp    = 0x6474e553
)

// Symbol section indices besides real sections.
const (
	Undef = -1 // an undefined (external) symbol
	Abs   = -2 // an absolute value
)

// Section is one section of an object: its bytes (or, for SHT_NOBITS, its
// size) and the relocations that apply to them.
type Section struct {
	Name    string
	Type    uint32
	Flags   uint64
	Data    []byte
	Size    uint64 // SHT_NOBITS only; other sections are len(Data) long
	Align   uint64
	EntSize uint64
	Relocs  []Reloc
	// Rel writes Relocs as SHT_REL entries (.rel<name>) without addends:
	// the addend is in the relocated bytes (the eBPF ABI).
	Rel bool
}

func (s *Section) size() uint64 {
	if s.Type == SHTNoBits {
		return s.Size
	}
	return uint64(len(s.Data))
}

// Symbol is an ELF symbol. Section is an index into Object.Sections, Undef
// or Abs. A global symbol may be weak: a weak definition yields to a
// strong one, and an undefined weak symbol nothing defines is 0.
type Symbol struct {
	Name    string
	Section int
	Value   uint64
	Size    uint64
	Global  bool
	Weak    bool
	Type    byte
}

// Reloc is an ELF RELA entry: at Offset of its section, the value of
// Symbol (an index into Object.Symbols) plus Addend, encoded as Type.
type Reloc struct {
	Offset uint64
	Type   uint32
	Symbol int
	Addend int64
}

// Object is an ELF64 little-endian relocatable object.
type Object struct {
	// Name identifies the object in diagnostics (its file name).
	Name    string
	Machine uint16
	OSABI   byte
	Flags   uint32
	// Groups maps each section that belongs to a COMDAT group to the
	// group's signature; the linker keeps the first group of each
	// signature and discards the others' sections.
	Groups map[int]string
	// Sections and Symbols are in file order.
	Sections []*Section
	Symbols  []Symbol
	sectSyms map[int]int
}

// AddSection appends s and returns its index.
func (o *Object) AddSection(s *Section) int {
	if s.Align == 0 {
		s.Align = 1
	}
	o.Sections = append(o.Sections, s)
	return len(o.Sections) - 1
}

// AddSymbol appends s and returns its index.
func (o *Object) AddSymbol(s Symbol) int {
	o.Symbols = append(o.Symbols, s)
	return len(o.Symbols) - 1
}

// SectionSymbol is the index of the STT_SECTION symbol of section sec,
// which relocations use to address a place inside the section.
func (o *Object) SectionSymbol(sec int) int {
	if i, ok := o.sectSyms[sec]; ok {
		return i
	}
	if o.sectSyms == nil {
		o.sectSyms = map[int]int{}
	}
	i := o.AddSymbol(Symbol{Section: sec, Type: STTSection})
	o.sectSyms[sec] = i
	return i
}

// Section returns the index of the section called name, or -1.
func (o *Object) Section(name string) int {
	for i, s := range o.Sections {
		if s.Name == name {
			return i
		}
	}
	return -1
}

// Reloc types per machine for the references codegen writes into data and
// debug sections: a 64-bit absolute address, a 32-bit absolute value (a
// DWARF section offset) and a 32-bit PC-relative offset (.eh_frame).
func RelocAbs64(machine uint16) uint32 {
	switch machine {
	case EMAArch64:
		return 257 // R_AARCH64_ABS64
	case EMRISCV:
		return 2 // R_RISCV_64
	default:
		return 1 // R_X86_64_64
	}
}

// RelocAbs32 is the 32-bit absolute relocation of machine.
func RelocAbs32(machine uint16) uint32 {
	switch machine {
	case EMAArch64:
		return 258 // R_AARCH64_ABS32
	case EMRISCV:
		return 1 // R_RISCV_32
	default:
		return 10 // R_X86_64_32
	}
}

// RelocPC32 is the 32-bit PC-relative data relocation of machine.
func RelocPC32(machine uint16) uint32 {
	switch machine {
	case EMAArch64:
		return 261 // R_AARCH64_PREL32
	case EMRISCV:
		return 57 // R_RISCV_32_PCREL
	default:
		return 2 // R_X86_64_PC32
	}
}

// stringTable builds an ELF string table, sharing equal strings.
type stringTable struct {
	data []byte
	off  map[string]uint32
}

func newStringTable() *stringTable {
	return &stringTable{data: []byte{0}, off: map[string]uint32{"": 0}}
}

func (t *stringTable) add(s string) uint32 {
	if off, ok := t.off[s]; ok {
		return off
	}
	off := uint32(len(t.data))
	t.data = append(append(t.data, s...), 0)
	t.off[s] = off
	return off
}

func alignUp(v, a uint64) uint64 {
	if a <= 1 {
		return v
	}
	return (v + a - 1) / a * a
}

var le = binary.LittleEndian

func putSym(dst []byte, name uint32, info, other byte, shndx uint16, value, size uint64) {
	le.PutUint32(dst[0:], name)
	dst[4], dst[5] = info, other
	le.PutUint16(dst[6:], shndx)
	le.PutUint64(dst[8:], value)
	le.PutUint64(dst[16:], size)
}

func putShdr(dst []byte, name, typ uint32, flags, addr, off, size uint64, link, info uint32, align, entsize uint64) {
	le.PutUint32(dst[0:], name)
	le.PutUint32(dst[4:], typ)
	le.PutUint64(dst[8:], flags)
	le.PutUint64(dst[16:], addr)
	le.PutUint64(dst[24:], off)
	le.PutUint64(dst[32:], size)
	le.PutUint32(dst[40:], link)
	le.PutUint32(dst[44:], info)
	le.PutUint64(dst[48:], align)
	le.PutUint64(dst[56:], entsize)
}

func putEhdr(dst []byte, osabi byte, etype, machine uint16, entry, phoff, shoff uint64, flags uint32, phnum, shnum, shstrndx int) {
	copy(dst, []byte{0x7f, 'E', 'L', 'F', 2, 1, 1, osabi})
	le.PutUint16(dst[16:], etype)
	le.PutUint16(dst[18:], machine)
	le.PutUint32(dst[20:], 1)
	le.PutUint64(dst[24:], entry)
	le.PutUint64(dst[32:], phoff)
	le.PutUint64(dst[40:], shoff)
	le.PutUint32(dst[48:], flags)
	le.PutUint16(dst[52:], ehdrSize)
	if phnum > 0 {
		le.PutUint16(dst[54:], phdrSize)
	}
	le.PutUint16(dst[56:], uint16(phnum))
	le.PutUint16(dst[58:], shdrSize)
	le.PutUint16(dst[60:], uint16(shnum))
	le.PutUint16(dst[62:], uint16(shstrndx))
}

// Write encodes o as an ELF64 relocatable object. Local symbols come
// before global ones, as ELF requires; each section with relocations is
// followed by its .rela section after all content sections.
func (o *Object) Write() ([]byte, error) {
	order := make([]int, 0, len(o.Symbols))
	for i, s := range o.Symbols {
		if !s.Global {
			order = append(order, i)
		}
	}
	locals := len(order) + 1
	for i, s := range o.Symbols {
		if s.Global {
			order = append(order, i)
		}
	}
	newIndex := make([]uint32, len(o.Symbols))
	for n, i := range order {
		newIndex[i] = uint32(n + 1)
	}
	shstr := newStringTable()
	strtab := newStringTable()
	type outSect struct {
		name, typ          uint32
		flags, size, align uint64
		entsize            uint64
		link, info         uint32
		data               []byte
		off                uint64
	}
	secs := []outSect{{}}
	for _, s := range o.Sections {
		secs = append(secs, outSect{name: shstr.add(s.Name), typ: s.Type, flags: s.Flags, size: s.size(),
			align: s.Align, entsize: s.EntSize, data: s.Data})
	}
	symtabIndex := uint32(len(o.Sections) + 1)
	for _, s := range o.Sections {
		if len(s.Relocs) != 0 {
			symtabIndex++
		}
	}
	for i, s := range o.Sections {
		if len(s.Relocs) == 0 {
			continue
		}
		size, typ, prefix := relaSize, uint32(SHTRela), ".rela"
		if s.Rel {
			size, typ, prefix = relSize, SHTRel, ".rel"
		}
		blob := make([]byte, size*len(s.Relocs))
		for k, r := range s.Relocs {
			if r.Symbol < 0 || r.Symbol >= len(o.Symbols) {
				return nil, fmt.Errorf("link: %s: relocation against symbol %d of %d", s.Name, r.Symbol, len(o.Symbols))
			}
			if s.Rel && r.Addend != 0 {
				return nil, fmt.Errorf("link: %s: an SHT_REL relocation has no addend", s.Name)
			}
			le.PutUint64(blob[k*size:], r.Offset)
			le.PutUint64(blob[k*size+8:], uint64(newIndex[r.Symbol])<<32|uint64(r.Type))
			if !s.Rel {
				le.PutUint64(blob[k*size+16:], uint64(r.Addend))
			}
		}
		secs = append(secs, outSect{name: shstr.add(prefix + s.Name), typ: typ, flags: SHFInfoLink,
			size: uint64(len(blob)), align: 8, entsize: uint64(size), link: symtabIndex, info: uint32(i + 1), data: blob})
	}
	symtab := make([]byte, symSize*(len(order)+1))
	for n, i := range order {
		s := o.Symbols[i]
		bind := byte(stbLocal)
		switch {
		case s.Weak:
			bind = stbWeak
		case s.Global:
			bind = stbGlobal
		}
		var shndx uint16
		switch {
		case s.Section == Undef:
			shndx = shnUndef
		case s.Section == Abs:
			shndx = shnAbs
		case s.Section >= 0 && s.Section < len(o.Sections):
			shndx = uint16(s.Section + 1)
		default:
			return nil, fmt.Errorf("link: symbol %q in section %d of %d", s.Name, s.Section, len(o.Sections))
		}
		putSym(symtab[(n+1)*symSize:], strtab.add(s.Name), bind<<4|s.Type, 0, shndx, s.Value, s.Size)
	}
	strIndex := uint32(len(secs) + 1)
	secs = append(secs, outSect{name: shstr.add(".symtab"), typ: SHTSymTab, size: uint64(len(symtab)), align: 8,
		entsize: symSize, link: strIndex, info: uint32(locals), data: symtab})
	secs = append(secs, outSect{name: shstr.add(".strtab"), typ: SHTStrTab, size: uint64(len(strtab.data)), align: 1, data: strtab.data})
	shstrIndex := len(secs)
	nameOff := shstr.add(".shstrtab")
	secs = append(secs, outSect{name: nameOff, typ: SHTStrTab, align: 1})
	secs[shstrIndex].data = shstr.data
	secs[shstrIndex].size = uint64(len(shstr.data))
	off := uint64(ehdrSize)
	for i := 1; i < len(secs); i++ {
		off = alignUp(off, secs[i].align)
		secs[i].off = off
		if secs[i].typ != SHTNoBits {
			off += secs[i].size
		}
	}
	shoff := alignUp(off, 8)
	out := make([]byte, shoff+uint64(len(secs))*shdrSize)
	putEhdr(out, o.OSABI, etREL, o.Machine, 0, 0, shoff, o.Flags, 0, len(secs), shstrIndex)
	for i, s := range secs {
		if i > 0 && s.typ != SHTNoBits {
			copy(out[s.off:], s.data)
		}
		putShdr(out[shoff+uint64(i)*shdrSize:], s.name, s.typ, s.flags, 0, s.off, s.size, s.link, s.info, s.align, s.entsize)
	}
	return out, nil
}
