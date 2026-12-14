package link

import (
	"bytes"
	"debug/elf"
	"fmt"
)

// Read decodes an ELF64 little-endian relocatable object. The symbol table,
// string tables and RELA sections become Object.Symbols and the Relocs of
// the sections they apply to; every other section is kept as it is.
func Read(name string, data []byte) (*Object, error) {
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("link: %s: %w", name, err)
	}
	if f.Class != elf.ELFCLASS64 || f.Data != elf.ELFDATA2LSB {
		return nil, fmt.Errorf("link: %s: not a little-endian ELF64 file", name)
	}
	if f.Type != elf.ET_REL {
		return nil, fmt.Errorf("link: %s: not a relocatable object (type %s)", name, f.Type)
	}
	o := &Object{Name: name, Machine: uint16(f.Machine), OSABI: byte(f.OSABI), Flags: le.Uint32(data[48:])}
	index := make([]int, len(f.Sections)) // ELF section index → o.Sections index
	for i := range index {
		index[i] = -1
	}
	for i, s := range f.Sections {
		switch s.Type {
		case elf.SHT_NULL, elf.SHT_SYMTAB, elf.SHT_STRTAB, elf.SHT_RELA:
			continue
		case elf.SHT_REL:
			return nil, fmt.Errorf("link: %s: REL section %s (only RELA is supported)", name, s.Name)
		}
		sec := &Section{Name: s.Name, Type: uint32(s.Type), Flags: uint64(s.Flags), Align: s.Addralign, EntSize: s.Entsize}
		if s.Type == elf.SHT_NOBITS {
			sec.Size = s.Size
		} else if sec.Data, err = s.Data(); err != nil {
			return nil, fmt.Errorf("link: %s: section %s: %w", name, s.Name, err)
		}
		index[i] = o.AddSection(sec)
	}
	syms, err := f.Symbols()
	if err != nil && err != elf.ErrNoSymbols {
		return nil, fmt.Errorf("link: %s: %w", name, err)
	}
	for _, s := range syms {
		sym := Symbol{Name: s.Name, Value: s.Value, Size: s.Size, Global: elf.ST_BIND(s.Info) != elf.STB_LOCAL, Type: byte(elf.ST_TYPE(s.Info))}
		switch {
		case s.Section == elf.SHN_UNDEF:
			sym.Section = Undef
		case s.Section == elf.SHN_ABS:
			sym.Section = Abs
		case int(s.Section) < len(index) && index[s.Section] >= 0:
			sym.Section = index[s.Section]
		default:
			return nil, fmt.Errorf("link: %s: symbol %q in unsupported section %d", name, s.Name, s.Section)
		}
		o.AddSymbol(sym)
	}
	for _, s := range f.Sections {
		if s.Type != elf.SHT_RELA {
			continue
		}
		if int(s.Info) >= len(index) || index[s.Info] < 0 {
			return nil, fmt.Errorf("link: %s: %s applies to no kept section", name, s.Name)
		}
		target := o.Sections[index[s.Info]]
		blob, err := s.Data()
		if err != nil {
			return nil, fmt.Errorf("link: %s: %s: %w", name, s.Name, err)
		}
		for k := 0; k+relaSize <= len(blob); k += relaSize {
			info := le.Uint64(blob[k+8:])
			sym := int(info>>32) - 1 // debug/elf drops the null symbol
			if sym < 0 || sym >= len(o.Symbols) {
				return nil, fmt.Errorf("link: %s: %s: relocation against symbol %d", name, s.Name, sym+1)
			}
			target.Relocs = append(target.Relocs, Reloc{Offset: le.Uint64(blob[k:]), Type: uint32(info), Symbol: sym, Addend: int64(le.Uint64(blob[k+16:]))})
		}
	}
	return o, nil
}
