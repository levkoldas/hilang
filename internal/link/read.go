package link

import (
	"bytes"
	"debug/elf"
	"fmt"
)

// Read decodes an ELF64 little-endian relocatable object: HILANG's own,
// or one a C compiler wrote (foreign function interface). The symbol
// table, string tables and RELA sections become Object.Symbols and the
// Relocs of the sections they apply to; every other section is kept as
// it is, except:
//
//   - SHT_GROUP sections (COMDAT groups) and LLVM's address-significance
//     tables are dropped; each group's member sections are kept with
//     their group's signature (Object.Groups), so the linker keeps one
//     copy of a group per signature;
//   - clang's SHT_X86_64_UNWIND .eh_frame is read as SHT_PROGBITS;
//   - a common symbol (SHN_COMMON, C's tentative definition) becomes a
//     weak definition in a zero-filled section of its own, so a real
//     definition elsewhere takes precedence and only one copy is kept.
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
	var groups []*elf.Section
	for i, s := range f.Sections {
		switch {
		case s.Type == elf.SHT_NULL, s.Type == elf.SHT_SYMTAB, s.Type == elf.SHT_STRTAB, s.Type == elf.SHT_RELA:
			continue
		case s.Type == elf.SHT_REL:
			return nil, fmt.Errorf("link: %s: REL section %s (only RELA is supported)", name, s.Name)
		case s.Type == shtGroup:
			groups = append(groups, s)
			continue
		case s.Type >= 0x6fff4c00 && s.Type <= 0x6fff4cff:
			// LLVM's own sections (address-significance tables, call
			// graph profiles): hints for its linker only.
			continue
		}
		typ := uint32(s.Type)
		if typ == shtX86Unwind {
			typ = SHTProgBits
		}
		sec := &Section{Name: s.Name, Type: typ, Flags: uint64(s.Flags) &^ shfGroup, Align: s.Addralign, EntSize: s.Entsize}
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
	for _, g := range groups {
		blob, err := g.Data()
		if err != nil {
			return nil, fmt.Errorf("link: %s: %s: %w", name, g.Name, err)
		}
		if len(blob) < 4 || int(g.Info) < 1 || int(g.Info) > len(syms) {
			return nil, fmt.Errorf("link: %s: malformed section group %s", name, g.Name)
		}
		if le.Uint32(blob)&1 == 0 {
			continue // not a COMDAT group: its members are ordinary sections
		}
		signature := syms[g.Info-1].Name
		for k := 4; k+4 <= len(blob); k += 4 {
			member := int(le.Uint32(blob[k:]))
			if member < len(index) && index[member] >= 0 {
				if o.Groups == nil {
					o.Groups = map[int]string{}
				}
				o.Groups[index[member]] = signature
			}
		}
	}
	for _, s := range syms {
		bind := elf.ST_BIND(s.Info)
		sym := Symbol{Name: s.Name, Value: s.Value, Size: s.Size, Global: bind != elf.STB_LOCAL, Weak: bind == elf.STB_WEAK,
			Type: byte(elf.ST_TYPE(s.Info))}
		switch {
		case s.Section == elf.SHN_UNDEF:
			sym.Section = Undef
		case s.Section == elf.SHN_ABS:
			sym.Section = Abs
		case s.Section == elf.SHN_COMMON:
			// A tentative definition: Value is its alignment.
			sym.Section = o.AddSection(&Section{Name: ".bss.common." + s.Name, Type: SHTNoBits, Flags: SHFAlloc | SHFWrite,
				Size: s.Size, Align: max(s.Value, 1)})
			sym.Value, sym.Weak = 0, true
		case int(s.Section) < len(index) && index[s.Section] >= 0:
			sym.Section = index[s.Section]
		case int(s.Section) < len(f.Sections) && (sym.Type == STTSection || !sym.Global):
			// A local or section symbol of a dropped section: nothing
			// relocates against it.
			sym.Section = Abs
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
			if int(s.Info) < len(f.Sections) && f.Sections[s.Info].Type >= 0x6fff4c00 && f.Sections[s.Info].Type <= 0x6fff4cff {
				continue
			}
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
				if sym == -1 && uint32(info) == 0 {
					continue // R_*_NONE
				}
				if sym == -1 && relocWithoutSymbol(o.Machine, uint32(info)) {
					target.Relocs = append(target.Relocs, Reloc{Offset: le.Uint64(blob[k:]), Type: uint32(info), Symbol: -1, Addend: int64(le.Uint64(blob[k+16:]))})
					continue
				}
				return nil, fmt.Errorf("link: %s: %s: relocation against symbol %d", name, s.Name, sym+1)
			}
			target.Relocs = append(target.Relocs, Reloc{Offset: le.Uint64(blob[k:]), Type: uint32(info), Symbol: sym, Addend: int64(le.Uint64(blob[k+16:]))})
		}
	}
	return o, nil
}

// relocWithoutSymbol reports relocations that name no symbol: RISC-V's
// relaxation hints (R_RISCV_RELAX, R_RISCV_ALIGN).
func relocWithoutSymbol(machine uint16, typ uint32) bool {
	return machine == EMRISCV && (typ == uint32(elf.R_RISCV_RELAX) || typ == uint32(elf.R_RISCV_ALIGN))
}
