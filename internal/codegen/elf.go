package codegen

import (
	"encoding/binary"
	"fmt"

	"hilang/internal/backend"
	"hilang/internal/link"
)

// MainSymbol is the program's entry function on freestanding targets,
// which the startup code calls (runtime.go).
const MainSymbol = "hi_main"

// entrySymbol is the symbol of the backend's entry function on t.
func entrySymbol(t *target) string {
	if t.freestanding {
		return MainSymbol
	}
	return StartSymbol
}

// elfObject builds the relocatable object of u: .text with one symbol
// per function, .rodata with one per constant, the relocations the
// backend left, the notes, DWARF and .eh_frame.
func elfObject(t *target, u Unit) (*link.Object, error) {
	obj := u.Object
	if obj.Target != t.backend {
		return nil, fmt.Errorf("codegen: a %s object cannot be emitted for %s", obj.Target, t.triple)
	}
	o := &link.Object{Name: "hilang.o", Machine: t.machine, OSABI: t.osabi}
	if t.machine == link.EMRISCV {
		o.Flags = 0x5 // EF_RISCV_RVC | EF_RISCV_FLOAT_ABI_DOUBLE
	}
	text := o.AddSection(&link.Section{Name: ".text", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFExec,
		Data: append([]byte(nil), obj.Text...), Align: 16})
	name := func(fn string) string {
		if fn == obj.Entry && fn != "" {
			return entrySymbol(t)
		}
		return symbolName(fn, obj.Entry)
	}
	// The entry and a library's exported functions (separate compilation)
	// are global; everything else is local to the object.
	exported := map[string]bool{}
	for _, e := range obj.Exports {
		exported[e] = true
	}
	funcSyms := map[string]int{}
	vectors := map[string][]int{}
	for _, in := range obj.Interrupts {
		vectors[in.Func] = append(vectors[in.Func], in.Vector)
	}
	for _, f := range obj.Funcs {
		sym := name(f.Name)
		global := f.Name == obj.Entry && obj.Entry != "" || exported[f.Name]
		funcSyms[f.Name] = o.AddSymbol(link.Symbol{Name: sym, Section: text, Value: uint64(f.Start),
			Size: uint64(f.End - f.Start), Global: global, Type: link.STTFunc})
		for _, v := range vectors[f.Name] {
			// The runtime's vector table enters the handler by this name
			// (runtime.go).
			o.AddSymbol(link.Symbol{Name: interruptSymbol(v), Section: text, Value: uint64(f.Start),
				Size: uint64(f.End - f.Start), Global: true, Type: link.STTFunc})
		}
	}
	dataSyms := map[string]int{}
	if len(obj.Rodata) != 0 {
		ro := o.AddSection(&link.Section{Name: ".rodata", Type: link.SHTProgBits, Flags: link.SHFAlloc,
			Data: append([]byte(nil), obj.Rodata...), Align: 8})
		for _, d := range obj.DataSyms {
			dataSyms[d.Name] = o.AddSymbol(link.Symbol{Name: d.Name, Section: ro, Value: uint64(d.Offset),
				Size: uint64(d.Size), Type: link.STTObject})
		}
	}
	if obj.Bss != 0 {
		bss := o.AddSection(&link.Section{Name: ".bss", Type: link.SHTNoBits, Flags: link.SHFAlloc | link.SHFWrite,
			Size: uint64(obj.Bss), Align: 8})
		for _, d := range obj.BssSyms {
			dataSyms[d.Name] = o.AddSymbol(link.Symbol{Name: d.Name, Section: bss, Value: uint64(d.Offset),
				Size: uint64(d.Size), Type: link.STTObject})
		}
	}
	externs := map[string]int{}
	symbolOf := func(r backend.Reloc) int {
		if i, ok := dataSyms[r.Symbol]; ok {
			return i
		}
		if i, ok := funcSyms[r.Symbol]; ok {
			return i
		}
		ext := name(r.Symbol)
		if i, ok := externs[ext]; ok {
			return i
		}
		i := o.AddSymbol(link.Symbol{Name: ext, Section: link.Undef, Global: true})
		externs[ext] = i
		return i
	}
	labels := map[int]int{}
	for _, r := range obj.Relocs {
		typ, err := elfRelocType(t, r.Kind)
		if err != nil {
			return nil, err
		}
		var sym int
		if r.Kind == backend.RelocRVPCRelLo12I {
			// The low half names the auipc it pairs with by a local label.
			at, ok := pairOffset(obj.Relocs, r)
			if !ok {
				return nil, fmt.Errorf("codegen: PCREL_LO12_I at %#x has no PCREL_HI20", r.Offset)
			}
			if sym, ok = labels[at]; !ok {
				sym = o.AddSymbol(link.Symbol{Name: backend.PairLabel(at), Section: text, Value: uint64(at)})
				labels[at] = sym
			}
			o.Sections[text].Relocs = append(o.Sections[text].Relocs, link.Reloc{Offset: uint64(r.Offset), Type: typ, Symbol: sym})
			continue
		}
		sym = symbolOf(r)
		o.Sections[text].Relocs = append(o.Sections[text].Relocs, link.Reloc{Offset: uint64(r.Offset), Type: typ, Symbol: sym, Addend: r.Addend})
	}
	if t.machine == link.EMX86_64 {
		o.AddSection(&link.Section{Name: ".note.gnu.property", Type: link.SHTNote, Flags: link.SHFAlloc, Data: x86Property(u.CPU), Align: 8})
	}
	o.AddSection(&link.Section{Name: ".note.hilang.manifest", Type: link.SHTNote, Data: note("hilang", 1, u.Manifest), Align: 4})
	if err := addEhFrame(t, o, text, obj); err != nil {
		return nil, err
	}
	if u.Debug != nil {
		if err := addDWARF(t, o, text, obj, u.Debug, name); err != nil {
			return nil, err
		}
	}
	return o, nil
}

// pairOffset is the offset of the auipc whose PCREL_HI20 relocation the
// PCREL_LO12_I relocation lo pairs with (backend.PairLabel).
func pairOffset(relocs []backend.Reloc, lo backend.Reloc) (int, bool) {
	for _, r := range relocs {
		if r.Kind == backend.RelocRVPCRelHi20 && backend.PairLabel(r.Offset) == lo.Symbol {
			return r.Offset, true
		}
	}
	return 0, false
}

// elfRelocType is the ELF relocation type of kind on t.
func elfRelocType(t *target, kind backend.RelocKind) (uint32, error) {
	types := map[backend.RelocKind]uint32{}
	switch t.machine {
	case link.EMX86_64:
		types = map[backend.RelocKind]uint32{backend.RelocX86PC32: 2, backend.RelocX86PLT32: 4}
	case link.EMAArch64:
		types = map[backend.RelocKind]uint32{backend.RelocA64AdrPage: 275, backend.RelocA64AddLo12: 277, backend.RelocA64Call26: 283}
	case link.EMRISCV:
		types = map[backend.RelocKind]uint32{backend.RelocRVPCRelHi20: 23, backend.RelocRVPCRelLo12I: 24, backend.RelocRVCallPLT: 19}
	}
	typ, ok := types[kind]
	if !ok {
		return 0, fmt.Errorf("codegen: relocation kind %d does not exist on %s", kind, t.triple)
	}
	return typ, nil
}

// note encodes one ELF note.
func note(name string, typ uint32, desc []byte) []byte {
	out := binary.LittleEndian.AppendUint32(nil, uint32(len(name)+1))
	out = binary.LittleEndian.AppendUint32(out, uint32(len(desc)))
	out = binary.LittleEndian.AppendUint32(out, typ)
	out = append(out, name...)
	out = append(out, 0)
	for len(out)%4 != 0 {
		out = append(out, 0)
	}
	out = append(out, desc...)
	for len(out)%4 != 0 {
		out = append(out, 0)
	}
	return out
}

// x86Property is the GNU property note of x86-64 code for CPU features
// cpu. GNU_PROPERTY_X86_FEATURE_1_AND claims the control-flow enforcement
// the target CPU enables and the code satisfies: IBT with the ibt feature
// (the encoder starts every indirect-branch target — the stack-overflow
// signal handler and the exported functions — with endbr64), SHSTK with
// the shstk feature (every return matches its call); without either the
// property is absent, which claims neither. GNU_PROPERTY_X86_ISA_1_NEEDED
// names the micro-architecture level the instructions need, so the
// requirement is recorded at build time instead of checked at run time.
func x86Property(cpu backend.Features) []byte {
	le := binary.LittleEndian
	var cet uint32
	if cpu.Has(backend.FeatureIBT) {
		cet |= 1 // GNU_PROPERTY_X86_FEATURE_1_IBT
	}
	if cpu.Has(backend.FeatureSHSTK) {
		cet |= 2 // GNU_PROPERTY_X86_FEATURE_1_SHSTK
	}
	var desc []byte
	if cet != 0 {
		desc = le.AppendUint32(desc, 0xc0000002) // GNU_PROPERTY_X86_FEATURE_1_AND
		desc = le.AppendUint32(desc, 4)
		desc = le.AppendUint32(desc, cet)
		desc = le.AppendUint32(desc, 0)
	}
	level := backend.X86ISALevel(cpu)
	desc = le.AppendUint32(desc, 0xc0008002) // GNU_PROPERTY_X86_ISA_1_NEEDED
	desc = le.AppendUint32(desc, 4)
	desc = le.AppendUint32(desc, 1<<(level-1)) // BASELINE, V2, V3 or V4
	desc = le.AppendUint32(desc, 0)
	return note("GNU", 5, desc) // NT_GNU_PROPERTY_TYPE_0
}

// bpfObject is the ELF object the kernel's BPF loader takes: the program
// in .text, its license and the manifest note.
func bpfObject(u Unit) ([]byte, error) {
	o := &link.Object{Name: "hilang.o", Machine: 247}
	text := o.AddSection(&link.Section{Name: ".text", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFExec,
		Data: append([]byte(nil), u.Object.Text...), Align: 8})
	o.AddSection(&link.Section{Name: "license", Type: link.SHTProgBits, Flags: link.SHFAlloc, Data: []byte("MIT\x00"), Align: 1})
	o.AddSection(&link.Section{Name: ".note.hilang.manifest", Type: link.SHTNote, Data: note("hilang", 1, u.Manifest), Align: 4})
	o.AddSymbol(link.Symbol{Name: symbolName(u.Object.Entry, ""), Section: text, Size: uint64(len(u.Object.Text)), Global: true, Type: link.STTFunc})
	return o.Write()
}
