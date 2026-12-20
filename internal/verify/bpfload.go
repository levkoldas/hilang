package verify

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sort"

	"hilang/internal/backend"
)

// Loading an eBPF ELF object the way libbpf loads it: the program is the
// section of its global function (an object without one runs .text from
// its start); the .text functions it calls are appended after it, called
// ones first-come, and every call and map load is relocated from the
// object's SHT_REL sections (R_BPF_64_32 against a .text function,
// R_BPF_64_64 against a .maps variable); the maps are created from their
// BTF definitions; the license, the BTF and the func_info/line_info of
// the program are checked as the kernel checks them at BPF_PROG_LOAD.

// ELF relocation types of the eBPF ABI.
const (
	rBPF64_64 = 1
	rBPF64_32 = 10
)

// BPF map types (include/uapi/linux/bpf.h) the loader creates.
const (
	BPFMapHash        = uint32(backend.BPFMapHash)
	BPFMapArray       = uint32(backend.BPFMapArray)
	BPFMapPerCPUHash  = uint32(backend.BPFMapPerCPUHash)
	BPFMapPerCPUArray = uint32(backend.BPFMapPerCPUArray)
	BPFMapLRUHash     = uint32(backend.BPFMapLRUHash)
	BPFMapRingBuf     = uint32(backend.BPFMapRingBuf)
)

// BPFNumCPU is the number of CPUs of the model: per-CPU maps hold one
// value per CPU, and a run says which CPU it runs on.
const BPFNumCPU = 4

// BPFObject is a loaded eBPF object: the relocated program, its maps
// (whose state persists across runs) and what the loader checked.
type BPFObject struct {
	// Section names the program type and attach point; Context is the
	// program type it implies.
	Section string
	Context backend.BPFContext
	License string
	Maps    []*BPFMap
	BTF     *BTF
	// Funcs are the program's functions after relocation: name and first
	// instruction (the program first).
	Funcs []BPFFunc
	// Lines is the program's line_info, at instruction indexes.
	Lines []BPFLine
	insns []bpfInsn
	rng   uint64
	// btf is the .BTF section; funcTypes the FUNC type of each
	// subprogram (func_info), for a kernel load.
	btf       []byte
	funcTypes []uint32
}

// BPFFunc is a function of a loaded program: its name and first
// instruction, and where it came from (section and byte offset).
type BPFFunc struct {
	Name    string
	Start   int
	section string
	offset  uint32
}

// BPFLine is a line_info row of a loaded program.
type BPFLine struct {
	Insn      int
	File      string
	Line, Col uint32
	raw       [3]uint32
}

// Map returns the map named name, or nil.
func (o *BPFObject) Map(name string) *BPFMap {
	for _, m := range o.Maps {
		if m.Name == name {
			return m
		}
	}
	return nil
}

// LoadBPFObject loads an EM_BPF relocatable object.
func LoadBPFObject(data []byte) (*BPFObject, error) {
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("bpf elf: %w", err)
	}
	if f.Machine != elf.EM_BPF || f.Type != elf.ET_REL || f.Class != elf.ELFCLASS64 || f.Data != elf.ELFDATA2LSB {
		return nil, fmt.Errorf("bpf elf: not a little-endian 64-bit EM_BPF relocatable object")
	}
	syms, err := f.Symbols()
	if err != nil && !errors.Is(err, elf.ErrNoSymbols) {
		return nil, fmt.Errorf("bpf elf: symbols: %w", err)
	}
	o := &BPFObject{rng: 0x9e3779b97f4a7c15}
	// The program: the executable section holding a global function.
	var prog *elf.Section
	for _, s := range syms {
		if elf.ST_TYPE(s.Info) != elf.STT_FUNC || elf.ST_BIND(s.Info) != elf.STB_GLOBAL || int(s.Section) >= len(f.Sections) {
			continue
		}
		sec := f.Sections[s.Section]
		if sec.Flags&elf.SHF_EXECINSTR == 0 {
			continue
		}
		if prog != nil && prog != sec {
			return nil, fmt.Errorf("bpf elf: programs in both %s and %s; the model loads one", prog.Name, sec.Name)
		}
		if s.Value != 0 {
			return nil, fmt.Errorf("bpf elf: program %s does not start its section %s", s.Name, sec.Name)
		}
		prog = sec
	}
	if prog == nil {
		return nil, errors.New("bpf elf: no global function: no program")
	}
	if prog.Name != ".text" {
		o.Section = prog.Name
		o.Context = backend.BPFContextOf(prog.Name)
		if o.Context == backend.BPFNoContext {
			return nil, fmt.Errorf("bpf elf: section %q names no program type the model knows", prog.Name)
		}
	}
	if lic := f.Section("license"); lic != nil {
		b, err := lic.Data()
		if err != nil {
			return nil, err
		}
		end := bytes.IndexByte(b, 0)
		if end < 0 {
			return nil, errors.New("bpf elf: the license is not NUL-terminated")
		}
		o.License = string(b[:end])
	}
	// BTF: required to define maps, and to check func_info and line_info.
	var ext *BTFExt
	if s := f.Section(".BTF"); s != nil {
		b, err := s.Data()
		if err != nil {
			return nil, err
		}
		o.btf = b
		if o.BTF, err = ParseBTF(b); err != nil {
			return nil, err
		}
		if s := f.Section(".BTF.ext"); s != nil {
			b, err := s.Data()
			if err != nil {
				return nil, err
			}
			if ext, err = ParseBTFExt(b, o.BTF); err != nil {
				return nil, err
			}
		}
	}
	mapAt, err := o.createMaps(f, syms)
	if err != nil {
		return nil, err
	}
	relocs, err := bpfRelocations(f, syms)
	if err != nil {
		return nil, err
	}
	if err := o.link(f, prog, syms, relocs, mapAt); err != nil {
		return nil, err
	}
	if ext != nil {
		if err := o.checkExt(ext); err != nil {
			return nil, err
		}
	}
	if err := verifyBPF(o.insns, o.env()); err != nil {
		return nil, err
	}
	return o, nil
}

// bpfReloc is one relocation of a code section.
type bpfReloc struct {
	off uint64
	typ uint32
	sym elf.Symbol
}

// bpfRelocations reads every SHT_REL section, by the section it applies to.
func bpfRelocations(f *elf.File, syms []elf.Symbol) (map[*elf.Section][]bpfReloc, error) {
	out := map[*elf.Section][]bpfReloc{}
	for _, s := range f.Sections {
		switch s.Type {
		case elf.SHT_RELA:
			return nil, fmt.Errorf("bpf elf: %s: libbpf reads only SHT_REL relocations", s.Name)
		case elf.SHT_REL:
		default:
			continue
		}
		if int(s.Info) >= len(f.Sections) {
			return nil, fmt.Errorf("bpf elf: %s applies to no section", s.Name)
		}
		b, err := s.Data()
		if err != nil {
			return nil, err
		}
		if len(b)%16 != 0 {
			return nil, fmt.Errorf("bpf elf: %s is not a whole number of Elf64_Rel", s.Name)
		}
		target := f.Sections[s.Info]
		for at := 0; at < len(b); at += 16 {
			info := binary.LittleEndian.Uint64(b[at+8:])
			sym := int(info >> 32)
			if sym == 0 || sym > len(syms) {
				return nil, fmt.Errorf("bpf elf: %s: relocation against symbol %d", s.Name, sym)
			}
			out[target] = append(out[target], bpfReloc{off: binary.LittleEndian.Uint64(b[at:]), typ: uint32(info), sym: syms[sym-1]})
		}
	}
	return out, nil
}

// createMaps creates the maps the BTF DATASEC .maps defines, and returns
// them by their offset in .maps.
func (o *BPFObject) createMaps(f *elf.File, syms []elf.Symbol) (map[uint64]int, error) {
	maps := f.Section(".maps")
	at := map[uint64]int{}
	if maps == nil {
		return at, nil
	}
	if o.BTF == nil {
		return nil, errors.New("bpf elf: .maps without BTF: the maps have no definition")
	}
	var sec *BTFType
	for i := range o.BTF.Types {
		if t := &o.BTF.Types[i]; t.Kind == btfKindDatasec && t.Name == ".maps" {
			sec = t
		}
	}
	if sec == nil {
		return nil, errors.New("bpf elf: BTF has no DATASEC .maps")
	}
	if uint64(sec.SizeOrType) != maps.Size {
		return nil, fmt.Errorf("bpf elf: DATASEC .maps is %d bytes, the section %d", sec.SizeOrType, maps.Size)
	}
	for _, v := range sec.Members {
		vt := o.BTF.Types[v.Type]
		m, err := o.mapDef(vt.Name, o.BTF.resolve(vt.SizeOrType))
		if err != nil {
			return nil, err
		}
		found := false
		for _, s := range syms {
			if s.Name == vt.Name && int(s.Section) < len(f.Sections) && f.Sections[s.Section] == maps {
				if s.Value != uint64(v.Offset) {
					return nil, fmt.Errorf("bpf elf: map %s at %d, its BTF variable at %d", s.Name, s.Value, v.Offset)
				}
				found = true
			}
		}
		if !found {
			return nil, fmt.Errorf("bpf elf: map %s has no symbol in .maps", vt.Name)
		}
		at[uint64(v.Offset)] = len(o.Maps)
		o.Maps = append(o.Maps, m)
	}
	return at, nil
}

// mapDef reads a BTF-defined map: a struct of `int (*type)[T]`,
// `int (*max_entries)[N]`, and `K *key`/`V *value` or
// `int (*key_size)[n]`/`int (*value_size)[n]`.
func (o *BPFObject) mapDef(name string, id uint32) (*BPFMap, error) {
	b := o.BTF
	st := b.Types[id]
	if st.Kind != btfKindStruct {
		return nil, fmt.Errorf("bpf map %s: its type is no struct", name)
	}
	m := &BPFMap{Name: name}
	arrayLen := func(member uint32) (uint32, bool) {
		p := b.Types[b.resolve(member)]
		if p.Kind != btfKindPtr {
			return 0, false
		}
		a := b.Types[b.resolve(p.SizeOrType)]
		return a.Nelems, a.Kind == btfKindArray
	}
	pointee := func(member uint32) (uint32, error) {
		p := b.Types[b.resolve(member)]
		if p.Kind != btfKindPtr {
			return 0, fmt.Errorf("bpf map %s: key and value are pointers", name)
		}
		return b.Size(p.SizeOrType)
	}
	for _, mem := range st.Members {
		var ok bool
		var err error
		switch mem.Name {
		case "type":
			m.Type, ok = arrayLen(mem.Type)
		case "max_entries":
			m.MaxEntries, ok = arrayLen(mem.Type)
		case "key_size":
			m.KeySize, ok = arrayLen(mem.Type)
		case "value_size":
			m.ValueSize, ok = arrayLen(mem.Type)
		case "key":
			m.KeySize, err = pointee(mem.Type)
			ok = err == nil
		case "value":
			m.ValueSize, err = pointee(mem.Type)
			ok = err == nil
		case "map_flags":
			_, ok = arrayLen(mem.Type)
		default:
			return nil, fmt.Errorf("bpf map %s: unknown definition member %q", name, mem.Name)
		}
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, fmt.Errorf("bpf map %s: member %s is malformed", name, mem.Name)
		}
	}
	if err := m.check(); err != nil {
		return nil, err
	}
	m.init()
	return m, nil
}

// link lays out the program and the .text functions it calls, and
// applies the relocations. A program in .text (one without a program
// section) is its own function there, the functions it calls laid out
// after it as for a program in its own section.
func (o *BPFObject) link(f *elf.File, prog *elf.Section, syms []elf.Symbol, relocs map[*elf.Section][]bpfReloc, mapAt map[uint64]int) error {
	text := f.Section(".text")
	code := func(s *elf.Section) ([]bpfInsn, error) {
		b, err := s.Data()
		if err != nil {
			return nil, err
		}
		return decodeBPF(b)
	}
	// Functions of .text, by start.
	type textFunc struct {
		name       string
		start, end uint64
	}
	var funcs []textFunc
	var textCode []bpfInsn
	if text != nil {
		for _, s := range syms {
			if elf.ST_TYPE(s.Info) == elf.STT_FUNC && int(s.Section) < len(f.Sections) && f.Sections[s.Section] == text {
				funcs = append(funcs, textFunc{s.Name, s.Value, s.Value + s.Size})
			}
		}
		sort.Slice(funcs, func(i, j int) bool { return funcs[i].start < funcs[j].start })
		var err error
		if textCode, err = code(text); err != nil {
			return err
		}
	}
	progName, progSize := "", uint64(0)
	for _, s := range syms {
		if elf.ST_TYPE(s.Info) == elf.STT_FUNC && elf.ST_BIND(s.Info) == elf.STB_GLOBAL && int(s.Section) < len(f.Sections) && f.Sections[s.Section] == prog {
			progName, progSize = s.Name, s.Size
		}
	}
	placed := map[uint64]int{} // .text function start (bytes) → instruction index
	var main []bpfInsn
	if prog == text {
		// The program starts .text (Load checks it).
		if progSize == 0 || progSize%8 != 0 || progSize > uint64(8*len(textCode)) {
			return fmt.Errorf("bpf elf: function %s has a bad extent", progName)
		}
		main = textCode[:progSize/8]
		placed[0] = 0
	} else {
		var err error
		if main, err = code(prog); err != nil {
			return err
		}
	}
	o.insns = append(o.insns, main...)
	o.Funcs = []BPFFunc{{Name: progName, Start: 0, section: prog.Name}}
	// segment: a laid-out range of a section, for relocation.
	type segment struct {
		sec        *elf.Section
		start, end uint64 // section bytes
		base       int    // instruction index of start
	}
	segs := []segment{{prog, 0, uint64(8 * len(main)), 0}}
	place := func(start uint64) (int, error) {
		if at, ok := placed[start]; ok {
			return at, nil
		}
		i := slices.IndexFunc(funcs, func(t textFunc) bool { return t.start == start })
		if i < 0 {
			return 0, fmt.Errorf("bpf elf: call into .text at %d, where no function starts", start)
		}
		fn := funcs[i]
		if fn.end > uint64(8*len(textCode)) || fn.end <= fn.start || fn.start%8 != 0 || fn.end%8 != 0 {
			return 0, fmt.Errorf("bpf elf: function %s has a bad extent", fn.name)
		}
		at := len(o.insns)
		placed[start] = at
		o.insns = append(o.insns, textCode[fn.start/8:fn.end/8]...)
		o.Funcs = append(o.Funcs, BPFFunc{Name: fn.name, Start: at, section: text.Name, offset: uint32(fn.start)})
		segs = append(segs, segment{text, fn.start, fn.end, at})
		return at, nil
	}
	for k := 0; k < len(segs); k++ {
		seg := segs[k]
		rels := relocs[seg.sec]
		for i := range rels {
			r := &rels[i]
			if r.off < seg.start || r.off >= seg.end {
				continue
			}
			pc := seg.base + int((r.off-seg.start)/8)
			if r.off%8 != 0 {
				return fmt.Errorf("bpf elf: relocation at %s+%d is not on an instruction", seg.sec.Name, r.off)
			}
			in := &o.insns[pc]
			switch r.typ {
			case rBPF64_32:
				if in.op != bpfClsJMP|bpfJmpCALL || in.src != bpfPseudoCallSrc {
					return fmt.Errorf("bpf elf: R_BPF_64_32 at %s+%d on no bpf-to-bpf call", seg.sec.Name, r.off)
				}
				if int(r.sym.Section) >= len(f.Sections) || f.Sections[r.sym.Section] != text {
					return fmt.Errorf("bpf elf: call relocation against %q outside .text", r.sym.Name)
				}
				target := int64(r.sym.Value)/8 + int64(in.imm) + 1 // libbpf: sym_off / 8 + imm + 1
				at, err := place(uint64(8 * target))
				if err != nil {
					return err
				}
				// place appends to o.insns, which may move: in is stale.
				o.insns[pc].imm = int32(at - pc - 1)
			case rBPF64_64:
				if in.op != bpfClsLD|bpfSizeDW|bpfModeIMM {
					return fmt.Errorf("bpf elf: R_BPF_64_64 at %s+%d on no lddw", seg.sec.Name, r.off)
				}
				if int(r.sym.Section) >= len(f.Sections) || f.Sections[r.sym.Section].Name != ".maps" {
					return fmt.Errorf("bpf elf: map relocation against %q outside .maps", r.sym.Name)
				}
				idx, ok := mapAt[r.sym.Value]
				if !ok {
					return fmt.Errorf("bpf elf: %q is no map", r.sym.Name)
				}
				in.src, in.imm = bpfPseudoMapFD, int32(idx)
			default:
				return fmt.Errorf("bpf elf: relocation type %d at %s+%d", r.typ, seg.sec.Name, r.off)
			}
		}
		// Calls within .text are pc-relative and carry no relocation.
		if seg.sec != text {
			continue
		}
		for pc := seg.base; pc < seg.base+int((seg.end-seg.start)/8); pc++ {
			in := &o.insns[pc]
			if in.op != bpfClsJMP|bpfJmpCALL || in.src != bpfPseudoCallSrc || relocated(rels, seg.start+uint64(8*(pc-seg.base))) {
				continue
			}
			orig := int64(seg.start)/8 + int64(pc-seg.base) + 1 + int64(in.imm)
			at, err := place(uint64(8 * orig))
			if err != nil {
				return err
			}
			// place appends to o.insns, which may move: in is stale.
			o.insns[pc].imm = int32(at - pc - 1)
		}
	}
	return nil
}

func relocated(rels []bpfReloc, off uint64) bool {
	for _, r := range rels {
		if r.off == off {
			return true
		}
	}
	return false
}

// checkExt checks the program's func_info and line_info as the kernel
// does (check_btf_func, check_btf_line): one func_info per subprogram,
// in order, at its first instruction, naming a FUNC; line_info in
// strictly increasing order with a row at every subprogram's start.
func (o *BPFObject) checkExt(ext *BTFExt) error {
	type at struct {
		sec  string
		base int
		from uint32 // section byte offset of base
		to   uint32
	}
	var ranges []at
	for i, fn := range o.Funcs {
		end := len(o.insns)
		if i+1 < len(o.Funcs) {
			end = o.Funcs[i+1].Start
		}
		ranges = append(ranges, at{fn.section, fn.Start, fn.offset, fn.offset + uint32(8*(end-fn.Start))})
	}
	var funcInfo []int
	var funcTypes []uint32
	var lines []BPFLine
	for _, r := range ranges {
		for _, fi := range ext.FuncInfo[r.sec] {
			if fi.InsnOff >= r.from && fi.InsnOff < r.to {
				funcInfo = append(funcInfo, r.base+int(fi.InsnOff-r.from)/8)
				funcTypes = append(funcTypes, fi.TypeID)
			}
		}
		for _, li := range ext.LineInfo[r.sec] {
			if li.InsnOff >= r.from && li.InsnOff < r.to {
				lines = append(lines, BPFLine{Insn: r.base + int(li.InsnOff-r.from)/8, File: li.File, Line: li.LineNum, Col: li.Col, raw: li.raw})
			}
		}
	}
	subprogs := bpfSubprogStarts(o.insns)
	if len(ext.FuncInfo) > 0 && !slices.Equal(funcInfo, subprogs) {
		return fmt.Errorf("bpf btf: func_info at instructions %v; the subprograms start at %v", funcInfo, subprogs)
	}
	o.funcTypes = funcTypes
	if len(ext.LineInfo) > 0 {
		for i, l := range lines {
			if i == 0 && l.Insn != 0 || i > 0 && l.Insn <= lines[i-1].Insn {
				return fmt.Errorf("bpf btf: line_info %d at instruction %d is out of order", i, l.Insn)
			}
		}
		for _, s := range subprogs {
			if !slices.ContainsFunc(lines, func(l BPFLine) bool { return l.Insn == s }) {
				return fmt.Errorf("bpf btf: no line_info at subprogram %d's start", s)
			}
		}
		o.Lines = lines
	}
	return nil
}

// bpfSubprogStarts are the subprogram starts: 0 and every bpf-to-bpf
// call's target, sorted.
func bpfSubprogStarts(insns []bpfInsn) []int {
	starts := []int{0}
	for pc := 0; pc < len(insns); pc++ {
		in := insns[pc]
		if in.op == bpfClsLD|bpfSizeDW|bpfModeIMM {
			pc++
			continue
		}
		if in.op == bpfClsJMP|bpfJmpCALL && in.src == bpfPseudoCallSrc {
			starts = append(starts, pc+1+int(in.imm))
		}
	}
	slices.Sort(starts)
	return slices.Compact(starts)
}

// env is what the static verifier needs to know about the program.
func (o *BPFObject) env() bpfEnv {
	return bpfEnv{maps: o.Maps, ctx: o.Context, gpl: bpfGPLCompatible(o.License)}
}

// bpfGPLCompatible is the kernel's license_is_gpl_compatible.
func bpfGPLCompatible(license string) bool {
	switch license {
	case "GPL", "GPL v2", "GPL and additional rights", "Dual BSD/GPL", "Dual MIT/GPL", "Dual MPL/GPL":
		return true
	}
	return false
}
