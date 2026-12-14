package link

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/hash"
)

// Options controls one link.
type Options struct {
	// Entry is the symbol the program starts at.
	Entry string
	// Exec selects a freestanding ET_EXEC image at Base: code first (the
	// entry object's code at Base, so a raw binary starts with it), then
	// constants, then data; the ELF and program headers are not loaded.
	// Otherwise the output is a static PIE (ET_DYN at 0) whose first
	// segment holds the headers, as PT_PHDR requires.
	Exec bool
	Base uint64
	// OSABI is e_ident[EI_OSABI] of the output.
	OSABI byte
	// BuildID is the GNU build ID of the output. HILANG executables use the
	// BLAKE2b-256 content address of the program's manifest (IMPLEMENTABLE-
	// SPEC §5.4); empty takes the digest of the image itself.
	BuildID []byte
}

// part is one input section's place in an output section.
type part struct {
	obj, sec int
	off      uint64
}

type outSection struct {
	name    string
	typ     uint32
	flags   uint64
	align   uint64
	entsize uint64
	parts   []part
	data    []byte
	size    uint64
	addr    uint64
	off     uint64
	index   int
	link    uint32
	info    uint32
}

func (s *outSection) alloc() bool { return s.flags&SHFAlloc != 0 }

// segment classes, in the order hosted images lay them out.
const (
	segR = iota
	segRX
	segRW
	segNone
)

func segmentOf(s *outSection) int {
	switch {
	case !s.alloc():
		return segNone
	case s.flags&SHFExec != 0:
		return segRX
	case s.flags&SHFWrite != 0:
		return segRW
	default:
		return segR
	}
}

// outputName maps an input section to the output section it joins.
func outputName(name string) string {
	switch {
	case name == ".text.vectors":
		return name
	case name == ".text" || strings.HasPrefix(name, ".text."):
		return ".text"
	case name == ".rodata" || strings.HasPrefix(name, ".rodata."):
		return ".rodata"
	case name == ".data" || strings.HasPrefix(name, ".data."):
		return ".data"
	case name == ".bss" || strings.HasPrefix(name, ".bss."):
		return ".bss"
	}
	return name
}

// linker-defined symbols, set when an input refers to them.
var reservedSymbols = []string{"__executable_start", "__data_load", "__data_start", "__data_end", "__bss_start", "__bss_end", "_end"}

type resolved struct {
	obj, sym int // defining object and symbol; obj < 0: linker-defined
	addr     uint64
}

type linker struct {
	opt      Options
	objs     []*Object
	machine  uint16
	flags    uint32
	sections []*outSection
	byName   map[string]*outSection
	place    []map[int]*outSection // per object: input section → output section
	partOff  []map[int]uint64      // per object: input section → offset in output section
	globals  map[string]resolved
	reserved map[string]uint64
	pageSize uint64
}

// Link links objs into an executable.
func Link(objs []*Object, opt Options) ([]byte, error) {
	if len(objs) == 0 {
		return nil, fmt.Errorf("link: no input objects")
	}
	l := &linker{opt: opt, objs: objs, machine: objs[0].Machine, flags: objs[0].Flags,
		byName: map[string]*outSection{}, globals: map[string]resolved{}, reserved: map[string]uint64{}, pageSize: 0x1000}
	if l.machine == EMAArch64 && !opt.Exec {
		// Linux on AArch64 may run with 64 KiB pages; a freestanding image
		// keeps 4 KiB granules so its raw form stays compact.
		l.pageSize = 0x10000
	}
	for _, o := range objs {
		if o.Machine != l.machine {
			return nil, fmt.Errorf("link: %s is for machine %d, %s for %d", o.Name, o.Machine, objs[0].Name, l.machine)
		}
	}
	if err := l.collect(); err != nil {
		return nil, err
	}
	if err := l.resolve(); err != nil {
		return nil, err
	}
	return l.emit()
}

// collect assigns every input section to its output section.
func (l *linker) collect() error {
	l.place = make([]map[int]*outSection, len(l.objs))
	l.partOff = make([]map[int]uint64, len(l.objs))
	for oi, o := range l.objs {
		l.place[oi] = map[int]*outSection{}
		l.partOff[oi] = map[int]uint64{}
		for si, s := range o.Sections {
			switch s.Name {
			case ".note.gnu.build-id", ".comment", ".note.GNU-stack":
				continue // the linker writes its own
			}
			if s.Type == SHTNote && s.Name == ".note.gnu.property" {
				continue // merged by gnuProperty
			}
			name := outputName(s.Name)
			out := l.byName[name]
			if out == nil {
				out = &outSection{name: name, typ: s.Type, flags: s.Flags &^ SHFInfoLink, entsize: s.EntSize, align: 1}
				l.byName[name] = out
				l.sections = append(l.sections, out)
			}
			if out.typ == SHTNoBits && s.Type != SHTNoBits {
				out.typ = s.Type
			}
			out.flags |= s.Flags &^ SHFInfoLink
			out.align = max(out.align, s.Align)
			out.size = alignUp(out.size, s.Align)
			out.parts = append(out.parts, part{obj: oi, sec: si, off: out.size})
			l.place[oi][si] = out
			l.partOff[oi][si] = out.size
			out.size += s.size()
		}
	}
	return nil
}

// resolve binds every global symbol to its one definition.
func (l *linker) resolve() error {
	for oi, o := range l.objs {
		for si, s := range o.Symbols {
			if !s.Global || s.Section == Undef {
				continue
			}
			if prev, dup := l.globals[s.Name]; dup {
				return fmt.Errorf("link: duplicate symbol %q in %s and %s", s.Name, l.objs[prev.obj].Name, o.Name)
			}
			l.globals[s.Name] = resolved{obj: oi, sym: si}
		}
	}
	var missing []string
	for _, o := range l.objs {
		for _, s := range o.Symbols {
			if s.Section != Undef || s.Name == "" {
				continue
			}
			if _, ok := l.globals[s.Name]; ok {
				continue
			}
			isReserved := false
			for _, r := range reservedSymbols {
				isReserved = isReserved || r == s.Name
			}
			if isReserved {
				l.reserved[s.Name] = 0
				continue
			}
			missing = append(missing, fmt.Sprintf("%q (referenced by %s)", s.Name, o.Name))
		}
	}
	if len(missing) != 0 {
		sort.Strings(missing)
		return fmt.Errorf("link: undefined symbols: %s", strings.Join(missing, ", "))
	}
	if _, ok := l.globals[l.opt.Entry]; !ok {
		return fmt.Errorf("link: entry symbol %q is not defined", l.opt.Entry)
	}
	return nil
}

// symbolAddr is the address of symbol si of object oi.
func (l *linker) symbolAddr(oi, si int) (uint64, error) {
	s := l.objs[oi].Symbols[si]
	switch {
	case s.Section == Abs:
		return s.Value, nil
	case s.Section == Undef:
		if r, ok := l.globals[s.Name]; ok {
			return l.symbolAddr(r.obj, r.sym)
		}
		if v, ok := l.reserved[s.Name]; ok {
			return v, nil
		}
		return 0, fmt.Errorf("link: %s: undefined symbol %q", l.objs[oi].Name, s.Name)
	}
	out := l.place[oi][s.Section]
	if out == nil {
		return 0, fmt.Errorf("link: %s: symbol %q is in a discarded section", l.objs[oi].Name, s.Name)
	}
	return out.addr + l.partOff[oi][s.Section] + s.Value, nil
}

// emit lays the image out, applies the relocations and serializes it.
func (l *linker) emit() ([]byte, error) {
	// Synthesized sections.
	if prop := l.gnuProperty(); prop != nil {
		s := &outSection{name: ".note.gnu.property", typ: SHTNote, flags: SHFAlloc, align: 8, data: prop, size: uint64(len(prop))}
		l.sections = append([]*outSection{s}, l.sections...)
		l.byName[s.name] = s
	}
	frame := l.byName[".eh_frame"]
	if frame != nil {
		frame.size += 4 // the terminator after every object's records
	}
	var hdr *outSection
	if frame != nil && frame.alloc() {
		fdes, err := l.countFDEs()
		if err != nil {
			return nil, err
		}
		hdr = &outSection{name: ".eh_frame_hdr", typ: SHTProgBits, flags: SHFAlloc, align: 4, size: 12 + 8*uint64(fdes)}
		l.sections = append(l.sections, hdr)
		l.byName[hdr.name] = hdr
	}
	idSize := uint64(len(hash.Hash{}))
	if len(l.opt.BuildID) != 0 {
		idSize = uint64(len(l.opt.BuildID))
	}
	buildID := &outSection{name: ".note.gnu.build-id", typ: SHTNote, align: 4, size: 16 + alignUp(idSize, 4)}
	comment := &outSection{name: ".comment", typ: SHTProgBits, flags: SHFMerge | SHFStrings, entsize: 1, align: 1,
		data: []byte("HILANG link\x00")}
	comment.size = uint64(len(comment.data))
	l.sections = append(l.sections, buildID, comment)

	// Order: by segment class (hosted R, RX, RW; freestanding RX, R, RW),
	// then the fixed order within each, then first appearance.
	rank := func(s *outSection) int {
		seg := segmentOf(s)
		if l.opt.Exec {
			seg = [...]int{segR: 1, segRX: 0, segRW: 2, segNone: 3}[seg]
		}
		within := map[string]int{".note.gnu.property": 0, ".text": 0, ".text.vectors": 1, ".rodata": 1,
			".eh_frame_hdr": 2, ".eh_frame": 3, ".data": 0, ".note.gnu.build-id": 0, ".comment": 2}
		w, ok := within[s.name]
		if !ok {
			w = 5
		}
		if s.typ == SHTNoBits {
			w = 9 // .bss last: no file bytes after it in the segment
		}
		if s.name == ".note.hilang.manifest" {
			w = 1
		}
		return seg*16 + w
	}
	sort.SliceStable(l.sections, func(i, j int) bool { return rank(l.sections[i]) < rank(l.sections[j]) })

	// Program headers: PT_PHDR (hosted), one PT_LOAD per present segment
	// class, PT_GNU_EH_FRAME, PT_GNU_STACK, PT_NOTE + PT_GNU_PROPERTY.
	present := [3]bool{}
	for _, s := range l.sections {
		if seg := segmentOf(s); seg != segNone {
			present[seg] = true
		}
	}
	if !l.opt.Exec {
		present[segR] = true // the headers
	}
	phnum := 1 // GNU_STACK
	if !l.opt.Exec {
		phnum++
	}
	for _, p := range present {
		if p {
			phnum++
		}
	}
	if hdr != nil {
		phnum++
	}
	if l.byName[".note.gnu.property"] != nil {
		phnum += 2
	}
	headerEnd := uint64(ehdrSize + phnum*phdrSize)

	// Addresses and file offsets. A segment starts on a fresh page at the
	// same offset within the page as its file offset, so the file needs no
	// padding between segments and no page is mapped with two
	// permissions' contents beyond the boundary page.
	type seg struct {
		kind          int
		off, addr     uint64
		filesz, memsz uint64
	}
	var segs []*seg
	var cur *seg
	off, addr := headerEnd, headerEnd
	if l.opt.Exec {
		off, addr = alignUp(headerEnd, l.pageSize), l.opt.Base
	} else {
		cur = &seg{kind: segR}
		segs = append(segs, cur)
	}
	for _, s := range l.sections {
		kind := segmentOf(s)
		if kind == segNone {
			continue
		}
		off = alignUp(off, s.align)
		if cur == nil || cur.kind != kind {
			if cur != nil {
				addr = alignUp(addr, l.pageSize) + off%l.pageSize
			}
			cur = &seg{kind: kind, off: off, addr: addr}
			segs = append(segs, cur)
		}
		addr = alignUp(addr, s.align)
		s.off, s.addr = off, addr
		addr += s.size
		if s.typ != SHTNoBits {
			off += s.size
			cur.filesz = off - cur.off
		}
		cur.memsz = addr - cur.addr
	}
	// Linker-defined symbols.
	dataStart, dataEnd := addr, addr
	if d := l.byName[".data"]; d != nil {
		dataStart, dataEnd = d.addr, d.addr+d.size
	}
	bssStart, bssEnd := addr, addr
	if b := l.byName[".bss"]; b != nil {
		bssStart, bssEnd = b.addr, b.addr+b.size
		if l.byName[".data"] == nil {
			dataStart, dataEnd = bssStart, bssStart
		}
	}
	for name := range l.reserved {
		switch name {
		case "__executable_start":
			l.reserved[name] = segs[0].addr
		case "__data_load", "__data_start":
			l.reserved[name] = dataStart
		case "__data_end":
			l.reserved[name] = dataEnd
		case "__bss_start":
			l.reserved[name] = bssStart
		case "__bss_end", "_end":
			l.reserved[name] = bssEnd
		}
	}

	// Content of merged sections.
	for _, s := range l.sections {
		if s.typ == SHTNoBits || s.data != nil || len(s.parts) == 0 {
			continue
		}
		s.data = make([]byte, s.size)
		for _, p := range s.parts {
			copy(s.data[p.off:], l.objs[p.obj].Sections[p.sec].Data)
		}
	}
	for _, s := range l.sections {
		for _, p := range s.parts {
			in := l.objs[p.obj].Sections[p.sec]
			for _, r := range in.Relocs {
				if err := l.relocate(s, p, in, r); err != nil {
					return nil, err
				}
			}
		}
	}
	if hdr != nil {
		data, err := ehFrameHdr(frame, hdr.addr)
		if err != nil {
			return nil, err
		}
		hdr.data = data
	}

	// Symbol table, string tables, non-allocated sections.
	symSect := &outSection{name: ".symtab", typ: SHTSymTab, align: 8, entsize: symSize}
	strSect := &outSection{name: ".strtab", typ: SHTStrTab, align: 1}
	shstr := newStringTable()
	shSect := &outSection{name: ".shstrtab", typ: SHTStrTab, align: 1}
	l.sections = append(l.sections, symSect, strSect, shSect)
	for i, s := range l.sections {
		s.index = i + 1
	}
	symtab, strtab, locals := l.symbolTable()
	symSect.data, symSect.size, symSect.info = symtab, uint64(len(symtab)), uint32(locals)
	strSect.data, strSect.size = strtab, uint64(len(strtab))
	symSect.link = uint32(strSect.index)
	names := make([]uint32, len(l.sections))
	for i, s := range l.sections {
		names[i] = shstr.add(s.name)
	}
	shSect.data, shSect.size = shstr.data, uint64(len(shstr.data))
	for _, s := range l.sections {
		if s.alloc() {
			continue
		}
		off = alignUp(off, s.align)
		s.off = off
		off += s.size
	}
	shoff := alignUp(off, 8)
	out := make([]byte, shoff+uint64(len(l.sections)+1)*shdrSize)

	entry, err := l.symbolAddr(l.globals[l.opt.Entry].obj, l.globals[l.opt.Entry].sym)
	if err != nil {
		return nil, err
	}
	etype := uint16(etDYN)
	if l.opt.Exec {
		etype = etEXEC
	}
	putEhdr(out, l.opt.OSABI, etype, l.machine, entry, ehdrSize, shoff, l.flags, phnum, len(l.sections)+1, shSect.index)

	ph := out[ehdrSize:]
	put := func(typ, flags uint32, off, addr, filesz, memsz, align uint64) {
		le.PutUint32(ph[0:], typ)
		le.PutUint32(ph[4:], flags)
		le.PutUint64(ph[8:], off)
		le.PutUint64(ph[16:], addr)
		le.PutUint64(ph[24:], addr)
		le.PutUint64(ph[32:], filesz)
		le.PutUint64(ph[40:], memsz)
		le.PutUint64(ph[48:], align)
		ph = ph[phdrSize:]
	}
	if !l.opt.Exec {
		put(ptPhdr, 4, ehdrSize, ehdrSize, uint64(phnum*phdrSize), uint64(phnum*phdrSize), 8)
	}
	for _, sg := range segs {
		flags := [...]uint32{segR: 4, segRX: 5, segRW: 6}[sg.kind]
		put(ptLoad, flags, sg.off, sg.addr, sg.filesz, sg.memsz, l.pageSize)
	}
	if hdr != nil {
		put(ptGNUEHFrame, 4, hdr.off, hdr.addr, hdr.size, hdr.size, 4)
	}
	put(ptGNUStack, 6, 0, 0, 0, 0, 16)
	if p := l.byName[".note.gnu.property"]; p != nil {
		put(ptNote, 4, p.off, p.addr, p.size, p.size, 8)
		put(ptGNUProp, 4, p.off, p.addr, p.size, p.size, 8)
	}

	for i, s := range l.sections {
		if s.typ != SHTNoBits && s != buildID {
			copy(out[s.off:], s.data)
		}
		putShdr(out[shoff+uint64(i+1)*shdrSize:], names[i], s.typ, s.flags, s.addr, s.off, s.size, s.link, s.info, s.align, s.entsize)
	}
	// Without a given ID, the build ID is the digest of the image with the
	// ID still zero, so identical inputs give identical IDs.
	note := out[buildID.off:]
	le.PutUint32(note[0:], 4)
	le.PutUint32(note[4:], uint32(idSize))
	le.PutUint32(note[8:], 3) // NT_GNU_BUILD_ID
	copy(note[12:], "GNU\x00")
	if len(l.opt.BuildID) != 0 {
		copy(note[16:], l.opt.BuildID)
	} else {
		id := hash.Bytes(out)
		copy(note[16:], id[:])
	}
	return out, nil
}

// relocate applies r of input section in (placed as p in output section s).
func (l *linker) relocate(s *outSection, p part, in *Section, r Reloc) error {
	if s.typ == SHTNoBits {
		return fmt.Errorf("link: %s: relocation in %s, which has no contents", l.objs[p.obj].Name, in.Name)
	}
	S, err := l.symbolAddr(p.obj, r.Symbol)
	if err != nil {
		return err
	}
	at := p.off + r.Offset
	P := s.addr + at
	if r.Offset+4 > uint64(len(in.Data)) {
		return fmt.Errorf("link: %s: %s: relocation at %#x outside the section", l.objs[p.obj].Name, in.Name, r.Offset)
	}
	ctx := relocContext{data: s.data, at: at, S: S, A: r.Addend, P: P}
	if l.machine == EMRISCV && r.Type == rvPCRelLo12I {
		// The symbol is the auipc's label; its HI20 relocation holds the
		// PC-relative value whose low 12 bits this one supplies.
		hi, ok := l.pcrelHi(p, in, S-(s.addr+p.off))
		if !ok {
			return fmt.Errorf("link: %s: %s: PCREL_LO12_I at %#x has no PCREL_HI20 at its label", l.objs[p.obj].Name, in.Name, r.Offset)
		}
		ctx.hiValue = hi
	}
	if err := applyReloc(l.machine, r.Type, &ctx); err != nil {
		return fmt.Errorf("link: %s: %s+%#x: %w", l.objs[p.obj].Name, in.Name, r.Offset, err)
	}
	return nil
}

// pcrelHi is the value S+A-P of the PCREL_HI20 relocation at offset at of
// input section in.
func (l *linker) pcrelHi(p part, in *Section, at uint64) (int64, bool) {
	for _, r := range in.Relocs {
		if r.Offset != at || (r.Type != rvPCRelHi20) {
			continue
		}
		S, err := l.symbolAddr(p.obj, r.Symbol)
		if err != nil {
			return 0, false
		}
		P := l.place[p.obj][p.sec].addr + p.off + at
		return int64(S) + r.Addend - int64(P), true
	}
	return 0, false
}

// symbolTable lists the output's symbols: each object's named local
// symbols, then the globals, with their final addresses.
func (l *linker) symbolTable() ([]byte, []byte, int) {
	strtab := newStringTable()
	type entry struct {
		name      string
		info      byte
		shndx     uint16
		value, sz uint64
	}
	var locals, globals []entry
	add := func(oi, si int, s Symbol) {
		out := l.place[oi][s.Section]
		if s.Section < 0 || out == nil {
			return
		}
		v, err := l.symbolAddr(oi, si)
		if err != nil {
			return
		}
		e := entry{name: s.Name, info: s.Type, shndx: uint16(out.index), value: v, sz: s.Size}
		if s.Global {
			e.info |= stbGlobal << 4
			globals = append(globals, e)
		} else {
			locals = append(locals, e)
		}
	}
	for oi, o := range l.objs {
		for si, s := range o.Symbols {
			if s.Name == "" || s.Type == STTSection || s.Type == STTFile {
				continue
			}
			add(oi, si, s)
		}
	}
	all := append(locals, globals...)
	blob := make([]byte, symSize*(len(all)+1))
	for i, e := range all {
		putSym(blob[(i+1)*symSize:], strtab.add(e.name), e.info, 0, e.shndx, e.value, e.sz)
	}
	return blob, strtab.data, len(locals) + 1
}

// gnuProperty merges the inputs' .note.gnu.property notes (x86-64 only):
// GNU_PROPERTY_X86_FEATURE_1_AND is the AND over every object (an object
// without it contributes 0), GNU_PROPERTY_X86_ISA_1_NEEDED the OR.
func (l *linker) gnuProperty() []byte {
	if l.machine != EMX86_64 {
		return nil
	}
	const featureAnd, isaNeeded = 0xc0000002, 0xc0008002
	and, or := ^uint32(0), uint32(0)
	any := false
	for _, o := range l.objs {
		i := o.Section(".note.gnu.property")
		if i < 0 {
			and = 0
			continue
		}
		any = true
		props := parseProperties(o.Sections[i].Data)
		if v, ok := props[featureAnd]; ok {
			and &= v
		} else {
			and = 0
		}
		or |= props[isaNeeded]
	}
	if !any || and == 0 && or == 0 {
		return nil
	}
	var desc []byte
	if and != 0 {
		desc = le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(desc, featureAnd), 4), and), 0)
	}
	if or != 0 {
		desc = le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(desc, isaNeeded), 4), or), 0)
	}
	note := le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, 4), uint32(len(desc))), 5) // NT_GNU_PROPERTY_TYPE_0
	note = append(note, "GNU\x00"...)
	return append(note, desc...)
}

// parseProperties reads the 4-byte properties of a GNU property note.
func parseProperties(note []byte) map[uint32]uint32 {
	props := map[uint32]uint32{}
	for len(note) >= 16 {
		namesz, descsz := le.Uint32(note), le.Uint32(note[4:])
		desc := note[12+alignUp(uint64(namesz), 4):]
		if uint64(len(desc)) < uint64(descsz) {
			return props
		}
		for d := desc[:descsz]; len(d) >= 8; {
			typ, size := le.Uint32(d), le.Uint32(d[4:])
			if size == 4 && len(d) >= 12 {
				props[typ] = le.Uint32(d[8:])
			}
			d = d[min(uint64(len(d)), 8+alignUp(uint64(size), 8)):]
		}
		note = desc[alignUp(uint64(descsz), 4):]
	}
	return props
}
