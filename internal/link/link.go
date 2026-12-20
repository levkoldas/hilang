package link

import (
	"fmt"
	"sort"
	"strconv"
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
	// Otherwise the output is a static executable whose first segment
	// holds the headers, as PT_PHDR requires: a static PIE (ET_DYN at 0)
	// unless an input needs an address fixed at link time (see fixed).
	Exec bool
	Base uint64
	// OSABI is e_ident[EI_OSABI] of the output.
	OSABI byte
	// BuildID is the GNU build ID of the output. HILANG executables use the
	// BLAKE2b-256 content address of the program's manifest (IMPLEMENTABLE-
	// SPEC §5.4); empty takes the digest of the image itself.
	BuildID []byte
	// Archives are static libraries (.a): a member joins the link when it
	// defines a symbol the objects leave undefined (selectMembers).
	Archives []*Archive
}

// hostedBase is where a hosted executable whose inputs need link-time
// addresses is placed (the conventional ET_EXEC base of each ABI).
func hostedBase(machine uint16) uint64 {
	if machine == EMRISCV {
		return 0x10000
	}
	return 0x400000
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
// RISC-V's small-data sections join the ordinary ones: the startup code
// sets no global pointer, and nothing is relaxed against one.
func outputName(name string) string {
	prefixed := func(base string) bool { return name == base || strings.HasPrefix(name, base+".") }
	switch {
	case name == ".text.vectors":
		return name
	case prefixed(".text"):
		return ".text"
	case prefixed(".rodata"), prefixed(".srodata"):
		return ".rodata"
	case prefixed(".data.rel.ro"):
		return ".data.rel.ro"
	case prefixed(".data"), prefixed(".sdata"):
		return ".data"
	case prefixed(".bss"), prefixed(".sbss"):
		return ".bss"
	case prefixed(".tdata"):
		return ".tdata"
	case prefixed(".tbss"):
		return ".tbss"
	case prefixed(".init_array"):
		return ".init_array"
	case prefixed(".fini_array"):
		return ".fini_array"
	case prefixed(".preinit_array"):
		return ".preinit_array"
	}
	return name
}

// initPriority orders the parts of .init_array and .fini_array: the
// sections of numbered priorities (.init_array.00101) by number, then
// the unnumbered ones, as GNU ld's SORT_BY_INIT_PRIORITY.
func initPriority(name string) int {
	if i := strings.LastIndexByte(name, '.'); i > 0 {
		if n, err := strconv.Atoi(name[i+1:]); err == nil {
			return n
		}
	}
	return 1 << 16
}

// reservedSymbols are the symbols the linker defines when an input
// refers to them: segment and section bounds, the constructor arrays
// (__init_array_start …), and for the foreign-code startup object
// (internal/codegen crt.go) the thread-local storage of the main thread:
// the initialization image [__hi_tls_image, __hi_tls_image_end), the
// static block it is copied to (__hi_tls_block) and the thread pointer
// (__hi_tls_tp) in the zero-filled area [__hi_tls_area, __hi_tls_area_end)
// the linker reserves for it (tlsAreaSize), whose layout a spawned
// thread's area copies.
// _GLOBAL_OFFSET_TABLE_ is the GOT (the image's start without one),
// which compilers name in objects that use thread-local storage.
var reservedSymbols = []string{"__executable_start", "__ehdr_start", "__data_load", "__data_start", "__data_end",
	"__bss_start", "__bss_end", "_end", "_GLOBAL_OFFSET_TABLE_",
	"__preinit_array_start", "__preinit_array_end", "__init_array_start", "__init_array_end",
	"__fini_array_start", "__fini_array_end",
	"__hi_tls_image", "__hi_tls_image_end", "__hi_tls_block", "__hi_tls_tp", "__hi_tls_area", "__hi_tls_area_end"}

func isReserved(name string) bool {
	for _, r := range reservedSymbols {
		if r == name {
			return true
		}
	}
	return false
}

type resolved struct {
	obj, sym int // defining object and symbol
	weak     bool
}

// relocKey names relocation idx of section sec of object obj.
type relocKey struct{ obj, sec, idx int }

// gotKind is what a GOT entry holds: a symbol's address, or its offset
// from the thread pointer (TLS initial-exec).
type gotKind uint8

const (
	gotAddr gotKind = iota
	gotTPOff
)

// gotKey is one GOT entry: a symbol's definition (obj ≥ 0), or for a
// linker-defined or undefined weak symbol its name (obj −1).
type gotKey struct {
	obj, sym int
	name     string
	kind     gotKind
}

type linker struct {
	opt     Options
	objs    []*Object
	machine uint16
	flags   uint32
	// sections in output order; byName finds them.
	sections []*outSection
	byName   map[string]*outSection
	place    []map[int]*outSection // per object: input section → output section
	partOff  []map[int]uint64      // per object: input section → offset in output section
	// discarded are, per object, the sections of COMDAT groups another
	// object already provides.
	discarded []map[int]bool
	globals   map[string]resolved
	reserved  map[string]uint64
	pageSize  uint64
	// fixed: a hosted image needs addresses fixed at link time (plan), so
	// it is an ET_EXEC at base instead of a static PIE.
	fixed bool
	base  uint64
	// GOT entries (plan): the slot of every relocation that keeps its
	// GOT indirection, and the relocations rewritten to address their
	// symbol directly (relaxed).
	got      *outSection
	gotIndex map[gotKey]int
	gotKeys  []gotKey
	slotOf   map[relocKey]int
	relaxed  map[relocKey]bool
	// tls is the thread-local storage image: its address, sizes and
	// alignment (layoutTLS).
	tls tlsImage
}

// Link links objs (and the archive members they need) into an
// executable.
func Link(objs []*Object, opt Options) ([]byte, error) {
	if len(objs) == 0 {
		return nil, fmt.Errorf("link: no input objects")
	}
	objs = selectMembers(objs, opt.Archives)
	l := &linker{opt: opt, objs: objs, machine: objs[0].Machine, flags: objs[0].Flags,
		byName: map[string]*outSection{}, globals: map[string]resolved{}, reserved: map[string]uint64{}, pageSize: 0x1000,
		gotIndex: map[gotKey]int{}, slotOf: map[relocKey]int{}, relaxed: map[relocKey]bool{}}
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
	if err := l.plan(); err != nil {
		return nil, err
	}
	switch {
	case opt.Exec:
		l.base = opt.Base
	case l.fixed:
		l.base = hostedBase(l.machine)
	}
	return l.emit()
}

// collect assigns every input section to its output section, keeping one
// copy of each COMDAT group.
func (l *linker) collect() error {
	l.place = make([]map[int]*outSection, len(l.objs))
	l.partOff = make([]map[int]uint64, len(l.objs))
	l.discarded = make([]map[int]bool, len(l.objs))
	kept := map[string]int{} // COMDAT signature → the object providing it
	type pending struct {
		obj, sec, prio int
	}
	inputs := map[*outSection][]pending{}
	for oi, o := range l.objs {
		l.place[oi] = map[int]*outSection{}
		l.partOff[oi] = map[int]uint64{}
		l.discarded[oi] = map[int]bool{}
		for si, sig := range o.Groups {
			if owner, ok := kept[sig]; ok && owner != oi {
				l.discarded[oi][si] = true
			} else {
				kept[sig] = oi
			}
		}
		for si, s := range o.Sections {
			switch s.Name {
			case ".note.gnu.build-id", ".comment", ".note.GNU-stack":
				continue // the linker writes its own
			}
			if s.Type == SHTNote && s.Name == ".note.gnu.property" {
				continue // merged by gnuProperty
			}
			if l.discarded[oi][si] {
				continue
			}
			if (strings.HasPrefix(s.Name, ".ctors") || strings.HasPrefix(s.Name, ".dtors")) && s.size() != 0 {
				return fmt.Errorf("link: %s: %s holds legacy constructors; compile it for .init_array (any GCC or Clang of the last decade does)", o.Name, s.Name)
			}
			name := outputName(s.Name)
			out := l.byName[name]
			flags := s.Flags &^ SHFInfoLink
			if out == nil {
				out = &outSection{name: name, typ: s.Type, flags: flags, entsize: s.EntSize, align: 1}
				l.byName[name] = out
				l.sections = append(l.sections, out)
			} else if out.flags&(SHFMerge|SHFStrings) != flags&(SHFMerge|SHFStrings) || out.entsize != s.EntSize {
				// Merged contents of different kinds are plain bytes.
				out.flags &^= SHFMerge | SHFStrings
				out.entsize = 0
				flags &^= SHFMerge | SHFStrings
			}
			if out.typ == SHTNoBits && s.Type != SHTNoBits {
				out.typ = s.Type
			}
			out.flags |= flags
			out.align = max(out.align, s.Align)
			inputs[out] = append(inputs[out], pending{obj: oi, sec: si, prio: initPriority(s.Name)})
		}
	}
	for _, out := range l.sections {
		parts := inputs[out]
		switch out.name {
		case ".init_array", ".fini_array", ".preinit_array":
			sort.SliceStable(parts, func(i, j int) bool { return parts[i].prio < parts[j].prio })
		}
		for _, p := range parts {
			s := l.objs[p.obj].Sections[p.sec]
			out.size = alignUp(out.size, s.Align)
			out.parts = append(out.parts, part{obj: p.obj, sec: p.sec, off: out.size})
			l.place[p.obj][p.sec] = out
			l.partOff[p.obj][p.sec] = out.size
			out.size += s.size()
		}
	}
	return nil
}

// live reports whether symbol s of object oi is a definition the link
// keeps: not undefined and not in a discarded COMDAT section.
func (l *linker) live(oi int, s Symbol) bool {
	return s.Section != Undef && (s.Section < 0 || !l.discarded[oi][s.Section])
}

// resolve binds every global symbol to its one definition: a strong
// definition takes precedence over weak ones (the first weak one is kept
// when there is no strong one), two strong ones are an error.
func (l *linker) resolve() error {
	for oi, o := range l.objs {
		for si, s := range o.Symbols {
			if !s.Global || s.Name == "" || !l.live(oi, s) {
				continue
			}
			prev, dup := l.globals[s.Name]
			switch {
			case !dup || prev.weak && !s.Weak:
				l.globals[s.Name] = resolved{obj: oi, sym: si, weak: s.Weak}
			case !prev.weak && !s.Weak:
				return fmt.Errorf("link: duplicate symbol %q in %s and %s", s.Name, l.objs[prev.obj].Name, o.Name)
			}
		}
	}
	var missing []string
	for oi, o := range l.objs {
		for _, s := range o.Symbols {
			if l.live(oi, s) || s.Name == "" {
				continue
			}
			if _, ok := l.globals[s.Name]; ok {
				continue
			}
			if isReserved(s.Name) {
				l.reserved[s.Name] = 0
				continue
			}
			if s.Weak {
				continue // an undefined weak reference is 0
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

// definition is the canonical definition symbol si of object oi refers
// to: a defining (object, symbol), or for a linker-defined symbol or an
// undefined weak reference its name (object −1).
func (l *linker) definition(oi, si int) gotKey {
	s := l.objs[oi].Symbols[si]
	if s.Global && s.Name != "" {
		// A weak or common definition may have yielded to another.
		if r, ok := l.globals[s.Name]; ok {
			return gotKey{obj: r.obj, sym: r.sym}
		}
	}
	if l.live(oi, s) {
		return gotKey{obj: oi, sym: si}
	}
	return gotKey{obj: -1, sym: -1, name: s.Name}
}

// absolute reports whether a definition's value is the same wherever the
// image is loaded: an absolute symbol or an undefined weak reference (0).
func (l *linker) absolute(d gotKey) bool {
	if d.obj < 0 {
		return !isReserved(d.name)
	}
	return l.objs[d.obj].Symbols[d.sym].Section == Abs
}

// symbolAddr is the address of symbol si of object oi.
func (l *linker) symbolAddr(oi, si int) (uint64, error) {
	d := l.definition(oi, si)
	if d.obj < 0 {
		if v, ok := l.reserved[d.name]; ok {
			return v, nil
		}
		return 0, nil // undefined weak
	}
	s := l.objs[d.obj].Symbols[d.sym]
	if s.Section == Abs {
		return s.Value, nil
	}
	out := l.place[d.obj][s.Section]
	if out == nil {
		return 0, fmt.Errorf("link: %s: symbol %q is in a discarded section", l.objs[d.obj].Name, s.Name)
	}
	return out.addr + l.partOff[d.obj][s.Section] + s.Value, nil
}

// plan decides, before layout, every relocation that does not simply
// write a value: a GOT reference is rewritten to address its symbol
// directly where the instruction allows it (x86-64 GOTPCRELX, AArch64
// ADR_GOT_PAGE/LD64_GOT_LO12_NC, RISC-V GOT_HI20 with its LO12), else it
// gets a GOT entry; a TLS initial-exec access becomes local-exec (the
// executable's TLS offsets are link-time constants) or reads its offset
// from a GOT entry. A hosted image is a static PIE unless an allocated
// section holds an absolute address of a symbol that moves with the
// image, or a GOT entry does: then it is an ET_EXEC with every address
// fixed at link time (hostedBase).
func (l *linker) plan() error {
	slot := func(key relocKey, d gotKey, kind gotKind) {
		d.kind = kind
		i, ok := l.gotIndex[d]
		if !ok {
			i = len(l.gotKeys)
			l.gotIndex[d] = i
			l.gotKeys = append(l.gotKeys, d)
		}
		l.slotOf[key] = i
	}
	for oi, o := range l.objs {
		for si, sec := range o.Sections {
			if l.place[oi][si] == nil {
				continue
			}
			alloc := sec.Flags&SHFAlloc != 0
			for ri, r := range sec.Relocs {
				if r.Symbol < 0 {
					continue
				}
				key := relocKey{oi, si, ri}
				d := l.definition(oi, r.Symbol)
				switch class := relocClassOf(l.machine, r.Type); class {
				case relocGOT:
					if !l.absolute(d) && relaxGOT(l.machine, r.Type, sec.Data, r.Offset) {
						l.relaxed[key] = true
					} else {
						slot(key, d, gotAddr)
					}
				case relocGOTTP:
					if relaxIE(l.machine, r.Type, sec.Data, r.Offset) {
						l.relaxed[key] = true
					} else {
						slot(key, d, gotTPOff)
					}
				case relocAbsolute:
					if alloc && !l.absolute(d) {
						l.fixed = true
					}
				case relocDynamicTLS:
					return fmt.Errorf("link: %s: %s: relocation type %d is a general- or local-dynamic TLS access, which only a dynamic loader resolves: compile with -ftls-model=initial-exec (or without -fPIC)",
						o.Name, sec.Name, r.Type)
				}
			}
		}
	}
	for _, k := range l.gotKeys {
		if k.kind == gotAddr && !l.absolute(k) {
			l.fixed = true
		}
	}
	return nil
}

// tlsImage is the thread-local storage of the program: the
// initialization image .tdata and the zero-filled .tbss after it.
type tlsImage struct {
	start, filesz, memsz, align uint64
	present                     bool
}

// sizeTLS measures the TLS image before layout: .tdata, then .tbss at
// its alignment, the whole aligned as strictly as either part.
func (l *linker) sizeTLS() {
	data, bss := l.byName[".tdata"], l.byName[".tbss"]
	if data == nil && bss == nil {
		return
	}
	t := tlsImage{present: true, align: 1}
	if data != nil {
		t.filesz, t.align = data.size, data.align
	}
	t.memsz = t.filesz
	if bss != nil {
		t.align = max(t.align, bss.align)
		t.memsz = alignUp(t.filesz, bss.align) + bss.size
	}
	if data != nil {
		data.align = t.align
	} else {
		bss.align = t.align
	}
	l.tls = t
}

// placeTLS records the image's address after layout; .tdata and .tbss
// are adjacent (emit's order), so the image is one range.
func (l *linker) placeTLS() error {
	data, bss := l.byName[".tdata"], l.byName[".tbss"]
	switch {
	case data != nil:
		l.tls.start = data.addr
	case bss != nil:
		l.tls.start = bss.addr
	default:
		return nil
	}
	if bss != nil && bss.addr+bss.size != l.tls.start+l.tls.memsz {
		return fmt.Errorf("link: .tbss is not laid out after .tdata")
	}
	return nil
}

// tlsBias is what turns an address in the TLS image into its offset from
// the thread pointer: x86-64 places the block just below the thread
// pointer (variant II), AArch64 after a 16-byte thread control block and
// RISC-V at the thread pointer (variant I).
func (l *linker) tlsBias() int64 {
	t := l.tls
	switch l.machine {
	case EMX86_64:
		return -int64(t.start) - int64(alignUp(t.memsz, t.align))
	case EMAArch64:
		return int64(alignUp(16, t.align)) - int64(t.start)
	}
	return -int64(t.start)
}

// tlsAreaSize is the size of the main thread's static TLS area the
// linker reserves, [__hi_tls_area, __hi_tls_area_end): the block, the
// HILANG arena record (ArenaRecordBytes) and on x86-64 the thread
// control block the thread pointer addresses (its self pointer at 0, the
// stack protector's canary at 0x28, as compilers read them, and the
// record at X86ArenaRecord). On AArch64 and RISC-V the record lies below
// the thread pointer (variant I keeps the area above it for the block).
// A spawned thread gets an area of this size laid out the same way.
func (l *linker) tlsAreaSize() uint64 {
	t := l.tls
	switch l.machine {
	case EMX86_64:
		return alignUp(t.memsz, max(t.align, 1)) + x86TCBBytes
	case EMAArch64:
		return l.tlsRecordGap() + alignUp(16, max(t.align, 1)) + t.memsz
	}
	return l.tlsRecordGap() + t.memsz
}

// tlsRecordGap is the distance from the TLS area's start to the thread
// pointer on AArch64 and RISC-V: the arena record, rounded up to keep
// the thread pointer aligned for the block.
func (l *linker) tlsRecordGap() uint64 {
	return alignUp(ArenaRecordBytes, max(l.tls.align, 16))
}

const (
	// ArenaRecordBytes is the size of a thread's arena record: the arena
	// pointer, its limit and the profile counters' base while the thread
	// runs C code (backend cffi.go).
	ArenaRecordBytes = 32
	// X86ArenaRecord is the record's offset from the x86-64 thread
	// pointer, past the TCB words C code and glibc's layout use.
	X86ArenaRecord = 0x40
	// Variant1ArenaRecord is the record's offset from the AArch64 and
	// RISC-V thread pointer.
	Variant1ArenaRecord = -ArenaRecordBytes
	x86TCBBytes         = X86ArenaRecord + ArenaRecordBytes
)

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
	if len(l.gotKeys) > 0 {
		// Every entry is a link-time constant (plan), so the table is
		// read-only.
		l.got = &outSection{name: ".got", typ: SHTProgBits, flags: SHFAlloc, align: 8, size: 8 * uint64(len(l.gotKeys))}
		l.sections = append(l.sections, l.got)
		l.byName[l.got.name] = l.got
	}
	l.sizeTLS()
	var tlsArea *outSection
	wantArea := false
	for _, name := range []string{"__hi_tls_block", "__hi_tls_tp", "__hi_tls_area", "__hi_tls_area_end"} {
		if _, ok := l.reserved[name]; ok {
			wantArea = true
		}
	}
	if wantArea {
		tlsArea = &outSection{name: ".bss.hi_tls", typ: SHTNoBits, flags: SHFAlloc | SHFWrite,
			align: max(l.tls.align, 16), size: l.tlsAreaSize()}
		l.sections = append(l.sections, tlsArea)
		l.byName[tlsArea.name] = tlsArea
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
	// then the fixed order within each, then first appearance. In the
	// writable segment the TLS image (.tdata, .tbss) is one range between
	// the initialized data and the zero-filled sections, so only
	// zero-filled sections follow .tbss.
	rank := func(s *outSection) int {
		seg := segmentOf(s)
		if l.opt.Exec {
			seg = [...]int{segR: 1, segRX: 0, segRW: 2, segNone: 3}[seg]
		}
		within := map[string]int{".note.gnu.property": 0, ".text": 0, ".text.vectors": 1, ".rodata": 1,
			".eh_frame_hdr": 2, ".eh_frame": 3, ".got": 4, ".data": 0, ".tdata": 7, ".tbss": 8,
			".note.gnu.build-id": 0, ".comment": 2}
		w, ok := within[s.name]
		if !ok {
			w = 5
		}
		if s.typ == SHTNoBits && s.name != ".tbss" {
			w = 9 // .bss last: no file bytes after it in the segment
		}
		if s.name == ".note.hilang.manifest" {
			w = 1
		}
		return seg*16 + w
	}
	sort.SliceStable(l.sections, func(i, j int) bool { return rank(l.sections[i]) < rank(l.sections[j]) })

	// Program headers: PT_PHDR (hosted), one PT_LOAD per present segment
	// class, PT_TLS, PT_GNU_EH_FRAME, PT_GNU_STACK, PT_NOTE +
	// PT_GNU_PROPERTY.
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
	if l.tls.present {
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
	off, addr := headerEnd, l.base+headerEnd
	if l.opt.Exec {
		off, addr = alignUp(headerEnd, l.pageSize), l.base
	} else {
		cur = &seg{kind: segR, addr: l.base}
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
	if err := l.placeTLS(); err != nil {
		return nil, err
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
	bounds := func(name string) (uint64, uint64) {
		if s := l.byName[name]; s != nil {
			return s.addr, s.addr + s.size
		}
		return segs[0].addr, segs[0].addr // an empty array anywhere
	}
	for name := range l.reserved {
		switch name {
		case "__executable_start", "__ehdr_start":
			l.reserved[name] = segs[0].addr
		case "_GLOBAL_OFFSET_TABLE_":
			l.reserved[name] = segs[0].addr
			if l.got != nil {
				l.reserved[name] = l.got.addr
			}
		case "__data_load", "__data_start":
			l.reserved[name] = dataStart
		case "__data_end":
			l.reserved[name] = dataEnd
		case "__bss_start":
			l.reserved[name] = bssStart
		case "__bss_end", "_end":
			l.reserved[name] = bssEnd
		case "__preinit_array_start", "__init_array_start", "__fini_array_start":
			l.reserved[name], _ = bounds("." + strings.TrimSuffix(strings.TrimPrefix(name, "__"), "_start"))
		case "__preinit_array_end", "__init_array_end", "__fini_array_end":
			_, l.reserved[name] = bounds("." + strings.TrimSuffix(strings.TrimPrefix(name, "__"), "_end"))
		case "__hi_tls_image", "__hi_tls_image_end":
			// Without thread-local data the image is empty, at the area.
			start := l.tls.start
			if !l.tls.present && tlsArea != nil {
				start = tlsArea.addr
			}
			l.reserved[name] = start
			if name == "__hi_tls_image_end" {
				l.reserved[name] = start + l.tls.filesz
			}
		case "__hi_tls_area":
			l.reserved[name] = tlsArea.addr
		case "__hi_tls_area_end":
			l.reserved[name] = tlsArea.addr + tlsArea.size
		case "__hi_tls_block", "__hi_tls_tp":
			block, tp := tlsArea.addr, tlsArea.addr
			switch l.machine {
			case EMX86_64:
				tp = block + alignUp(l.tls.memsz, max(l.tls.align, 1))
			case EMAArch64:
				tp += l.tlsRecordGap()
				block = tp + alignUp(16, max(l.tls.align, 1))
			default:
				tp += l.tlsRecordGap()
				block = tp
			}
			if name == "__hi_tls_block" {
				l.reserved[name] = block
			} else {
				l.reserved[name] = tp
			}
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
	if l.got != nil {
		l.got.data = make([]byte, l.got.size)
		for i, k := range l.gotKeys {
			var v uint64
			switch {
			case k.obj < 0:
				v = l.reserved[k.name] // 0 for an undefined weak symbol
			default:
				a, err := l.symbolAddr(k.obj, k.sym)
				if err != nil {
					return nil, err
				}
				v = a
			}
			if k.kind == gotTPOff {
				v = uint64(int64(v) + l.tlsBias())
			}
			le.PutUint64(l.got.data[8*i:], v)
		}
	}
	for _, s := range l.sections {
		for _, p := range s.parts {
			in := l.objs[p.obj].Sections[p.sec]
			for ri, r := range in.Relocs {
				if err := l.relocate(s, p, in, ri, r); err != nil {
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
	if l.opt.Exec || l.fixed {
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
		put(ptPhdr, 4, ehdrSize, l.base+ehdrSize, uint64(phnum*phdrSize), uint64(phnum*phdrSize), 8)
	}
	for _, sg := range segs {
		flags := [...]uint32{segR: 4, segRX: 5, segRW: 6}[sg.kind]
		put(ptLoad, flags, sg.off, sg.addr, sg.filesz, sg.memsz, l.pageSize)
	}
	if l.tls.present {
		tlsOff := l.byName[".tdata"]
		if tlsOff == nil {
			tlsOff = l.byName[".tbss"]
		}
		put(ptTLS, 4, tlsOff.off, l.tls.start, l.tls.filesz, l.tls.memsz, l.tls.align)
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

// relocate applies relocation ri of input section in (placed as p in
// output section s).
func (l *linker) relocate(s *outSection, p part, in *Section, ri int, r Reloc) error {
	if r.Symbol < 0 {
		return nil // a relaxation hint (relocWithoutSymbol): nothing is relaxed
	}
	if s.typ == SHTNoBits {
		return fmt.Errorf("link: %s: relocation in %s, which has no contents", l.objs[p.obj].Name, in.Name)
	}
	if r.Offset >= uint64(len(in.Data)) {
		return fmt.Errorf("link: %s: %s: relocation at %#x outside the section", l.objs[p.obj].Name, in.Name, r.Offset)
	}
	S, err := l.symbolAddr(p.obj, r.Symbol)
	if err != nil {
		if in.Flags&SHFExec != 0 {
			return err
		}
		// Unwind and debug records of a discarded COMDAT copy describe
		// code the image does not hold.
		S = 0
	}
	at := p.off + r.Offset
	key := relocKey{p.obj, p.sec, ri}
	ctx := relocContext{data: s.data, at: at, S: S, A: r.Addend, P: s.addr + at, relaxed: l.relaxed[key]}
	if i, ok := l.slotOf[key]; ok {
		ctx.G, ctx.hasGOT = l.got.addr+8*uint64(i), true
	}
	if l.tls.present {
		ctx.tpBias, ctx.dtpBias = l.tlsBias(), -int64(l.tls.start)
	}
	if l.machine == EMRISCV && (r.Type == rvPCRelLo12I || r.Type == rvPCRelLo12S) {
		// The symbol is the auipc's label; its HI20 relocation holds the
		// PC-relative value whose low 12 bits this one supplies.
		hi, relaxed, ok := l.pcrelHi(p, in, S-(s.addr+p.off))
		if !ok {
			return fmt.Errorf("link: %s: %s: PCREL_LO12 at %#x has no HI20 at its label", l.objs[p.obj].Name, in.Name, r.Offset)
		}
		ctx.hiValue, ctx.relaxed = hi, relaxed
	}
	if err := applyReloc(l.machine, r.Type, &ctx); err != nil {
		return fmt.Errorf("link: %s: %s+%#x: %w", l.objs[p.obj].Name, in.Name, r.Offset, err)
	}
	return nil
}

// pcrelHi is the value S+A-P of the PC-relative HI20 relocation
// (PCREL_HI20, GOT_HI20, TLS_GOT_HI20) at offset at of input section in,
// and whether a GOT_HI20 there was relaxed to address its symbol.
func (l *linker) pcrelHi(p part, in *Section, at uint64) (int64, bool, bool) {
	for ri, r := range in.Relocs {
		if r.Offset != at || r.Symbol < 0 {
			continue
		}
		var target uint64
		key := relocKey{p.obj, p.sec, ri}
		switch r.Type {
		case rvPCRelHi20:
		case rvGOTHi20, rvTLSGOTHi20:
			if !l.relaxed[key] {
				target = l.got.addr + 8*uint64(l.slotOf[key])
			}
		default:
			continue
		}
		P := l.place[p.obj][p.sec].addr + p.off + at
		if target != 0 {
			return int64(target) - int64(P), false, true
		}
		S, err := l.symbolAddr(p.obj, r.Symbol)
		if err != nil {
			return 0, false, false
		}
		return int64(S) + r.Addend - int64(P), r.Type == rvGOTHi20, true
	}
	return 0, false, false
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
