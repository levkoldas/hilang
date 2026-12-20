package codegen

import (
	"encoding/binary"
	"fmt"
	"strconv"

	"hilang/internal/backend"
	"hilang/internal/link"
)

// The eBPF object, laid out as libbpf loads it (and as clang emits it):
//
//   - the entry in the section that names its program type and attach
//     point ("xdp", "kprobe/do_unlinkat", …), every other function in
//     .text, each with an STT_FUNC symbol (the entry's global); a call
//     from the entry into .text carries R_BPF_64_32 against the callee
//     (imm −1), calls within .text stay pc-relative;
//   - .maps: one zeroed definition per map, its global STT_OBJECT symbol
//     the map's name; each map load (lddw) carries R_BPF_64_64 against it;
//   - license: the NUL-terminated license string;
//   - .BTF: the map definitions as libbpf's BTF-defined maps (a struct of
//     `int (*type)[T]`, `int (*max_entries)[N]`, `K *key`, `V *value`, a
//     VAR in DATASEC .maps) and every function's FUNC and FUNC_PROTO;
//   - .BTF.ext: func_info and, when the unit has debug positions,
//     line_info for every section of code;
//   - the manifest note.
//
// Relocations are SHT_REL; a program without a context type (no section)
// keeps all its code in .text.

// ELF relocation types of the eBPF ABI.
const (
	rBPF64_64 = 1  // R_BPF_64_64: lddw immediate
	rBPF64_32 = 10 // R_BPF_64_32: call immediate
)

// bpfObject is the ELF object the kernel's BPF loader takes.
func bpfObject(u Unit) ([]byte, error) {
	obj := u.Object
	prog := obj.BPF
	if prog == nil {
		prog = &backend.BPFProgram{License: backend.BPFDefaultLicense}
	}
	o := &link.Object{Name: "hilang.o", Machine: 247}
	funcs := obj.Funcs
	if len(funcs) == 0 {
		return nil, fmt.Errorf("codegen: bpf: no functions")
	}
	entryEnd := len(obj.Text)
	entrySec := ".text"
	if prog.Section != "" {
		entrySec, entryEnd = prog.Section, funcs[0].End
	}
	// Sections of code: the entry's, then .text (when anything is left).
	type codeSec struct {
		name       string
		start, end int
		index      int
	}
	secs := []codeSec{{name: entrySec, start: 0, end: entryEnd}}
	if entryEnd < len(obj.Text) {
		secs = append(secs, codeSec{name: ".text", start: entryEnd, end: len(obj.Text)})
	}
	text := append([]byte(nil), obj.Text...)
	sections := make([]*link.Section, len(secs))
	for i := range secs {
		sections[i] = &link.Section{Name: secs[i].name, Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFExec,
			Data: text[secs[i].start:secs[i].end], Align: 8, Rel: true}
		secs[i].index = o.AddSection(sections[i])
	}
	secOf := func(off int) int {
		for i := range secs {
			if off >= secs[i].start && off < secs[i].end {
				return i
			}
		}
		return -1
	}
	names := bpfFuncNames(funcs)
	funcSym := make(map[int]int, len(funcs)) // function start → symbol
	for i, fm := range funcs {
		s := secOf(fm.Start)
		funcSym[fm.Start] = o.AddSymbol(link.Symbol{Name: names[i], Section: secs[s].index, Value: uint64(fm.Start - secs[s].start),
			Size: uint64(fm.End - fm.Start), Global: fm.Entry, Type: link.STTFunc})
	}
	// Calls leaving the entry's section become relocations.
	if len(secs) > 1 {
		for at := 0; at < entryEnd; at += 8 {
			if text[at] == 0x18 {
				at += 8 // lddw's second half
				continue
			}
			if text[at] != 0x85 || text[at+1]>>4 != 1 {
				continue
			}
			imm := int32(binary.LittleEndian.Uint32(text[at+4:]))
			target := at + 8 + 8*int(imm)
			if target < entryEnd {
				continue
			}
			sym, ok := funcSym[target]
			if !ok {
				return nil, fmt.Errorf("codegen: bpf: call at %#x into no function", at)
			}
			binary.LittleEndian.PutUint32(text[at+4:], uint32(0xffffffff)) // −1: the symbol is the target
			sections[0].Relocs = append(sections[0].Relocs, link.Reloc{Offset: uint64(at), Type: rBPF64_32, Symbol: sym})
		}
	}
	// .maps and the map loads.
	mapSym := map[string]int{}
	if len(prog.Maps) > 0 {
		size := 0
		for _, m := range prog.Maps {
			size += bpfMapDefSize(m)
		}
		maps := o.AddSection(&link.Section{Name: ".maps", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFWrite,
			Data: make([]byte, size), Align: 8})
		off := 0
		for _, m := range prog.Maps {
			n := bpfMapDefSize(m)
			mapSym[m.Symbol] = o.AddSymbol(link.Symbol{Name: m.Symbol, Section: maps, Value: uint64(off), Size: uint64(n), Global: true, Type: link.STTObject})
			off += n
		}
	}
	for _, r := range obj.Relocs {
		if r.Kind != backend.RelocBPF64 {
			return nil, fmt.Errorf("codegen: bpf: unexpected relocation kind %d", r.Kind)
		}
		sym, ok := mapSym[r.Symbol]
		if !ok {
			return nil, fmt.Errorf("codegen: bpf: load of unknown map %q", r.Symbol)
		}
		s := secOf(r.Offset)
		sections[s].Relocs = append(sections[s].Relocs, link.Reloc{Offset: uint64(r.Offset - secs[s].start), Type: rBPF64_64, Symbol: sym})
	}
	license := o.AddSection(&link.Section{Name: "license", Type: link.SHTProgBits, Flags: link.SHFAlloc | link.SHFWrite,
		Data: append([]byte(prog.License), 0), Align: 1})
	o.AddSymbol(link.Symbol{Name: "_license", Section: license, Size: uint64(len(prog.License) + 1), Global: true, Type: link.STTObject})

	btfSecs := make([]bpfCodeSection, len(secs))
	for i, s := range secs {
		btfSecs[i] = bpfCodeSection{name: s.name, start: s.start, end: s.end}
	}
	btf, ext, err := bpfBTF(u, prog, names, btfSecs)
	if err != nil {
		return nil, err
	}
	o.AddSection(&link.Section{Name: ".BTF", Type: link.SHTProgBits, Data: btf, Align: 4})
	o.AddSection(&link.Section{Name: ".BTF.ext", Type: link.SHTProgBits, Data: ext, Align: 4})
	o.AddSection(&link.Section{Name: ".note.hilang.manifest", Type: link.SHTNote, Data: note("hilang", 1, u.Manifest), Align: 4})
	return o.Write()
}

// bpfMapDefSize is the size of a map's definition in .maps: a pointer per
// BTF member.
func bpfMapDefSize(m backend.BPFMap) int {
	if m.Kind == backend.BPFMapRingBuf {
		return 16 // type, max_entries
	}
	return 32 // type, max_entries, key, value
}

// bpfFuncNames are the symbols of funcs: C identifiers (BTF FUNC names),
// distinct.
func bpfFuncNames(funcs []backend.FuncMap) []string {
	names := make([]string, len(funcs))
	taken := map[string]bool{}
	for i, fm := range funcs {
		base := backend.BPFSymbol(fm.Name)
		name := base
		for n := 1; taken[name]; n++ {
			name = base + "_" + strconv.Itoa(n)
		}
		taken[name] = true
		names[i] = name
	}
	return names
}

// bpfCodeSection is a section of code: its name and its byte range of
// the module's text.
type bpfCodeSection struct {
	name       string
	start, end int
}

// BTF kinds and constants (include/uapi/linux/btf.h).
const (
	btfMagic         = 0xeb9f
	btfKindInt       = 1
	btfKindPtr       = 2
	btfKindArray     = 3
	btfKindStruct    = 4
	btfKindFunc      = 12
	btfKindFuncProto = 13
	btfKindVar       = 14
	btfKindDatasec   = 15
	btfIntSigned     = 1
	btfFuncStatic    = 0
	btfFuncGlobal    = 1
	btfVarGlobal     = 1
)

// btfWriter accumulates BTF types and their string table.
type btfWriter struct {
	types []byte
	last  uint32
	strs  []byte
	index map[string]uint32
}

func newBTFWriter() *btfWriter {
	return &btfWriter{strs: []byte{0}, index: map[string]uint32{"": 0}}
}

func (w *btfWriter) str(s string) uint32 {
	if off, ok := w.index[s]; ok {
		return off
	}
	off := uint32(len(w.strs))
	w.strs = append(append(w.strs, s...), 0)
	w.index[s] = off
	return off
}

// add appends a type (struct btf_type and its kind-specific words) and
// returns its id.
func (w *btfWriter) add(name string, kind, vlen uint32, sizeOrType uint32, extra ...uint32) uint32 {
	le := binary.LittleEndian
	w.types = le.AppendUint32(w.types, w.str(name))
	w.types = le.AppendUint32(w.types, kind<<24|vlen)
	w.types = le.AppendUint32(w.types, sizeOrType)
	for _, x := range extra {
		w.types = le.AppendUint32(w.types, x)
	}
	w.last++
	return w.last
}

func (w *btfWriter) intType(name string, size uint32, signed bool) uint32 {
	enc := uint32(0)
	if signed {
		enc = btfIntSigned
	}
	return w.add(name, btfKindInt, 0, size, enc<<24|size*8)
}

// blob is the .BTF section.
func (w *btfWriter) blob() []byte {
	le := binary.LittleEndian
	out := le.AppendUint16(nil, btfMagic)
	out = append(out, 1, 0) // version, flags
	out = le.AppendUint32(out, 24)
	out = le.AppendUint32(out, 0)
	out = le.AppendUint32(out, uint32(len(w.types)))
	out = le.AppendUint32(out, uint32(len(w.types)))
	out = le.AppendUint32(out, uint32(len(w.strs)))
	out = append(out, w.types...)
	return append(out, w.strs...)
}

// bpfBTF builds .BTF and .BTF.ext for the program: map definitions,
// functions, and the func_info and line_info of every code section.
func bpfBTF(u Unit, prog *backend.BPFProgram, names []string, secs []bpfCodeSection) ([]byte, []byte, error) {
	obj := u.Object
	w := newBTFWriter()
	intID := w.intType("int", 4, true)
	longID := w.intType("long long", 8, true)
	ulongID := w.intType("unsigned long long", 8, false)
	uintID := w.intType("unsigned int", 4, false)
	words := map[string]uint32{"Int": longID, "Nat": ulongID}
	// Maps: struct { int (*type)[T]; int (*max_entries)[N]; K *key; V *value; }.
	var vars []uint32
	arrayPtr := func(n uint32) uint32 {
		return w.add("", btfKindPtr, 0, w.add("", btfKindArray, 0, 0, intID, uintID, n))
	}
	for _, m := range prog.Maps {
		members := []uint32{
			w.str("type"), arrayPtr(uint32(m.Kind)), 0,
			w.str("max_entries"), arrayPtr(m.MaxEntries), 64,
		}
		if m.Kind != backend.BPFMapRingBuf {
			key := words[m.Key]
			if m.KeySize == 4 {
				key = uintID
			}
			members = append(members,
				w.str("key"), w.add("", btfKindPtr, 0, key), 128,
				w.str("value"), w.add("", btfKindPtr, 0, words[m.Value]), 192)
		}
		st := w.add("", btfKindStruct, uint32(len(members)/3), uint32(bpfMapDefSize(m)), members...)
		vars = append(vars, w.add(m.Symbol, btfKindVar, 0, st, btfVarGlobal))
	}
	if len(vars) > 0 {
		var entries []uint32
		off := uint32(0)
		for i, v := range vars {
			n := uint32(bpfMapDefSize(prog.Maps[i]))
			entries = append(entries, v, off, n)
			off += n
		}
		w.add(".maps", btfKindDatasec, uint32(len(vars)), off, entries...)
	}
	// Functions: the entry int (void *ctx), the others long (long, …).
	voidPtr := w.add("", btfKindPtr, 0, 0)
	funcIDs := make([]uint32, len(obj.Funcs))
	for i, fm := range obj.Funcs {
		var params []uint32
		ret := longID
		linkage := uint32(btfFuncStatic)
		if fm.Entry {
			ret, linkage = intID, btfFuncGlobal
			if prog.Context != backend.BPFNoContext {
				params = []uint32{w.str("ctx"), voidPtr}
			}
		} else {
			var pnames []string
			if i < len(obj.Debug) {
				for _, p := range obj.Debug[i].Params {
					pnames = append(pnames, p.Name)
				}
			}
			for k := range fm.Sig.Params {
				name := "a" + strconv.Itoa(k)
				if k < len(pnames) {
					name = backend.BPFSymbol(pnames[k])
				}
				params = append(params, w.str(name), longID)
			}
		}
		proto := w.add("", btfKindFuncProto, uint32(len(params)/2), ret, params...)
		funcIDs[i] = w.add(names[i], btfKindFunc, linkage, proto)
	}
	ext, err := bpfBTFExt(u, w, funcIDs, secs)
	if err != nil {
		return nil, nil, err
	}
	return w.blob(), ext, nil
}

// bpfBTFExt is .BTF.ext: per code section, a func_info record at every
// function start and, with debug positions, the line_info rows, at
// strictly increasing offsets with one at every function start (the
// verifier requires both): the declaration's line when no row starts
// there. Offsets are bytes from the section's start.
func bpfBTFExt(u Unit, w *btfWriter, funcIDs []uint32, secs []bpfCodeSection) ([]byte, error) {
	obj := u.Object
	le := binary.LittleEndian
	lines := u.Debug != nil && len(u.Debug.Files) > 0
	funcInfo := le.AppendUint32(nil, 8)  // record size
	lineInfo := le.AppendUint32(nil, 16) // record size
	type lineRow struct{ off, file, line, col uint32 }
	position := func(span int32) (lineRow, bool) {
		if span <= 0 || int(span) > len(u.Debug.Positions) {
			return lineRow{}, false
		}
		p := u.Debug.Positions[span-1]
		if p.File < 0 || p.File >= len(u.Debug.Files) {
			return lineRow{}, false
		}
		return lineRow{file: w.str(u.Debug.Files[p.File]), line: p.Line, col: min(p.Col, 0x3ff)}, true
	}
	hasLines := false
	k := 0 // the next row of obj.Lines
	for _, s := range secs {
		var fi []byte
		var rows []lineRow
		nf := 0
		for i, fm := range obj.Funcs {
			if fm.Start < s.start || fm.Start >= s.end {
				continue
			}
			fi = le.AppendUint32(fi, uint32(fm.Start-s.start))
			fi = le.AppendUint32(fi, funcIDs[i])
			nf++
			if !lines {
				continue
			}
			var own []lineRow
			for ; k < len(obj.Lines) && obj.Lines[k].Offset < fm.End; k++ {
				row := obj.Lines[k]
				r, ok := position(row.Span)
				if !ok || row.Offset < fm.Start {
					continue
				}
				r.off = uint32(row.Offset - s.start)
				if n := len(own); n > 0 && own[n-1].off == r.off {
					own[n-1] = r
				} else {
					own = append(own, r)
				}
			}
			start := uint32(fm.Start - s.start)
			if len(own) == 0 || own[0].off != start {
				var span int32
				if i < len(obj.Debug) {
					span = obj.Debug[i].Span
				}
				r, ok := position(span)
				switch {
				case ok:
				case len(own) > 0: // a generated function: its first row's line
					r = own[0]
				default:
					r = lineRow{file: w.str(u.Debug.Files[0])}
				}
				r.off = start
				own = append([]lineRow{r}, own...)
			}
			rows = append(rows, own...)
		}
		name := w.str(s.name)
		funcInfo = le.AppendUint32(le.AppendUint32(funcInfo, name), uint32(nf))
		funcInfo = append(funcInfo, fi...)
		if len(rows) > 0 {
			hasLines = true
			lineInfo = le.AppendUint32(le.AppendUint32(lineInfo, name), uint32(len(rows)))
			for _, r := range rows {
				lineInfo = le.AppendUint32(lineInfo, r.off)
				lineInfo = le.AppendUint32(lineInfo, r.file)
				lineInfo = le.AppendUint32(lineInfo, 0) // no line text
				lineInfo = le.AppendUint32(lineInfo, r.line<<10|r.col)
			}
		}
	}
	if !hasLines {
		lineInfo = nil
	}
	out := le.AppendUint16(nil, btfMagic)
	out = append(out, 1, 0)        // version, flags
	out = le.AppendUint32(out, 24) // header length: func_info and line_info
	out = le.AppendUint32(out, 0)
	out = le.AppendUint32(out, uint32(len(funcInfo)))
	out = le.AppendUint32(out, uint32(len(funcInfo)))
	out = le.AppendUint32(out, uint32(len(lineInfo)))
	out = append(out, funcInfo...)
	return append(out, lineInfo...), nil
}
