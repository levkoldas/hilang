package codegen

import (
	"encoding/binary"
	"fmt"
	"path/filepath"
	"sort"

	"hilang/internal/backend"
	"hilang/internal/link"
)

// Debug locates a unit's code in its sources.
type Debug struct {
	// Producer names the compiler; CompDir is the directory relative file
	// names are resolved against.
	Producer, CompDir string
	// Files are the source files; Files[0] is the compiled one.
	Files []string
	// Positions resolves span i of Object.Spans (numbered from 1) as
	// Positions[i-1].
	Positions []Position
}

// Position is a source position: a file of Debug.Files and a 1-based
// line and column.
type Position struct {
	File      int
	Line, Col uint32
}

// DWARF 5 constants.
const (
	dwTagCompileUnit   = 0x11
	dwTagSubprogram    = 0x2e
	dwTagFormalParam   = 0x05
	dwTagBaseType      = 0x24
	dwTagInlined       = 0x1d
	dwAtName           = 0x03
	dwAtProducer       = 0x25
	dwAtLanguage       = 0x13
	dwAtCompDir        = 0x1b
	dwAtLowPC          = 0x11
	dwAtHighPC         = 0x12
	dwAtStmtList       = 0x10
	dwAtDeclFile       = 0x3a
	dwAtDeclLine       = 0x3b
	dwAtExternal       = 0x3f
	dwAtFrameBase      = 0x40
	dwAtType           = 0x49
	dwAtLocation       = 0x02
	dwAtEncoding       = 0x3e
	dwAtByteSize       = 0x0b
	dwAtInline         = 0x20
	dwAtAbstractOrigin = 0x31
	dwAtRanges         = 0x55
	dwAtEntryPC        = 0x52
	dwAtCallFile       = 0x58
	dwAtCallLine       = 0x59
	dwAtCallColumn     = 0x57
	dwInlInlined       = 0x01
	dwFormAddr         = 0x01
	dwFormData1        = 0x0b
	dwFormData2        = 0x05
	dwFormData8        = 0x07
	dwFormUdata        = 0x0f
	dwFormStrp         = 0x0e
	dwFormString       = 0x08
	dwFormRef4         = 0x13
	dwFormSecOffset    = 0x17
	dwFormExprloc      = 0x18
	dwFormFlagPresent  = 0x19
	dwLangC11          = 0x1d
	dwAteSigned        = 0x05
	dwOpReg0           = 0x50
	dwOpRegx           = 0x90
	dwOpFbreg          = 0x91
	dwOpCallFrameCFA   = 0x9c
	dwOpConstu         = 0x10
	dwOpStackValue     = 0x9f
	dwRLEEndOfList     = 0x00
	dwRLEOffsetPair    = 0x04
	dwLLEEndOfList     = 0x00
	dwLLEOffsetPair    = 0x04
	dwLnctPath         = 0x1
	dwLnctDirectoryIdx = 0x2
	dwLnsCopy          = 0x01
	dwLnsAdvancePC     = 0x02
	dwLnsAdvanceLine   = 0x03
	dwLnsSetFile       = 0x04
	dwLnsSetColumn     = 0x05
	dwLneEndSequence   = 0x01
	dwLneSetAddress    = 0x02
	abbrevCompileUnit  = 1
	abbrevSubprogram   = 2
	abbrevSubprogramLf = 3
	abbrevParameter    = 4
	abbrevBaseType     = 5
	abbrevAbstract     = 6
	abbrevAbstractLf   = 7
	abbrevAbstractArg  = 8
	abbrevInlined      = 9
	abbrevInlinedLf    = 10
	abbrevInlinedArg   = 11
)

// dwarfWriter accumulates one DWARF section and its relocations.
type dwarfWriter struct {
	data   []byte
	relocs []link.Reloc
}

func (w *dwarfWriter) u8(v byte)     { w.data = append(w.data, v) }
func (w *dwarfWriter) u16(v uint16)  { w.data = binary.LittleEndian.AppendUint16(w.data, v) }
func (w *dwarfWriter) u32(v uint32)  { w.data = binary.LittleEndian.AppendUint32(w.data, v) }
func (w *dwarfWriter) u64(v uint64)  { w.data = binary.LittleEndian.AppendUint64(w.data, v) }
func (w *dwarfWriter) uleb(v uint64) { w.data = appendULEB(w.data, v) }
func (w *dwarfWriter) sleb(v int64)  { w.data = appendSLEB(w.data, v) }
func (w *dwarfWriter) str(s string)  { w.data = append(append(w.data, s...), 0) }

// ref writes a relocated field of width 4 or 8: symbol sym plus addend.
func (w *dwarfWriter) ref(width int, typ uint32, sym int, addend int64) {
	w.relocs = append(w.relocs, link.Reloc{Offset: uint64(len(w.data)), Type: typ, Symbol: sym, Addend: addend})
	if width == 8 {
		w.u64(0)
	} else {
		w.u32(0)
	}
}

// addDWARF writes the DWARF 5 description of obj: a compile unit spanning
// .text, a subprogram per function with its parameters and their
// locations (location lists from the register allocator's assignment), a
// signed 64-bit base type (every HILANG value is a machine word), and the
// line table from the source spans of the code. The language is recorded
// as C11, whose expression syntax debuggers use to evaluate HILANG's
// word-sized values.
func addDWARF(t *target, o *link.Object, text int, obj *backend.Object, dbg *Debug, name func(string) string) error {
	if len(dbg.Files) == 0 {
		return fmt.Errorf("codegen: debug information without a source file")
	}
	abs64, abs32 := link.RelocAbs64(t.machine), link.RelocAbs32(t.machine)
	textSym := o.SectionSymbol(text)

	strs := map[string]uint32{}
	var strData []byte
	strOff := func(s string) uint32 {
		if off, ok := strs[s]; ok {
			return off
		}
		off := uint32(len(strData))
		strData = append(append(strData, s...), 0)
		strs[s] = off
		return off
	}
	// Section indices are fixed before the contents so the relocations can
	// name the sections' symbols.
	abbrevSec := o.AddSection(&link.Section{Name: ".debug_abbrev", Type: link.SHTProgBits, Align: 1})
	infoSec := o.AddSection(&link.Section{Name: ".debug_info", Type: link.SHTProgBits, Align: 1})
	strSec := o.AddSection(&link.Section{Name: ".debug_str", Type: link.SHTProgBits, Flags: link.SHFMerge | link.SHFStrings, EntSize: 1, Align: 1})
	lineSec := o.AddSection(&link.Section{Name: ".debug_line", Type: link.SHTProgBits, Align: 1})
	locSec := o.AddSection(&link.Section{Name: ".debug_loclists", Type: link.SHTProgBits, Align: 1})
	rngSec := o.AddSection(&link.Section{Name: ".debug_rnglists", Type: link.SHTProgBits, Align: 1})
	abbrevSym, strSym := o.SectionSymbol(abbrevSec), o.SectionSymbol(strSec)
	lineSym, locSym, rngSym := o.SectionSymbol(lineSec), o.SectionSymbol(locSec), o.SectionSymbol(rngSec)

	var abbrev dwarfWriter
	decl := func(code, tag uint64, children bool, attrs ...uint64) {
		abbrev.uleb(code)
		abbrev.uleb(tag)
		if children {
			abbrev.u8(1)
		} else {
			abbrev.u8(0)
		}
		for i := 0; i < len(attrs); i += 2 {
			abbrev.uleb(attrs[i])
			abbrev.uleb(attrs[i+1])
		}
		abbrev.u8(0)
		abbrev.u8(0)
	}
	decl(abbrevCompileUnit, dwTagCompileUnit, true, dwAtProducer, dwFormStrp, dwAtLanguage, dwFormData2,
		dwAtName, dwFormStrp, dwAtCompDir, dwFormStrp, dwAtLowPC, dwFormAddr, dwAtHighPC, dwFormData8, dwAtStmtList, dwFormSecOffset)
	sub := []uint64{dwAtName, dwFormStrp, dwAtLowPC, dwFormAddr, dwAtHighPC, dwFormData8, dwAtDeclFile, dwFormUdata,
		dwAtDeclLine, dwFormUdata, dwAtType, dwFormRef4, dwAtFrameBase, dwFormExprloc}
	decl(abbrevSubprogram, dwTagSubprogram, true, sub...)
	decl(abbrevSubprogramLf, dwTagSubprogram, false, sub...)
	decl(abbrevParameter, dwTagFormalParam, false, dwAtName, dwFormStrp, dwAtType, dwFormRef4, dwAtLocation, dwFormSecOffset)
	decl(abbrevBaseType, dwTagBaseType, false, dwAtName, dwFormStrp, dwAtEncoding, dwFormData1, dwAtByteSize, dwFormData1)
	abstract := []uint64{dwAtName, dwFormStrp, dwAtDeclFile, dwFormUdata, dwAtDeclLine, dwFormUdata, dwAtType, dwFormRef4,
		dwAtInline, dwFormData1}
	decl(abbrevAbstract, dwTagSubprogram, true, abstract...)
	decl(abbrevAbstractLf, dwTagSubprogram, false, abstract...)
	decl(abbrevAbstractArg, dwTagFormalParam, false, dwAtName, dwFormStrp, dwAtType, dwFormRef4)
	inlined := []uint64{dwAtAbstractOrigin, dwFormRef4, dwAtRanges, dwFormSecOffset, dwAtEntryPC, dwFormAddr,
		dwAtCallFile, dwFormUdata, dwAtCallLine, dwFormUdata, dwAtCallColumn, dwFormUdata}
	decl(abbrevInlined, dwTagInlined, true, inlined...)
	decl(abbrevInlinedLf, dwTagInlined, false, inlined...)
	decl(abbrevInlinedArg, dwTagFormalParam, false, dwAtAbstractOrigin, dwFormRef4, dwAtLocation, dwFormSecOffset)
	abbrev.u8(0)

	pos := func(span int32) (Position, bool) {
		if span <= 0 || int(span) > len(dbg.Positions) {
			return Position{}, false
		}
		p := dbg.Positions[span-1]
		return p, p.Line != 0
	}

	var info dwarfWriter
	info.u32(0) // unit_length
	info.u16(5)
	info.u8(1) // DW_UT_compile
	info.u8(8)
	info.ref(4, abs32, abbrevSym, 0)
	info.uleb(abbrevCompileUnit)
	info.ref(4, abs32, strSym, int64(strOff(dbg.Producer)))
	info.u16(dwLangC11)
	info.ref(4, abs32, strSym, int64(strOff(dbg.Files[0])))
	info.ref(4, abs32, strSym, int64(strOff(dbg.CompDir)))
	info.ref(8, abs64, textSym, 0)
	info.u64(uint64(len(obj.Text)))
	info.ref(4, abs32, lineSym, 0)
	intType := uint32(len(info.data))
	info.uleb(abbrevBaseType)
	info.ref(4, abs32, strSym, int64(strOff("Int")))
	info.u8(dwAteSigned)
	info.u8(8)

	// The abstract instance of every source function inlined somewhere:
	// its inlined calls refer to it for the name, declaration and
	// parameters (DWARF 5 §3.3.8).
	type origin struct {
		off    uint32
		params map[string]uint32
	}
	origins := map[string]origin{}
	for _, d := range obj.Debug {
		for _, in := range d.Inlined {
			if _, ok := origins[in.Source]; ok {
				continue
			}
			org := origin{off: uint32(len(info.data)), params: map[string]uint32{}}
			if len(in.Params) == 0 {
				info.uleb(abbrevAbstractLf)
			} else {
				info.uleb(abbrevAbstract)
			}
			info.ref(4, abs32, strSym, int64(strOff(in.Source)))
			p, _ := pos(in.Span)
			info.uleb(uint64(p.File + 1))
			info.uleb(uint64(p.Line))
			info.u32(intType)
			info.u8(dwInlInlined)
			for _, pname := range in.Params {
				org.params[pname] = uint32(len(info.data))
				info.uleb(abbrevAbstractArg)
				info.ref(4, abs32, strSym, int64(strOff(pname)))
				info.u32(intType)
			}
			if len(in.Params) > 0 {
				info.u8(0)
			}
			origins[in.Source] = org
		}
	}

	var loc dwarfWriter
	loc.u32(0) // unit_length
	loc.u16(5)
	loc.u8(8)
	loc.u8(0)
	loc.u32(0) // no offset table: parameters refer to lists by offset
	// locList writes the location list of pds, one parameter's ranges.
	locList := func(pds []backend.ParamDebug) {
		info.ref(4, abs32, locSym, int64(len(loc.data)))
		for _, pd := range pds {
			loc.u8(dwLLEOffsetPair)
			loc.uleb(uint64(pd.Start))
			loc.uleb(uint64(pd.End))
			var expr []byte
			switch {
			case pd.Const:
				expr = append(appendULEB([]byte{dwOpConstu}, pd.Value), dwOpStackValue)
			case pd.InFrame:
				expr = appendSLEB([]byte{dwOpFbreg}, pd.FrameOffset)
			case pd.Reg < 32:
				expr = []byte{dwOpReg0 + byte(pd.Reg)}
			default:
				expr = appendULEB([]byte{dwOpRegx}, uint64(pd.Reg))
			}
			loc.uleb(uint64(len(expr)))
			loc.data = append(loc.data, expr...)
		}
		loc.u8(dwLLEEndOfList)
	}
	// byParam groups pds by parameter name, in order of first appearance.
	byParam := func(pds []backend.ParamDebug) ([]string, map[string][]backend.ParamDebug) {
		var order []string
		lists := map[string][]backend.ParamDebug{}
		for _, pd := range pds {
			if _, seen := lists[pd.Name]; !seen {
				order = append(order, pd.Name)
			}
			lists[pd.Name] = append(lists[pd.Name], pd)
		}
		return order, lists
	}

	var rng dwarfWriter
	rng.u32(0) // unit_length
	rng.u16(5)
	rng.u8(8)
	rng.u8(0)
	rng.u32(0) // no offset table: inlined calls refer to lists by offset

	byName := map[string]backend.FuncMap{}
	for _, f := range obj.Funcs {
		byName[f.Name] = f
	}
	for _, d := range obj.Debug {
		f := byName[d.Name]
		label := name(d.Name)
		if d.Source != "" && !d.Outermost {
			label = d.Source
		}
		children := len(d.Params) > 0 || len(d.Inlined) > 0
		if children {
			info.uleb(abbrevSubprogram)
		} else {
			info.uleb(abbrevSubprogramLf)
		}
		info.ref(4, abs32, strSym, int64(strOff(label)))
		info.ref(8, abs64, textSym, int64(f.Start))
		info.u64(uint64(f.End - f.Start))
		p, _ := pos(d.Span)
		info.uleb(uint64(p.File + 1))
		info.uleb(uint64(p.Line))
		info.u32(intType)
		info.uleb(1)
		info.u8(dwOpCallFrameCFA)
		if !children {
			continue
		}
		order, lists := byParam(d.Params)
		for _, pname := range order {
			info.uleb(abbrevParameter)
			info.ref(4, abs32, strSym, int64(strOff(pname)))
			info.u32(intType)
			locList(lists[pname])
		}
		// The inlined calls nest as they were inlined: each under the one
		// it is part of.
		parts := make([][]int, len(d.Inlined)+1)
		for i, in := range d.Inlined {
			parts[in.Parent+1] = append(parts[in.Parent+1], i)
		}
		var inline func(i int)
		inline = func(i int) {
			in := d.Inlined[i]
			org := origins[in.Source]
			order, lists := byParam(in.Locs)
			nested := len(order) > 0 || len(parts[i+1]) > 0
			if nested {
				info.uleb(abbrevInlined)
			} else {
				info.uleb(abbrevInlinedLf)
			}
			info.u32(org.off)
			info.ref(4, abs32, rngSym, int64(len(rng.data)))
			for _, r := range in.Ranges {
				rng.u8(dwRLEOffsetPair)
				rng.uleb(uint64(r[0]))
				rng.uleb(uint64(r[1]))
			}
			rng.u8(dwRLEEndOfList)
			info.ref(8, abs64, textSym, int64(in.Entry))
			call, _ := pos(in.Call)
			info.uleb(uint64(call.File + 1))
			info.uleb(uint64(call.Line))
			info.uleb(uint64(call.Col))
			for _, pname := range order {
				info.uleb(abbrevInlinedArg)
				info.u32(org.params[pname])
				locList(lists[pname])
			}
			for _, k := range parts[i+1] {
				inline(k)
			}
			if nested {
				info.u8(0)
			}
		}
		for _, i := range parts[0] {
			inline(i)
		}
		info.u8(0) // end of the subprogram's children
	}
	info.u8(0) // end of the compile unit's children
	binary.LittleEndian.PutUint32(info.data, uint32(len(info.data)-4))
	binary.LittleEndian.PutUint32(loc.data, uint32(len(loc.data)-4))
	binary.LittleEndian.PutUint32(rng.data, uint32(len(rng.data)-4))

	line, err := lineProgram(textSym, abs64, obj, dbg, pos)
	if err != nil {
		return err
	}
	o.Sections[abbrevSec].Data = abbrev.data
	o.Sections[infoSec].Data, o.Sections[infoSec].Relocs = info.data, info.relocs
	o.Sections[strSec].Data = strData
	o.Sections[lineSec].Data, o.Sections[lineSec].Relocs = line.data, line.relocs
	o.Sections[locSec].Data = loc.data
	o.Sections[rngSec].Data = rng.data
	return nil
}

// lineProgram writes the .debug_line unit: a DWARF 5 header with the
// source files, then one sequence over .text whose rows are the code
// offsets where the source position changes.
func lineProgram(textSym int, abs64 uint32, obj *backend.Object, dbg *Debug, pos func(int32) (Position, bool)) (dwarfWriter, error) {
	var w dwarfWriter
	w.u32(0) // unit_length
	w.u16(5)
	w.u8(8) // address size
	w.u8(0) // segment selector size
	headerLength := len(w.data)
	w.u32(0)
	w.u8(1)    // minimum instruction length
	w.u8(1)    // maximum operations per instruction
	w.u8(1)    // default is_stmt
	w.u8(0xfb) // line_base -5
	w.u8(14)   // line_range
	w.u8(13)   // opcode_base
	w.data = append(w.data, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1)
	dirs := []string{dbg.CompDir}
	dirIndex := map[string]int{dbg.CompDir: 0}
	fileDir := make([]int, len(dbg.Files))
	for i, f := range dbg.Files {
		dir := filepath.Dir(f)
		if !filepath.IsAbs(f) {
			if dir == "." {
				continue
			}
		}
		k, ok := dirIndex[dir]
		if !ok {
			k = len(dirs)
			dirs = append(dirs, dir)
			dirIndex[dir] = k
		}
		fileDir[i] = k
	}
	w.u8(1) // directory entry format: path as a string
	w.uleb(dwLnctPath)
	w.uleb(dwFormString)
	w.uleb(uint64(len(dirs)))
	for _, d := range dirs {
		w.str(d)
	}
	w.u8(2) // file entry format: path, directory index
	w.uleb(dwLnctPath)
	w.uleb(dwFormString)
	w.uleb(dwLnctDirectoryIdx)
	w.uleb(dwFormUdata)
	// Entry 0 is the primary source file (DWARF 5); entries from 1 are
	// Files, as the line program's file register starts at 1.
	w.uleb(uint64(len(dbg.Files) + 1))
	for i, f := range append(dbg.Files[:1:1], dbg.Files...) {
		k := max(i-1, 0)
		if fileDir[k] != 0 {
			f = filepath.Base(f)
		}
		w.str(f)
		w.uleb(uint64(fileDir[k]))
	}
	binary.LittleEndian.PutUint32(w.data[headerLength:], uint32(len(w.data)-headerLength-4))

	rows := append([]backend.LineRow(nil), obj.Lines...)
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].Offset < rows[j].Offset })
	w.u8(0) // DW_LNE_set_address
	w.uleb(9)
	w.u8(dwLneSetAddress)
	w.ref(8, abs64, textSym, 0)
	addr, file, lineNo, col := 0, 1, int64(1), uint64(0)
	for _, r := range rows {
		p, ok := pos(r.Span)
		if !ok {
			continue
		}
		if r.Offset < addr || r.Offset > len(obj.Text) {
			return w, fmt.Errorf("codegen: line row at %#x outside the code", r.Offset)
		}
		if r.Offset > addr {
			w.u8(dwLnsAdvancePC)
			w.uleb(uint64(r.Offset - addr))
			addr = r.Offset
		}
		if p.File+1 != file {
			w.u8(dwLnsSetFile)
			w.uleb(uint64(p.File + 1))
			file = p.File + 1
		}
		if int64(p.Line) != lineNo {
			w.u8(dwLnsAdvanceLine)
			w.sleb(int64(p.Line) - lineNo)
			lineNo = int64(p.Line)
		}
		if uint64(p.Col) != col {
			w.u8(dwLnsSetColumn)
			w.uleb(uint64(p.Col))
			col = uint64(p.Col)
		}
		w.u8(dwLnsCopy)
	}
	if len(obj.Text) > addr {
		w.u8(dwLnsAdvancePC)
		w.uleb(uint64(len(obj.Text) - addr))
	}
	w.data = append(w.data, 0, 1, dwLneEndSequence)
	binary.LittleEndian.PutUint32(w.data, uint32(len(w.data)-4))
	return w, nil
}
