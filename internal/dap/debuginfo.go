package dap

import (
	"bytes"
	"cmp"
	"debug/dwarf"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"slices"
	"sort"
)

// program is the debugger's view of an executable: its functions with
// their parameters' locations (DWARF 5 .debug_info and .debug_loclists),
// the line table (.debug_line) and the call frame information
// (.eh_frame). Addresses are link-time addresses; a running PIE adds its
// load bias.
type program struct {
	machine elf.Machine
	abi     *abi // its register numbering, nil for a machine not debugged natively
	entry   uint64
	funcs   []*function // by low address
	rows    []lineRow   // by address
	fdes    []fde       // by low address
	// primary is the compiled source's file name as the compile unit
	// records it.
	primary string
	hi      *hiModule // the manifest's elaborated module, nil without one
}

// function is one DWARF subprogram.
type function struct {
	name      string
	low, high uint64
	declLine  int
	frameBase []byte // DW_AT_frame_base expression
	params    []param
	hasLines  bool // some line-table row lies in [low, high)
	// inlined are the calls of source functions inlined into its code,
	// each after the inlined call it is part of.
	inlined []*inlinedCall
}

// inlinedCall is a call of a source function inlined into a function's
// code (DW_TAG_inlined_subroutine): the declaration's name, line and
// parameters (from its abstract origin), the code it became, where its
// code starts, and the call it replaces. parent is the inlined call it is
// part of, nil for the function's own code.
type inlinedCall struct {
	name              string
	declLine          int
	ranges            [][2]uint64
	entry             uint64
	callFile          string
	callLine, callCol int
	params            []param
	parent            *inlinedCall
	depth             int
}

// contains reports whether the inlined call's code contains addr.
func (c *inlinedCall) contains(addr uint64) bool {
	for _, r := range c.ranges {
		if addr >= r[0] && addr < r[1] {
			return true
		}
	}
	return false
}

// abstractFn is the abstract instance of an inlined function: its
// parameters by the offsets of their entries.
type abstractFn struct {
	name     string
	declLine int
	params   []string
	paramAt  map[dwarf.Offset]int
}

// param is a formal parameter and where it lives over the code.
type param struct {
	name string
	locs []locRange
}

// locRange says the value lives at expr while the code in [lo, hi) runs.
type locRange struct {
	lo, hi uint64
	expr   []byte
}

// lineRow is one row of the line table.
type lineRow struct {
	addr      uint64
	file      string
	line, col int
	stmt, end bool
}

// loadProgram reads the debug information of the ELF executable data.
// Source file names stay as recorded until locateFiles.
func loadProgram(data []byte) (*program, error) {
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	p := &program{machine: f.Machine, abi: abiOf(f.Machine), entry: f.Entry}
	d, err := f.DWARF()
	if err != nil {
		return nil, fmt.Errorf("no DWARF debug information: %w", err)
	}
	var loclists []byte
	if s := f.Section(".debug_loclists"); s != nil {
		if loclists, err = s.Data(); err != nil {
			return nil, fmt.Errorf(".debug_loclists: %w", err)
		}
	}
	rd := &dieReader{d: d, r: d.Reader(), loclists: loclists, abstract: map[dwarf.Offset]*abstractFn{}}
	for {
		e, err := rd.r.Next()
		if err != nil {
			return nil, fmt.Errorf(".debug_info: %w", err)
		}
		if e == nil {
			break
		}
		switch e.Tag {
		case dwarf.TagCompileUnit:
			rd.cuBase, _ = e.Val(dwarf.AttrLowpc).(uint64)
			if p.primary == "" {
				p.primary, _ = e.Val(dwarf.AttrName).(string)
			}
			if rd.files, err = p.readLines(d, e); err != nil {
				return nil, err
			}
		case dwarf.TagSubprogram:
			if _, concrete := e.Val(dwarf.AttrLowpc).(uint64); !concrete {
				if err := rd.readAbstract(e); err != nil {
					return nil, err
				}
				continue
			}
			fn := readFunction(e)
			if e.Children {
				if err := rd.readChildren(fn, nil); err != nil {
					return nil, fmt.Errorf("%s: %w", fn.name, err)
				}
			}
			if fn.high > fn.low {
				p.funcs = append(p.funcs, fn)
			}
		default:
			if e.Children {
				rd.r.SkipChildren()
			}
		}
	}
	if err := rd.resolve(); err != nil {
		return nil, err
	}
	sort.Slice(p.funcs, func(i, j int) bool { return p.funcs[i].low < p.funcs[j].low })
	sort.SliceStable(p.rows, func(i, j int) bool { return p.rows[i].addr < p.rows[j].addr })
	for _, row := range p.rows {
		if fn := p.funcAt(row.addr); fn != nil && !row.end {
			fn.hasLines = true
		}
	}
	if s := f.Section(".eh_frame"); s != nil {
		data, err := s.Data()
		if err != nil {
			return nil, fmt.Errorf(".eh_frame: %w", err)
		}
		if p.fdes, err = parseEhFrame(data, s.Addr); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// readLines reads the line table of compile unit cu and returns its file
// names by index.
func (p *program) readLines(d *dwarf.Data, cu *dwarf.Entry) ([]string, error) {
	lr, err := d.LineReader(cu)
	if err != nil {
		return nil, fmt.Errorf(".debug_line: %w", err)
	}
	if lr == nil {
		return nil, nil
	}
	var files []string
	for _, f := range lr.Files() {
		name := ""
		if f != nil {
			name = f.Name
		}
		files = append(files, name)
	}
	var e dwarf.LineEntry
	for {
		if err := lr.Next(&e); err != nil {
			if errors.Is(err, io.EOF) {
				return files, nil
			}
			return nil, fmt.Errorf(".debug_line: %w", err)
		}
		row := lineRow{addr: e.Address, line: e.Line, col: e.Column, stmt: e.IsStmt, end: e.EndSequence}
		if e.File != nil {
			row.file = e.File.Name
		}
		p.rows = append(p.rows, row)
	}
}

func readFunction(e *dwarf.Entry) *function {
	fn := &function{}
	fn.name, _ = e.Val(dwarf.AttrName).(string)
	fn.low, _ = e.Val(dwarf.AttrLowpc).(uint64)
	if hf := e.AttrField(dwarf.AttrHighpc); hf != nil {
		switch v := hf.Val.(type) {
		case uint64:
			fn.high = v
		case int64:
			fn.high = fn.low + uint64(v)
		}
	}
	if line, ok := e.Val(dwarf.AttrDeclLine).(int64); ok {
		fn.declLine = int(line)
	}
	fn.frameBase, _ = e.Val(dwarf.AttrFrameBase).([]byte)
	return fn
}

// dieReader reads the subprograms of .debug_info. Inlined calls name
// their declaration by its abstract instance, which resolve fills in once
// every entry is read.
type dieReader struct {
	d        *dwarf.Data
	r        *dwarf.Reader
	loclists []byte
	cuBase   uint64
	files    []string // the compile unit's line-table files by index
	abstract map[dwarf.Offset]*abstractFn
	pending  []pendingCall
}

// pendingCall is an inlined call whose abstract origin is not resolved
// yet: its origin and its parameters' origins, in order.
type pendingCall struct {
	call      *inlinedCall
	origin    dwarf.Offset
	argOrigin []dwarf.Offset
}

// readAbstract reads the abstract instance of an inlined function.
func (rd *dieReader) readAbstract(e *dwarf.Entry) error {
	a := &abstractFn{paramAt: map[dwarf.Offset]int{}}
	a.name, _ = e.Val(dwarf.AttrName).(string)
	if line, ok := e.Val(dwarf.AttrDeclLine).(int64); ok {
		a.declLine = int(line)
	}
	rd.abstract[e.Offset] = a
	if !e.Children {
		return nil
	}
	for {
		c, err := rd.r.Next()
		if err != nil {
			return err
		}
		if c == nil || c.Tag == 0 {
			return nil
		}
		if c.Tag == dwarf.TagFormalParameter {
			name, _ := c.Val(dwarf.AttrName).(string)
			a.paramAt[c.Offset] = len(a.params)
			a.params = append(a.params, name)
		}
		if c.Children {
			rd.r.SkipChildren()
		}
	}
}

// readChildren reads the children of a subprogram (call nil) or of an
// inlined call into fn: formal parameters with their location lists, and
// inlined calls with theirs.
func (rd *dieReader) readChildren(fn *function, call *pendingCall) error {
	for {
		c, err := rd.r.Next()
		if err != nil {
			return err
		}
		if c == nil || c.Tag == 0 {
			return nil
		}
		switch c.Tag {
		case dwarf.TagFormalParameter, dwarf.TagVariable:
			prm := param{}
			prm.name, _ = c.Val(dwarf.AttrName).(string)
			if lf := c.AttrField(dwarf.AttrLocation); lf != nil {
				switch v := lf.Val.(type) {
				case []byte:
					prm.locs = []locRange{{lo: 0, hi: ^uint64(0), expr: v}}
				case int64:
					if prm.locs, err = readLocList(rd.loclists, uint64(v), rd.cuBase); err != nil {
						return fmt.Errorf("parameter %s: %w", prm.name, err)
					}
				}
			}
			if call == nil {
				fn.params = append(fn.params, prm)
			} else if origin, ok := c.Val(dwarf.AttrAbstractOrigin).(dwarf.Offset); ok {
				call.call.params = append(call.call.params, prm)
				call.argOrigin = append(call.argOrigin, origin)
			}
		case dwarf.TagInlinedSubroutine:
			in, err := rd.readInlined(c)
			if err != nil {
				return err
			}
			if call != nil {
				in.call.parent, in.call.depth = call.call, call.call.depth+1
			}
			fn.inlined = append(fn.inlined, in.call)
			if c.Children {
				if err := rd.readChildren(fn, in); err != nil {
					return err
				}
			}
			rd.pending = append(rd.pending, *in)
			continue
		}
		if c.Children {
			rd.r.SkipChildren()
		}
	}
}

// readInlined reads an inlined call's own attributes.
func (rd *dieReader) readInlined(e *dwarf.Entry) (*pendingCall, error) {
	c := &inlinedCall{}
	ranges, err := rd.d.Ranges(e)
	if err != nil {
		return nil, fmt.Errorf("inlined call at %#x: %w", e.Offset, err)
	}
	for _, r := range ranges {
		if r[1] > r[0] {
			c.ranges = append(c.ranges, r)
		}
	}
	if len(c.ranges) == 0 {
		return nil, fmt.Errorf("inlined call at %#x has no code", e.Offset)
	}
	c.entry = c.ranges[0][0]
	if pc, ok := e.Val(dwarf.AttrEntrypc).(uint64); ok {
		c.entry = pc
	}
	if f, ok := e.Val(dwarf.AttrCallFile).(int64); ok && f >= 0 && int(f) < len(rd.files) {
		c.callFile = rd.files[f]
	}
	if line, ok := e.Val(dwarf.AttrCallLine).(int64); ok {
		c.callLine = int(line)
	}
	if col, ok := e.Val(dwarf.AttrCallColumn).(int64); ok {
		c.callCol = int(col)
	}
	origin, ok := e.Val(dwarf.AttrAbstractOrigin).(dwarf.Offset)
	if !ok {
		return nil, fmt.Errorf("inlined call at %#x has no abstract origin", e.Offset)
	}
	return &pendingCall{call: c, origin: origin}, nil
}

// resolve gives every inlined call its declaration's name, line and
// parameters, in the declaration's order: one without a location is
// optimized out.
func (rd *dieReader) resolve() error {
	for _, pc := range rd.pending {
		a, ok := rd.abstract[pc.origin]
		if !ok {
			return fmt.Errorf("inlined call: no abstract instance at %#x", pc.origin)
		}
		c := pc.call
		c.name, c.declLine = a.name, a.declLine
		params := make([]param, len(a.params))
		for i, name := range a.params {
			params[i].name = name
		}
		for k, origin := range pc.argOrigin {
			i, ok := a.paramAt[origin]
			if !ok {
				return fmt.Errorf("inlined call of %s: no parameter at %#x", a.name, origin)
			}
			params[i].locs = c.params[k].locs
		}
		c.params = params
	}
	return nil
}

// DWARF 5 location list entry kinds.
const (
	lleEndOfList     = 0x00
	lleOffsetPair    = 0x04
	lleDefaultLoc    = 0x05
	lleBaseAddress   = 0x06
	lleStartEnd      = 0x07
	lleStartLength   = 0x08
	lleBaseAddressx  = 0x01
	lleStartxEndx    = 0x02
	lleStartxLength  = 0x03
	maxLocListLength = 1 << 16
)

// readLocList decodes the DWARF 5 location list at off; base is the
// compile unit's base address.
func readLocList(sec []byte, off, base uint64) ([]locRange, error) {
	b := &buf{data: sec, off: int(off)}
	if off >= uint64(len(sec)) {
		return nil, fmt.Errorf("location list at %#x outside .debug_loclists", off)
	}
	var out []locRange
	for range maxLocListLength {
		kind := b.u8()
		var lo, hi uint64
		switch kind {
		case lleEndOfList:
			return out, b.err
		case lleBaseAddress:
			base = b.u64()
			continue
		case lleOffsetPair:
			lo = base + b.uleb()
			hi = base + b.uleb()
		case lleDefaultLoc:
			lo, hi = 0, ^uint64(0)
		case lleStartEnd:
			lo = b.u64()
			hi = b.u64()
		case lleStartLength:
			lo = b.u64()
			hi = lo + b.uleb()
		case lleBaseAddressx, lleStartxEndx, lleStartxLength:
			return nil, fmt.Errorf("location list entry %#x needs .debug_addr, which the program lacks", kind)
		default:
			return nil, fmt.Errorf("unknown location list entry %#x", kind)
		}
		n := b.uleb()
		expr := b.bytes(int(n))
		if b.err != nil {
			return nil, b.err
		}
		out = append(out, locRange{lo: lo, hi: hi, expr: expr})
	}
	return nil, errors.New("location list does not end")
}

// funcAt is the function whose code contains addr.
func (p *program) funcAt(addr uint64) *function {
	i := sort.Search(len(p.funcs), func(i int) bool { return p.funcs[i].low > addr }) - 1
	if i < 0 || addr >= p.funcs[i].high {
		return nil
	}
	return p.funcs[i]
}

// rowAt is the line-table row in effect at addr.
func (p *program) rowAt(addr uint64) (lineRow, bool) {
	i := sort.Search(len(p.rows), func(i int) bool { return p.rows[i].addr > addr }) - 1
	if i < 0 || p.rows[i].end || p.rows[i].line == 0 {
		return lineRow{}, false
	}
	return p.rows[i], true
}

// isStmtStart reports whether a statement row begins at addr.
func (p *program) isStmtStart(addr uint64) bool {
	i := sort.Search(len(p.rows), func(i int) bool { return p.rows[i].addr >= addr })
	for ; i < len(p.rows) && p.rows[i].addr == addr; i++ {
		if p.rows[i].stmt && !p.rows[i].end && p.rows[i].line != 0 {
			return true
		}
	}
	return false
}

// lineAddrs are the addresses a breakpoint at file:line binds to: the
// first statement of the line in every function and inlined call with
// code for it. A line
// without code binds to the next line that has some; the line found is
// returned.
func (p *program) lineAddrs(file string, line int) ([]uint64, int) {
	best := 0
	for _, r := range p.rows {
		if r.stmt && !r.end && r.file == file && r.line >= line && (best == 0 || r.line < best) {
			best = r.line
		}
	}
	if best == 0 {
		return nil, 0
	}
	// The code of a function and that of each call inlined into it are
	// separate copies of the line.
	type copyOf struct {
		fn   *function
		call *inlinedCall
	}
	first := map[copyOf]uint64{}
	var order []copyOf
	for _, r := range p.rows {
		if !r.stmt || r.end || r.file != file || r.line != best {
			continue
		}
		fn := p.funcAt(r.addr)
		if fn == nil {
			continue
		}
		key := copyOf{fn: fn}
		if chain := p.inlineChain(fn, r.addr); len(chain) > 0 {
			key.call = chain[0]
		}
		if a, ok := first[key]; !ok || r.addr < a {
			if !ok {
				order = append(order, key)
			}
			first[key] = r.addr
		}
	}
	addrs := make([]uint64, 0, len(order))
	for _, key := range order {
		addrs = append(addrs, first[key])
	}
	slices.Sort(addrs)
	return addrs, best
}

// locateFiles replaces the source file names the debug information
// records (relative to the compilation directory) by the paths locate
// gives them.
func (p *program) locateFiles(locate func(string) string) {
	paths := map[string]string{}
	at := func(name string) string {
		path, ok := paths[name]
		if !ok {
			path = locate(name)
			paths[name] = path
		}
		return path
	}
	for i := range p.rows {
		p.rows[i].file = at(p.rows[i].file)
	}
	for _, fn := range p.funcs {
		for _, c := range fn.inlined {
			c.callFile = at(c.callFile)
		}
	}
}

// inlineChain are the inlined calls of fn whose code contains addr,
// innermost first.
func (p *program) inlineChain(fn *function, addr uint64) []*inlinedCall {
	if fn == nil {
		return nil
	}
	var out []*inlinedCall
	for _, c := range fn.inlined {
		if c.contains(addr) {
			out = append(out, c)
		}
	}
	slices.SortFunc(out, func(a, b *inlinedCall) int { return b.depth - a.depth })
	return out
}

// entryPoint is where the code of a source function starts: a function's
// first instruction, or that of one of its inlined calls (call non-nil).
type entryPoint struct {
	addr     uint64
	call     *inlinedCall
	declLine int
}

// entriesNamed are the entries of the source function name: its own
// code and every inlined call of it, in address order.
func (p *program) entriesNamed(name string) []entryPoint {
	var out []entryPoint
	for _, fn := range p.funcs {
		if fn.name == name {
			out = append(out, entryPoint{addr: fn.low, declLine: fn.declLine})
		}
		for _, c := range fn.inlined {
			if c.name == name {
				out = append(out, entryPoint{addr: c.entry, call: c, declLine: c.declLine})
			}
		}
	}
	slices.SortStableFunc(out, func(a, b entryPoint) int { return cmp.Compare(a.addr, b.addr) })
	return out
}

// buf reads little-endian DWARF data, keeping the first error.
type buf struct {
	data []byte
	off  int
	err  error
}

var errTruncated = errors.New("truncated debug data")

func (b *buf) need(n int) bool {
	if b.err != nil {
		return false
	}
	if n < 0 || b.off+n > len(b.data) {
		b.err = errTruncated
		return false
	}
	return true
}

func (b *buf) u8() byte {
	if !b.need(1) {
		return 0
	}
	b.off++
	return b.data[b.off-1]
}

func (b *buf) u16() uint16 {
	if !b.need(2) {
		return 0
	}
	b.off += 2
	return binary.LittleEndian.Uint16(b.data[b.off-2:])
}

func (b *buf) u32() uint32 {
	if !b.need(4) {
		return 0
	}
	b.off += 4
	return binary.LittleEndian.Uint32(b.data[b.off-4:])
}

func (b *buf) u64() uint64 {
	if !b.need(8) {
		return 0
	}
	b.off += 8
	return binary.LittleEndian.Uint64(b.data[b.off-8:])
}

func (b *buf) uleb() uint64 {
	var v uint64
	for shift := uint(0); ; shift += 7 {
		c := b.u8()
		if b.err != nil {
			return 0
		}
		if shift < 64 {
			v |= uint64(c&0x7f) << shift
		}
		if c&0x80 == 0 {
			return v
		}
	}
}

func (b *buf) sleb() int64 {
	var v int64
	var shift uint
	var c byte
	for {
		c = b.u8()
		if b.err != nil {
			return 0
		}
		if shift < 64 {
			v |= int64(c&0x7f) << shift
		}
		shift += 7
		if c&0x80 == 0 {
			break
		}
	}
	if shift < 64 && c&0x40 != 0 {
		v |= -1 << shift
	}
	return v
}

func (b *buf) bytes(n int) []byte {
	if !b.need(n) {
		return nil
	}
	b.off += n
	return b.data[b.off-n : b.off]
}

func (b *buf) cstring() string {
	i := bytes.IndexByte(b.data[min(b.off, len(b.data)):], 0)
	if i < 0 {
		b.err = errTruncated
		return ""
	}
	s := string(b.data[b.off : b.off+i])
	b.off += i + 1
	return s
}
