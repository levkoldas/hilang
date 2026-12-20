package backend

import (
	"cmp"
	"slices"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// Debug information: which source span each piece of code comes from,
// where each function's parameters live, and how each function's frame is
// built (call frame information). The backend records it while lowering
// and encoding; internal/codegen writes it as DWARF 5 and .eh_frame.
//
// Positions are metadata, not semantics: they are not part of the MIR text
// (Function.String) and so of no validation record or cache key. An
// instruction a pass creates without a position (0) belongs to the line of
// the code before it.

// spanTable numbers the source spans of a module from 1; 0 is no span.
type spanTable struct {
	list  []ir.Span
	index map[ir.Span]int32
}

func (t *spanTable) of(s ir.Span) int32 {
	if s == (ir.Span{}) {
		return 0
	}
	if i, ok := t.index[s]; ok {
		return i
	}
	if t.index == nil {
		t.index = map[ir.Span]int32{}
	}
	t.list = append(t.list, s)
	i := int32(len(t.list))
	t.index[s] = i
	return i
}

// funcSource is what a function was compiled from: the source declaration
// (empty for generated functions and the entry wrapper), its span and its
// parameter names.
type funcSource struct {
	name   string
	span   int32
	params []string
}

// FuncDebug is the debug information of one function of an Object.
type FuncDebug struct {
	// Name is the function's name in the object (FuncMap.Name); Source the
	// source declaration it compiles, empty when generated.
	Name, Source string
	// Span is the declaration's span (an index into Object.Spans, 0 none).
	Span   int32
	Params []ParamDebug
	// CFI describes the frame at each offset of the function.
	CFI []CFIRow
	// Inlined are the calls of source functions inlined into it.
	Inlined []InlineDebug
	// Outermost marks the program entry, which has no caller.
	Outermost bool
}

// InlineDebug is a call of source declaration Source (its span Span)
// inlined into a function at the call with span Call. Parent indexes the
// inlined call it is part of in FuncDebug.Inlined, −1 for the function's
// own code; a parent comes before its parts. Ranges are the code it
// became, in increasing order, and Entry where it starts (text offsets).
// Params are the declaration's parameters and Locs where they live.
type InlineDebug struct {
	Source     string
	Span, Call int32
	Parent     int
	Ranges     [][2]int
	Entry      int
	Params     []string
	Locs       []ParamDebug
}

// ParamDebug says where parameter Name lives while the code in [Start,
// End) (text offsets) runs: register Reg (a DWARF register number) or,
// when InFrame, the stack at FrameOffset from the canonical frame address.
// A Const parameter has no location: its value is Value there.
type ParamDebug struct {
	Name        string
	Start, End  int
	InFrame     bool
	Reg         int
	FrameOffset int64
	Const       bool
	Value       uint64
}

// CFIOp is one call frame instruction.
type CFIOp uint8

const (
	// CFIDefCFAOffset: the CFA is the stack pointer plus Value.
	CFIDefCFAOffset CFIOp = iota + 1
	// CFIOffset: register Reg is saved at CFA + Value.
	CFIOffset
	// CFIRemember and CFIRestoreState bracket an epilogue in the middle of
	// a function: the code after it has the frame the code before it had.
	CFIRemember
	CFIRestoreState
	// CFIRegister: register Reg's value is in DWARF register Value (a
	// tail call holds its return address in a scratch register while it
	// moves its stack arguments).
	CFIRegister
	// CFISameValue: register Reg holds its caller's value again (a tail
	// call restored it before freeing the slot it was saved in).
	CFISameValue
)

// DWARF return-address columns of the native targets, which CFIOffset
// and CFIRegister rows name when a callee-pops frame moves its return
// address (regFile.popped).
const (
	x86DwarfRA = 16
	armDwarfRA = 30
	rvDwarfRA  = 1
)

// CFIRow applies Op at function offset Offset (after the instruction that
// ends there).
type CFIRow struct {
	Offset int
	Op     CFIOp
	Reg    int
	Value  int64
}

// lower lowers t, giving the instructions it adds the position of t's
// span: the innermost term with a span names an instruction's source.
func (b *builder) lower(t *core.Term, byName map[string]*core.Decl, workers map[string]string, depth int) (Value, error) {
	if t == nil || b.data == nil || t.Span == (ir.Span{}) {
		return b.lowerTerm(t, byName, workers, depth)
	}
	pos := b.data.spans.of(t.Span)
	lens := make([]int, len(b.fn.Blocks))
	for i := range b.fn.Blocks {
		lens[i] = len(b.fn.Blocks[i].Insts)
	}
	v, err := b.lowerTerm(t, byName, workers, depth)
	for i := range b.fn.Blocks {
		insts := b.fn.Blocks[i].Insts
		from := 0
		if i < len(lens) {
			from = lens[i]
		}
		for k := from; k < len(insts); k++ {
			if insts[k].pos == 0 {
				insts[k].pos = pos
			}
		}
	}
	return v, err
}

// x86DwarfReg maps x86-64 hardware register numbers to DWARF numbers.
var x86DwarfReg = [16]int{0, 2, 1, 3, 7, 6, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15}

// x86DwarfColor is the DWARF number of an x86-64 color: xmm n is 17+n.
func x86DwarfColor(c int) int {
	if c >= x86XMM0 {
		return 17 + c - x86XMM0
	}
	return x86DwarfReg[c]
}

// x86Debug collects an x86 function's line rows, frame rows and parameter
// ranges as fragment-relative positions while it is encoded.
type x86Debug struct {
	lines     []x86Mark
	cfi       []x86Mark
	points    []x86Point
	epilogues []x86Mark // where each epilogue starts
	// argsMoved is where the prologue starts moving the parameters out of
	// their argument registers.
	argsMoved x86Mark
}

// x86Point is a debugPoint before relaxation.
type x86Point struct {
	mark   x86Mark
	bi, ii int
}

// x86Mark is a position inside fragment frag, at byte at of its body.
type x86Mark struct {
	frag, at   int
	pos, scope int32
	row        CFIRow
}

func (e *x86Encoder) mark() x86Mark { return x86Mark{frag: len(e.frags), at: len(e.code)} }

func (e *x86Encoder) cfi(op CFIOp, reg int, value int64) {
	m := e.mark()
	m.row = CFIRow{Op: op, Reg: reg, Value: value}
	e.dbg.cfi = append(e.dbg.cfi, m)
}

// line starts a line row for pos, inlined through scope, at the current
// position.
func (e *x86Encoder) line(pos, scope int32) {
	if pos == 0 {
		return
	}
	if n := len(e.dbg.lines); n > 0 && e.dbg.lines[n-1].pos == pos && e.dbg.lines[n-1].scope == scope {
		return
	}
	m := e.mark()
	m.pos, m.scope = pos, scope
	e.dbg.lines = append(e.dbg.lines, m)
}

// point records where the code of instruction ii (−1: the terminator)
// of block bi starts; bi −1 marks the end of the blocks' code.
func (e *x86Encoder) point(bi, ii int) {
	e.dbg.points = append(e.dbg.points, x86Point{e.mark(), bi, ii})
}

// debugInfo converts the marks recorded while encoding fn into function
// offsets, given where each fragment starts and the code size.
func (e *x86Encoder) debugInfo(fn *Function, isEntry bool, rf *regFile, fragStarts []int, size int, prologueEnd x86Mark) (FuncDebug, []LineRow) {
	at := func(m x86Mark) int {
		if m.frag >= len(fragStarts) {
			return size
		}
		return fragStarts[m.frag] + m.at
	}
	d := FuncDebug{Name: fn.Name, Source: fn.src.name, Span: fn.src.span, Outermost: isEntry}
	for _, m := range e.dbg.cfi {
		row := m.row
		row.Offset = at(m)
		d.CFI = append(d.CFI, row)
	}
	var lines []LineRow
	for _, m := range e.dbg.lines {
		off := at(m)
		if n := len(lines); n > 0 && lines[n-1].Offset == off {
			lines[n-1].Span, lines[n-1].scope = m.pos, m.scope
			continue
		}
		lines = append(lines, LineRow{Offset: off, Span: m.pos, scope: m.scope})
	}
	points := make([]debugPoint, len(e.dbg.points))
	for i, p := range e.dbg.points {
		points[i] = debugPoint{at(p.mark), p.bi, p.ii}
	}
	// A slot is at rsp + slotBase + slot, with rsp = CFA − pushed in the
	// body (the CFA lies above the stack parameters the function pops);
	// the entry's CFA is the CIE's rsp + 8 throughout.
	pushed := e.cfaOffset()
	if isEntry {
		pushed = 8
	}
	slotCFA := func(slot int) int64 { return int64(e.slotBase) + int64(slot) - pushed }
	if !isEntry {
		epilogues := make([]int, len(e.dbg.epilogues))
		for i, m := range e.dbg.epilogues {
			epilogues[i] = at(m)
		}
		d.Params = paramDebug(fn, rf, points, at(e.dbg.argsMoved), at(prologueEnd), epilogues, e.saved, x86DwarfColor, slotCFA)
	}
	d.Inlined = inlineDebug(fn, lines, points, size, x86DwarfColor, slotCFA)
	return d, lines
}

// shiftDebug moves d's function-relative offsets by base.
func shiftDebug(d *FuncDebug, base int) {
	for i := range d.CFI {
		d.CFI[i].Offset += base
	}
	shiftParams(d.Params, base)
	for i := range d.Inlined {
		in := &d.Inlined[i]
		in.Entry += base
		for k := range in.Ranges {
			in.Ranges[k][0] += base
			in.Ranges[k][1] += base
		}
		shiftParams(in.Locs, base)
	}
}

func shiftParams(ps []ParamDebug, base int) {
	for i := range ps {
		ps[i].Start += base
		ps[i].End += base
	}
}

// srcPos is where an instruction comes from: its span and the inlined
// call it came through (Inst.pos and Inst.scope).
type srcPos struct{ pos, scope int32 }

// positionMap records, per function, the position of the instruction
// defining each SSA value. The optimizer's queries exchange functions as
// MIR text, which carries no positions; afterwards restore gives every
// instruction that still defines one of those values its position back.
// The inliner adds the positions of the values an inlined body defines
// (inliner.splice). An instruction defining a new value (an extracted
// e-graph node) keeps the line of the code before it.
type positionMap map[string]map[int]srcPos

func valuePositions(m *Module) positionMap {
	out := positionMap{}
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		byValue := map[int]srcPos{}
		for bi := range fn.Blocks {
			for _, inst := range fn.Blocks[bi].Insts {
				if inst.pos != 0 && inst.Dst.Kind == VReg {
					byValue[inst.Dst.ID] = srcPos{inst.pos, inst.scope}
				}
			}
		}
		out[fn.Name] = byValue
	}
	return out
}

// copyReturns gives each duplicated tail its own inline call tree. The
// same call can now start at different PCs with different arguments: a
// parameter bound to a phi takes the value on the copied edge. Replay the
// renamings before checkBindings drops definitions removed by the query.
func (p positionMap) copyReturns(fn *Function, copies []returnCopy) {
	positions := p[fn.Name]
	if len(positions) == 0 {
		return
	}
	var keys []int
	for _, c := range copies {
		scopes := map[int32]int32{}
		var clone func(int32) int32
		clone = func(id int32) int32 {
			if id == 0 || scopes[id] != 0 {
				return scopes[id]
			}
			sc := fn.inlines[id-1]
			sc.parent = clone(sc.parent)
			sc.params = slices.Clone(sc.params)
			for i, b := range sc.params {
				if v, ok := c.subst[b.v.ID]; b.v.Kind == VReg && ok {
					sc.params[i] = binding{v: v}
				}
			}
			fn.inlines = append(fn.inlines, sc)
			scopes[id] = int32(len(fn.inlines))
			return scopes[id]
		}
		keys = appendSortedKeys(keys, c.subst)
		for _, src := range keys {
			dst := c.subst[src]
			if dst.Kind != VReg || dst.ID < c.first {
				continue
			}
			at, ok := positions[src]
			if !ok {
				delete(positions, dst.ID)
				continue
			}
			positions[dst.ID] = srcPos{at.pos, clone(at.scope)}
		}
	}
}

func (p positionMap) restore(m *Module) {
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		byValue := p[fn.Name]
		for bi := range fn.Blocks {
			insts := fn.Blocks[bi].Insts
			for ii := range insts {
				if insts[ii].pos == 0 && insts[ii].Dst.Kind == VReg {
					at := byValue[insts[ii].Dst.ID]
					insts[ii].pos, insts[ii].scope = at.pos, at.scope
				}
			}
		}
	}
}

// callSite is the position of the call fn.Blocks[bi].Insts[ii]: its own,
// or that of the code before it in its block.
func (p positionMap) callSite(fn *Function, bi, ii int) srcPos {
	byValue := p[fn.Name]
	insts := fn.Blocks[bi].Insts
	for k := ii; k >= 0; k-- {
		if d := insts[k].Dst; d.Kind == VReg {
			if at, ok := byValue[d.ID]; ok {
				return at
			}
		}
	}
	return srcPos{}
}

// funcDebug collects the debug information of a function while an
// AArch64 or RISC-V encoder emits it: line rows and frame rows at
// function-relative byte offsets, and where each instruction's code
// starts (debugPoint).
type funcDebug struct {
	lines  []LineRow
	cfi    []CFIRow
	points []debugPoint
	// moved is where the prologue starts moving the parameters out of
	// their argument registers, prologueEnd where it is done; epilogues
	// are where the epilogues start restoring the saved registers.
	moved, prologueEnd int
	epilogues          []int
}

// line starts a line row for pos, inlined through scope, at offset at.
func (d *funcDebug) line(at int, pos, scope int32) {
	if pos == 0 {
		return
	}
	if n := len(d.lines); n > 0 {
		switch {
		case d.lines[n-1].Span == pos && d.lines[n-1].scope == scope:
			return
		case d.lines[n-1].Offset == at:
			d.lines[n-1].Span, d.lines[n-1].scope = pos, scope
			return
		}
	}
	d.lines = append(d.lines, LineRow{Offset: at, Span: pos, scope: scope})
}

// frameRow records a call frame instruction taking effect at offset at.
func (d *funcDebug) frameRow(at int, op CFIOp, reg int, value int64) {
	d.cfi = append(d.cfi, CFIRow{Offset: at, Op: op, Reg: reg, Value: value})
}

// point records that the code of instruction ii (−1: the terminator) of
// block bi starts at offset at; bi −1 marks the end of the blocks' code.
func (d *funcDebug) point(at, bi, ii int) { d.points = append(d.points, debugPoint{at, bi, ii}) }

// finish builds fn's FuncDebug and line rows (function-relative) for code
// of size bytes.
func (d *funcDebug) finish(fn *Function, isEntry bool, rf *regFile, saved []int, size int,
	dwarf func(color int) int, slotCFA func(slot int) int64) (FuncDebug, []LineRow) {
	out := FuncDebug{Name: fn.Name, Source: fn.src.name, Span: fn.src.span, Outermost: isEntry, CFI: d.cfi}
	if !isEntry {
		out.Params = paramDebug(fn, rf, d.points, d.moved, d.prologueEnd, d.epilogues, saved, dwarf, slotCFA)
	}
	out.Inlined = inlineDebug(fn, d.lines, d.points, size, dwarf, slotCFA)
	return out, d.lines
}

// debugPoint is where the code of one MIR instruction (ii ≥ 0) or of a
// block's terminator (ii = −1) of block bi starts, in layout order; bi =
// −1 marks the end of the blocks' code.
type debugPoint struct{ at, bi, ii int }

// paramDebug locates fn's named parameters over the code (points, in
// layout order). A parameter is in its argument register from the start
// until the prologue moves it (at moved), or until the prologue ends
// when no move writes that register. From there a must-dataflow over the
// allocated MIR follows the locations holding it: its allocated location
// and the argument register, every location a move copies it into, each
// dropped where an instruction writes it or clobbers it (clobberMask).
// A location covers an instruction's code when it holds the parameter
// both before and after the instruction, so a debugger never reads a
// location an instruction is overwriting.
//
// Epilogues (their start offsets) restore the saved registers: a range in
// one of them ends where the epilogue begins.
func paramDebug(fn *Function, rf *regFile, points []debugPoint, moved, prologueEnd int, epilogues, saved []int,
	dwarf func(color int) int, slotCFA func(slot int) int64) []ParamDebug {
	if len(fn.Blocks) == 0 {
		return nil
	}
	head := armParamHead(&fn.Blocks[0])
	locs := rf.argLocs(nil, fn.Signature())
	index := make(map[string]int, len(fn.Blocks))
	for bi := range fn.Blocks {
		index[fn.Blocks[bi].Label] = bi
	}
	var out []ParamDebug
	for _, load := range fn.Blocks[0].Insts[:head] {
		i := int(load.B.Imm)
		if i >= len(fn.src.params) || i >= len(locs) {
			continue
		}
		name, p := fn.src.params[i], load.Dst
		if p.Kind != VReg && p.Kind != StackSlot {
			continue
		}
		start := []Value{p}
		if loc := locs[i]; loc >= 0 {
			argReg := regValue(loc)
			written := false
			for _, other := range fn.Blocks[0].Insts[:head] {
				written = written || other.Dst == argReg
			}
			end := moved
			if !written || p == argReg {
				end = prologueEnd
				if p != argReg {
					start = append(start, argReg)
				}
			}
			if end > 0 {
				out = append(out, ParamDebug{Name: name, End: end, Reg: dwarf(loc)})
			}
		}
		in := paramHolders(fn, rf, index, head, start)
		ranges := map[Value][][2]int{}
		// One walk per block: before is the state at points[k], stepped
		// on from the previous point of the same block.
		var before []Value
		block, at := -1, 0
		for k := 0; k+1 < len(points); k++ {
			pt := points[k]
			if pt.bi < 0 || in[pt.bi] == nil {
				continue
			}
			if pt.bi != block {
				block, at = pt.bi, 0
				if block == 0 {
					at = head
				}
				before = append(before[:0], in[block]...)
			}
			before, at = stepHeld(fn, rf, block, at, pt.ii, before)
			after := before
			if next := points[k+1]; next.bi == pt.bi && pt.ii >= 0 {
				after, _ = stepHeld(fn, rf, block, at, next.ii, append([]Value{}, before...))
			}
			end := points[k+1].at
			restored := end // where an epilogue in this code begins
			for _, c := range epilogues {
				if c >= pt.at && c < restored {
					restored = c
				}
			}
			for _, l := range before {
				if !slices.Contains(after, l) {
					continue
				}
				stop := end
				if l.Kind == VReg && slices.Contains(saved, l.ID) {
					stop = restored
				}
				if stop <= pt.at {
					continue
				}
				r := ranges[l]
				if n := len(r); n > 0 && r[n-1][1] == pt.at {
					r[n-1][1] = stop
				} else {
					r = append(r, [2]int{pt.at, stop})
				}
				ranges[l] = r
			}
		}
		keys := make([]Value, 0, len(ranges))
		for l := range ranges {
			keys = append(keys, l)
		}
		slices.SortFunc(keys, func(a, b Value) int { return cmp.Or(cmp.Compare(a.Kind, b.Kind), cmp.Compare(a.ID, b.ID)) })
		for _, l := range keys {
			for _, r := range ranges[l] {
				if r[1] <= r[0] {
					continue
				}
				pd := ParamDebug{Name: name, Start: r[0], End: r[1]}
				if l.Kind == VReg {
					pd.Reg = dwarf(l.ID)
				} else {
					pd.InFrame, pd.FrameOffset = true, slotCFA(l.ID)
				}
				out = append(out, pd)
			}
		}
	}
	slices.SortStableFunc(out, func(a, b ParamDebug) int { return cmp.Compare(a.Start, b.Start) })
	// Join a parameter's adjacent ranges in one location (the argument
	// register before and after the prologue).
	merged := out[:0]
	for _, pd := range out {
		joined := false
		for i := range merged {
			if m := &merged[i]; m.Name == pd.Name && m.End == pd.Start && m.InFrame == pd.InFrame && m.Reg == pd.Reg && m.FrameOffset == pd.FrameOffset {
				m.End, joined = pd.End, true
				break
			}
		}
		if !joined {
			merged = append(merged, pd)
		}
	}
	return merged
}

// paramHolders solves, per block, the locations that hold a parameter at
// its start (nil: unreached), from the locations start holding it after
// block 0's parameter loads (the first head instructions).
func paramHolders(fn *Function, rf *regFile, index map[string]int, head int, start []Value) [][]Value {
	in := make([][]Value, len(fn.Blocks))
	in[0] = start
	for changed := true; changed; {
		changed = false
		for bi := range fn.Blocks {
			if in[bi] == nil {
				continue
			}
			from := 0
			if bi == 0 {
				from = head
			}
			end, _ := stepHeld(fn, rf, bi, from, -1, append([]Value{}, in[bi]...))
			for _, s := range successorLabels(&fn.Blocks[bi].Term) {
				si, ok := index[s]
				if !ok {
					continue
				}
				var next []Value
				if in[si] == nil {
					next = append([]Value{}, end...)
				} else {
					next = slices.DeleteFunc(append([]Value{}, in[si]...), func(v Value) bool { return !slices.Contains(end, v) })
				}
				if in[si] == nil || len(next) != len(in[si]) {
					in[si], changed = next, true
					if len(next) == 0 {
						in[si] = []Value{} // reached, holding nothing
					}
				}
			}
		}
	}
	return in
}

// stepHeld steps held, the locations holding a parameter just before
// instruction from of block bi, to just before instruction ii (−1: the
// terminator), and returns them and ii's index.
func stepHeld(fn *Function, rf *regFile, bi, from, ii int, held []Value) ([]Value, int) {
	insts := fn.Blocks[bi].Insts
	stop := len(insts)
	if ii >= 0 {
		stop = ii
	}
	for k := from; k < stop; k++ {
		inst := &insts[k]
		copied := inst.Op == OpMov && slices.Contains(held, inst.A)
		if inst.Dst.Kind != NoValue {
			held = slices.DeleteFunc(held, func(v Value) bool { return v == inst.Dst })
		}
		if mask := clobberMask(rf, inst); mask != 0 {
			held = slices.DeleteFunc(held, func(v Value) bool { return v.Kind == VReg && v.ID < 64 && mask&(1<<uint(v.ID)) != 0 })
		}
		if copied && (inst.Dst.Kind == VReg || inst.Dst.Kind == StackSlot) {
			held = append(held, inst.Dst)
		}
	}
	return held, stop
}

// armDwarf is the DWARF number of an AArch64 color: xn is n, vn 64+n.
func armDwarf(c int) int {
	if c >= armV0 {
		return 64 + c - armV0
	}
	return c
}

// riscvDwarf is the DWARF number of a RISC-V color: xn is n, fn 32+n
// (the colors are already the DWARF numbering).
func riscvDwarf(c int) int { return c }

// inlineScope is a call of a source function inlined into a function:
// the scope the call was in (0: the function's own code, k: inlines[k-1]),
// the declaration it called, the call's span, and the value each
// parameter of the declaration is bound to (indexed like src.params).
// An inlined scope's own inlined calls come after it.
type inlineScope struct {
	parent int32
	src    funcSource
	call   int32
	params []binding
}

// binding is the value an inlined parameter is bound to: an immediate, a
// virtual register, or no value once the optimizer lost it. Bindings are
// uses only for the debugger: they keep no value alive. Substitutions
// rewrite them like other uses (substitution.apply); def is the
// instruction defining the register when checkBindings last saw it.
type binding struct {
	v   Value
	def *Inst
}

// debugValue is where register allocation put a value an inlined
// parameter is bound to (a register, a stack slot or a rematerialized
// immediate) and, per block, whether the value is live before
// (liveBefore) and after (liveAfter) each instruction, the terminator
// last: the location holds the value only while it is live.
type debugValue struct {
	loc  Value
	live [][]uint8
}

const (
	liveBefore uint8 = 1 << iota
	liveAfter
)

// checkBindings drops the bindings of fn's inlined parameters whose
// register fn no longer defines, or defines by another instruction than
// when last checked: an optimizer query may free a register number and
// reuse it for a new value. It runs whenever an optimizer query replaces
// fn's code; a phi stays a phi of the same value whatever its incoming
// edges become.
func checkBindings(fn *Function) {
	if len(fn.inlines) == 0 {
		return
	}
	defs := definitions(fn)
	for k := range fn.inlines {
		for i := range fn.inlines[k].params {
			b := &fn.inlines[k].params[i]
			if b.v.Kind != VReg {
				continue
			}
			d, ok := defs[b.v.ID]
			switch {
			case !ok:
				*b = binding{}
			case b.def == nil:
				c := *d
				c.Args, c.Phi = slices.Clone(d.Args), nil
				b.def = &c
			case !sameDefinition(b.def, d):
				*b = binding{}
			}
		}
	}
}

// settleBindings ends the optimizer's checks: the code no longer changes
// by queries, and the lowering passes after it allocate new registers
// above every one in use (pruneBindings).
func settleBindings(fn *Function) {
	checkBindings(fn)
	for k := range fn.inlines {
		for i := range fn.inlines[k].params {
			fn.inlines[k].params[i].def = nil
		}
	}
}

// pruneBindings drops the bindings to registers fn no longer defines.
// The lowering passes number new registers above the highest in use, so
// a register still defined keeps its value. Allocated code (whose
// registers are machine registers) keeps its bindings: locateBindings
// placed them.
func pruneBindings(fn *Function) {
	if len(fn.inlines) == 0 || fn.regallocDeleted != nil {
		return
	}
	defs := definitions(fn)
	for k := range fn.inlines {
		for i := range fn.inlines[k].params {
			b := &fn.inlines[k].params[i]
			if _, ok := defs[b.v.ID]; b.v.Kind == VReg && !ok {
				*b = binding{}
			}
		}
	}
}

// definitions maps each register fn defines to its first definition.
func definitions(fn *Function) map[int]*Inst {
	defs := map[int]*Inst{}
	for bi := range fn.Blocks {
		insts := fn.Blocks[bi].Insts
		for ii := range insts {
			if d := insts[ii].Dst; d.Kind == VReg {
				if _, ok := defs[d.ID]; !ok {
					defs[d.ID] = &insts[ii]
				}
			}
		}
	}
	return defs
}

func sameDefinition(a, b *Inst) bool {
	if a.Op != b.Op {
		return false
	}
	if a.Op == OpPhi {
		return true
	}
	return a.Cmp == b.Cmp && a.A == b.A && a.B == b.B && a.C == b.C && a.D == b.D && a.Target == b.Target && slices.Equal(a.Args, b.Args)
}

// locateBindings records, before register allocation rewrites fn, where
// each register an inlined parameter is bound to will live and where it
// is live. compactBindings then drops the instructions the allocator
// deleted.
func locateBindings(fn *Function, location func(Value) Value) {
	fn.debugValues = nil
	for k := range fn.inlines {
		for _, b := range fn.inlines[k].params {
			if b.v.Kind != VReg {
				continue
			}
			if _, ok := fn.debugValues[b.v.ID]; ok {
				continue
			}
			if fn.debugValues == nil {
				fn.debugValues = map[int]*debugValue{}
			}
			fn.debugValues[b.v.ID] = &debugValue{loc: location(b.v), live: liveness(fn, b.v)}
		}
	}
}

// liveness solves where v is live in fn (debugValue.live).
func liveness(fn *Function, v Value) [][]uint8 {
	index := make(map[string]int, len(fn.Blocks))
	for bi := range fn.Blocks {
		index[fn.Blocks[bi].Label] = bi
	}
	uses := func(inst *Inst) bool {
		used := false
		forEachUse(inst, func(u *Value) { used = used || *u == v })
		return used
	}
	termUses := func(t *Term) bool {
		used := false
		forEachTermUse(t, func(u *Value) { used = used || *u == v })
		return used
	}
	// liveIn of each block, from its live-out, walking it backwards.
	in := func(bi int, out bool) bool {
		b := &fn.Blocks[bi]
		live := out || termUses(&b.Term)
		for ii := len(b.Insts) - 1; ii >= 0; ii-- {
			if b.Insts[ii].Dst == v {
				live = false
			}
			live = live || uses(&b.Insts[ii])
		}
		return live
	}
	liveIn := make([]bool, len(fn.Blocks))
	liveOut := func(bi int) bool {
		for _, s := range successorLabels(&fn.Blocks[bi].Term) {
			if si, ok := index[s]; ok && liveIn[si] {
				return true
			}
		}
		return false
	}
	for changed := true; changed; {
		changed = false
		for bi := len(fn.Blocks) - 1; bi >= 0; bi-- {
			if l := in(bi, liveOut(bi)); l != liveIn[bi] {
				liveIn[bi], changed = l, true
			}
		}
	}
	out := make([][]uint8, len(fn.Blocks))
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		flags := make([]uint8, len(b.Insts)+1)
		live := liveOut(bi)
		if live {
			flags[len(b.Insts)] |= liveAfter
		}
		live = live || termUses(&b.Term)
		if live {
			flags[len(b.Insts)] |= liveBefore
		}
		for ii := len(b.Insts) - 1; ii >= 0; ii-- {
			if live {
				flags[ii] |= liveAfter
			}
			if b.Insts[ii].Dst == v {
				live = false
			}
			live = live || uses(&b.Insts[ii])
			if live {
				flags[ii] |= liveBefore
			}
		}
		out[bi] = flags
	}
	return out
}

// compactBindings drops from the liveness of fn's bound values the
// instructions register allocation deleted (Function.regallocDeleted).
func compactBindings(fn *Function) {
	for _, dv := range fn.debugValues {
		for bi, flags := range dv.live {
			if bi >= len(fn.regallocDeleted) || len(fn.regallocDeleted[bi]) == 0 {
				continue
			}
			kept := flags[:0]
			deleted := fn.regallocDeleted[bi]
			for ii, f := range flags {
				if len(deleted) > 0 && deleted[0] == ii {
					deleted = deleted[1:]
					continue
				}
				kept = append(kept, f)
			}
			dv.live[bi] = kept
		}
	}
}

// inlineDebug locates fn's inlined calls in its code of size bytes. lines
// are its line rows in increasing offset order, each running to the next
// (the last to the end of the code); a row's code belongs to its scope and
// to every scope enclosing it. A parameter bound to an immediate has that
// value over all of its call's code; one bound to a register is in the
// register's location wherever the register is live (debugValue).
func inlineDebug(fn *Function, lines []LineRow, points []debugPoint, size int, dwarf func(int) int, slotCFA func(int) int64) []InlineDebug {
	if len(fn.inlines) == 0 {
		return nil
	}
	ranges := make([][][2]int, len(fn.inlines))
	for k, row := range lines {
		end := size
		if k+1 < len(lines) {
			end = lines[k+1].Offset
		}
		if end <= row.Offset {
			continue
		}
		for s := row.scope; s > 0; s = fn.inlines[s-1].parent {
			r := ranges[s-1]
			if n := len(r); n > 0 && r[n-1][1] == row.Offset {
				r[n-1][1] = end
			} else {
				r = append(r, [2]int{row.Offset, end})
			}
			ranges[s-1] = r
		}
	}
	// A scope's code includes its inlined calls' code, so a scope with
	// code has a parent with code, listed before it.
	index := make([]int, len(fn.inlines))
	var out []InlineDebug
	for k, sc := range fn.inlines {
		index[k] = -1
		if len(ranges[k]) == 0 {
			continue
		}
		parent := -1
		if sc.parent > 0 {
			parent = index[sc.parent-1]
		}
		d := InlineDebug{Source: sc.src.name, Span: sc.src.span, Call: sc.call, Parent: parent, Ranges: ranges[k],
			Entry: ranges[k][0][0], Params: sc.src.params}
		for i, b := range sc.params {
			d.Locs = append(d.Locs, bindingLocs(fn, sc.src.params[i], b.v, ranges[k], points, dwarf, slotCFA)...)
		}
		index[k] = len(out)
		out = append(out, d)
	}
	return out
}

// bindingLocs locates parameter name, bound to v, over the code in
// scope (sorted ranges).
func bindingLocs(fn *Function, name string, v Value, scope [][2]int, points []debugPoint, dwarf func(int) int, slotCFA func(int) int64) []ParamDebug {
	where := ParamDebug{Name: name}
	var held [][2]int
	switch v.Kind {
	case Immediate:
		where.Const, where.Value = true, v.Imm
		held = scope
	case VReg:
		dv := fn.debugValues[v.ID]
		if dv == nil {
			return nil
		}
		switch dv.loc.Kind {
		case Immediate:
			where.Const, where.Value = true, dv.loc.Imm
		case VReg:
			where.Reg = dwarf(dv.loc.ID)
		case StackSlot:
			where.InFrame, where.FrameOffset = true, slotCFA(dv.loc.ID)
		default:
			return nil
		}
		held = intersectRanges(liveRanges(dv, points), scope)
	default:
		return nil
	}
	out := make([]ParamDebug, 0, len(held))
	for _, r := range held {
		pd := where
		pd.Start, pd.End = r[0], r[1]
		out = append(out, pd)
	}
	return out
}

// liveRanges is the code over which dv's location holds its value: an
// instruction's code where the value is live before it and before the
// next one (after it, at the end of a block), and only the first byte of
// an instruction whose code may overwrite the location (the value's last
// use), where nothing of it has run yet.
func liveRanges(dv *debugValue, points []debugPoint) [][2]int {
	var out [][2]int
	flag := func(pt debugPoint) uint8 {
		flags := dv.live[pt.bi]
		if pt.ii < 0 || pt.ii >= len(flags) {
			return flags[len(flags)-1]
		}
		return flags[pt.ii]
	}
	for k := 0; k+1 < len(points); k++ {
		pt, next := points[k], points[k+1]
		if pt.bi < 0 || pt.bi >= len(dv.live) || flag(pt)&liveBefore == 0 {
			continue
		}
		end := next.at
		through := flag(pt)&liveAfter != 0
		if next.bi == pt.bi && pt.ii >= 0 {
			through = flag(next)&liveBefore != 0
		}
		if !through {
			end = min(end, pt.at+1)
		}
		if end <= pt.at {
			continue
		}
		if n := len(out); n > 0 && out[n-1][1] == pt.at {
			out[n-1][1] = end
		} else {
			out = append(out, [2]int{pt.at, end})
		}
	}
	return out
}

// intersectRanges is the code in both a and b (sorted, disjoint ranges).
func intersectRanges(a, b [][2]int) [][2]int {
	var out [][2]int
	for i, j := 0, 0; i < len(a) && j < len(b); {
		lo, hi := max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
		if lo < hi {
			out = append(out, [2]int{lo, hi})
		}
		if a[i][1] < b[j][1] {
			i++
		} else {
			j++
		}
	}
	return out
}
