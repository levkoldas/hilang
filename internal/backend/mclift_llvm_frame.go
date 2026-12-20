package backend

import (
	"fmt"
	"math/bits"
	"slices"
	"strconv"
)

// The machine-independent half of lifting llc's code (mclift_llvm_x86.go,
// mclift_llvm_aarch64.go, mclift_llvm_rv64.go): the abstract machine state over the lifted
// function's locations (registers, the flags' operands and the stack
// words at offsets from the entry stack pointer), its fixpoint over the
// code's blocks, the symbolic frame's loads and stores and the module's
// data. Each location is a VReg: the target's registers below
// llcSlot0, the stack words from llcSlot0 and the lift's temporaries
// from llcTemp0.

const (
	llcSlot0 = 256
	llcTemp0 = 1 << 20
	// llcLocs bounds the register locations of every target's lifter.
	llcLocs = max(x86Locs, llaLocs, rvLocs)
)

type llcKind uint8

const (
	llcUndef llcKind = iota
	llcDef
	llcEntry
	llcSP
	// llcAddr: an address of the laid-out object (llvmObject), c: a
	// symbol's (or within one), or the 4 KiB page holding one (AArch64's
	// adrp), which only an address computation reads.
	llcAddr
	// llcTP: the thread pointer (AArch64's TPIDR_EL0), whose words are
	// the thread's arena pointer and end.
	llcTP
	// llcRev: the location's VReg holds x, the location AArch64's rbit
	// of x, which only clz reads (as ctz of x); llcCnt: its VReg holds
	// x, the location the per-byte bit counts of x (cnt v.8b), which
	// only addv reads (as popcount of x).
	llcRev
	llcCnt
)

// llcVal is what a location holds.
type llcVal struct {
	kind llcKind
	// llcDef: the low bits bits of the location's VReg are the value's
	// (all 64 unless a byte or word register was written over an
	// undefined one); with all 64, lz leading bits are known zero and,
	// when known, the value is c.
	bits  uint8
	lz    uint8
	known bool
	c     uint64
	// llcEntry: the entry value of register reg (-1: the return address).
	// llcAddr: the address is c; reg 1 marks adrp's page, which only
	// its :lo12: offset completes.
	reg int8
	// llcSP: the entry stack pointer plus off.
	off int64
}

func llcConst(c uint64) llcVal {
	return llcVal{kind: llcDef, bits: 64, lz: uint8(bits.LeadingZeros64(c)), known: true, c: c}
}

func llcWord(lz int) llcVal { return llcVal{kind: llcDef, bits: 64, lz: uint8(max(0, min(lz, 64)))} }

var llcAny = llcWord(0)

func (v llcVal) word() bool { return v.kind == llcDef && v.bits == 64 }

func joinLLCVal(a, b llcVal) llcVal {
	if a.kind != b.kind {
		return llcVal{}
	}
	switch a.kind {
	case llcDef:
		out := llcVal{kind: llcDef, bits: min(a.bits, b.bits), lz: min(a.lz, b.lz)}
		if a.known && b.known && a.c == b.c {
			out.known, out.c = true, a.c
		}
		return out
	case llcEntry:
		if a.reg == b.reg {
			return a
		}
	case llcSP:
		if a.off == b.off {
			return a
		}
	case llcAddr:
		if a.c == b.c {
			return a
		}
	case llcTP, llcRev, llcCnt:
		return a
	}
	return llcVal{}
}

// The flags' producers: F0 and F1 hold the operands (or the result) as
// documented, zero-extended from the operation's size.
type llcFlagKind uint8

const (
	flagsNone  llcFlagKind = iota
	flagsSub               // F0 − F1 (cmp, sub)
	flagsAdd               // F0 + F1
	flagsLogic             // result F0; CF = OF = 0 (test, and, or, xor)
	flagsInc               // F0 + 1, CF unchanged
	flagsDec               // F0 − 1, CF unchanged
	flagsNeg               // 0 − F0
	flagsUcomi             // ucomisd F0, F1
	flagsShift             // result F0: only ZF and SF
	flagsZero              // only ZF: F0 = 0 (bsr, bsf)
	flagsBit               // only CF: F0 (0 or 1, bt)
)

type llcFlags struct {
	kind     llcFlagKind
	size     uint8
	lz0, lz1 uint8
	// known1: F1 is the constant c1 on every path.
	known1 bool
	c1     uint64
	// AArch64's conditional compare (ccmp, ccmn): the flags are F0 and
	// F1's when the 0/1 value at llaPass is 1, else the constant nzcv.
	ccmp bool
	nzcv uint8
}

// llcState is the machine state before an instruction.
type llcState struct {
	sp    int64 // the stack pointer: entry stack pointer + sp
	regs  [llcLocs]llcVal
	slots map[int64]llcVal // stack words by offset from the entry stack pointer
	flags llcFlags
	vtype llcVType // RISC-V's vector type and length (mclift_llvm_rv64_vector.go)
}

func (s *llcState) clone() *llcState {
	c := *s
	c.slots = make(map[int64]llcVal, len(s.slots))
	for k, v := range s.slots {
		c.slots[k] = v
	}
	return &c
}

// join merges in into s and reports whether s changed.
func (s *llcState) join(in *llcState) (bool, error) {
	if s.sp != in.sp {
		return false, fmt.Errorf("stack pointer differs at a join (%d, %d)", s.sp, in.sp)
	}
	changed := false
	for i := range s.regs {
		if j := joinLLCVal(s.regs[i], in.regs[i]); j != s.regs[i] {
			s.regs[i], changed = j, true
		}
	}
	for k, v := range s.slots {
		if j := joinLLCVal(v, in.slots[k]); j != v {
			changed = true
			if j.kind == llcUndef {
				delete(s.slots, k)
			} else {
				s.slots[k] = j
			}
		}
	}
	if s.vtype != in.vtype && s.vtype.known {
		s.vtype, changed = llcVType{}, true
	}
	if s.flags != in.flags && s.flags.kind != flagsNone {
		if s.flags.kind == in.flags.kind && s.flags.size == in.flags.size {
			f := s.flags
			f.lz0, f.lz1 = min(f.lz0, in.flags.lz0), min(f.lz1, in.flags.lz1)
			f.known1 = f.known1 && in.flags.known1 && f.c1 == in.flags.c1
			changed = changed || f != s.flags
			s.flags = f
		} else {
			s.flags, changed = llcFlags{}, true
		}
	}
	return changed, nil
}

type llcBlock struct {
	start, end int // instructions [start, end)
	in         *llcState
}

// llcLift is the state of lifting one function of llc's code that does
// not depend on the target.
type llcLift struct {
	o     *llvmObject
	m     *Module
	fn    *Function
	sym   *llvmSym
	names map[uint64]string // MIR functions by address
	data  *llvmData
	// blocks by first instruction; order lists their starts by address.
	blocks map[int]*llcBlock
	order  []int
	slots  map[int64]int // stack word offset → slot number
	temp   int
	out    []Inst
	// block lifts a block's instructions from a state into out and
	// returns its terminator; entry is the state at the function's entry.
	block func(b *llcBlock, st *llcState) (Term, error)
	entry *llcState
	// params places each parameter: a register location, or (negative)
	// stack word −(loc+1) of the stack arguments, which start argBase
	// bytes above the entry stack pointer.
	params  []int
	argBase int64
	// argTop is the end of the stack arguments' area above the entry
	// stack pointer: no store reaches it; redZone the bytes below the
	// stack pointer a store may write, which no signal handler
	// overwrites.
	argTop, redZone int64
	// indirect is the signature of the function's indirect calls, when
	// the MIR's are all of one.
	indirect string
	// pops is the bytes of stack arguments the function frees on return
	// (0 for the entry, a C function); jumped holds the lifted blocks a
	// tail jump ends, tailJumped whether the block being lifted is one
	// (checkTailJumps).
	pops       int64
	jumped     map[string]bool
	tailJumped bool
}

// newLLCLift starts lifting fn at symbol s.
func newLLCLift(o *llvmObject, m *Module, fn *Function, s *llvmSym, names map[uint64]string, data *llvmData) llcLift {
	l := llcLift{o: o, m: m, fn: fn, sym: s, names: names, data: data, blocks: map[int]*llcBlock{}, slots: map[int64]int{}}
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			if inst.Op == OpCallIndirect {
				if l.indirect != "" && l.indirect != inst.Target {
					l.indirect = "\x00"
				} else if l.indirect == "" {
					l.indirect = inst.Target
				}
			}
		}
	}
	return l
}

// paramSlot is the stack offset of the stack parameter at loc (< 0).
func (l *llcLift) paramSlot(loc int) int64 { return l.argBase + int64(8*(-1-loc)) }

// splitAt cuts n instructions into blocks starting at starts (which
// holds 0).
func (l *llcLift) splitAt(starts map[int]bool, n int) {
	for k := range starts {
		l.order = append(l.order, k)
	}
	slices.Sort(l.order)
	for i, k := range l.order {
		end := n
		if i+1 < len(l.order) {
			end = l.order[i+1]
		}
		l.blocks[k] = &llcBlock{start: k, end: end}
	}
}

// lift runs the fixpoint and lifts the function from it, checking that
// its tail calls are jumps (all but the entry's, a C function).
func (l *llcLift) lift() (*Function, error) {
	if err := l.fixpoint(); err != nil {
		return nil, err
	}
	lifted, err := l.emitFunction()
	if err != nil {
		return nil, err
	}
	if l.fn.Name != l.m.Entry {
		if err := checkTailJumps(lifted, l.jumped); err != nil {
			return nil, err
		}
	}
	return lifted, nil
}

func (l *llcLift) inside(a uint64) bool { return a >= l.sym.addr && a < l.sym.addr+l.sym.size }

// symbolAt names the function symbol starting at a.
func (l *llcLift) symbolAt(a uint64) string {
	for i := range l.o.syms {
		if s := &l.o.syms[i]; s.fn && s.addr == a {
			return s.name
		}
	}
	return ""
}

func llcLabel(k int) string { return fmt.Sprintf("x%d", k) }

// fixpoint computes every reachable block's entry state.
func (l *llcLift) fixpoint() error {
	l.blocks[0].in = l.entry
	work := []int{0}
	queued := map[int]bool{0: true}
	for steps := 0; len(work) > 0; steps++ {
		if steps > 64*len(l.blocks)+1024 {
			return fmt.Errorf("frame analysis does not converge")
		}
		k := work[0]
		work = work[1:]
		queued[k] = false
		b := l.blocks[k]
		st := b.in.clone()
		l.out = l.out[:0]
		term, err := l.block(b, st)
		if err != nil {
			return err
		}
		for _, succ := range successorLabels(&term) {
			j, err := strconv.Atoi(succ[1:])
			if err != nil {
				return err
			}
			nb := l.blocks[j]
			changed := false
			if nb.in == nil {
				nb.in, changed = st.clone(), true
			} else if changed, err = nb.in.join(st); err != nil {
				return err
			}
			if changed && !queued[j] {
				work = append(work, j)
				queued[j] = true
			}
		}
	}
	return nil
}

// emitFunction lifts every reachable block from its fixpoint state.
func (l *llcLift) emitFunction() (*Function, error) {
	out := &Function{Name: l.fn.Name, Params: l.fn.Params, Result: l.fn.Result}
	entry := Block{Label: liftEntry, Term: Term{Kind: TermBranch, Then: llcLabel(0)}}
	for i, loc := range l.params {
		dst := regValue(loc)
		if loc < 0 {
			dst = l.slotValue(l.paramSlot(loc))
		}
		entry.Insts = append(entry.Insts, Inst{Op: OpLoadParam, Dst: dst, B: immediate(uint64(i))})
	}
	out.Blocks = append(out.Blocks, entry)
	l.temp = 0
	for _, k := range l.order {
		b := l.blocks[k]
		if b.in == nil {
			continue
		}
		l.out, l.tailJumped = nil, false
		term, err := l.block(b, b.in.clone())
		if err != nil {
			return nil, err
		}
		if l.tailJumped {
			if l.jumped == nil {
				l.jumped = map[string]bool{}
			}
			l.jumped[llcLabel(k)] = true
		}
		out.Blocks = append(out.Blocks, Block{Label: llcLabel(k), Insts: l.out, Term: term})
	}
	return out, nil
}

func (l *llcLift) newTemp() Value {
	l.temp++
	return regValue(llcTemp0 + l.temp)
}

func (l *llcLift) emit(inst Inst) { l.out = append(l.out, inst) }

// op emits dst = a op b into a temporary.
func (l *llcLift) op(op Opcode, a, b Value) Value {
	t := l.newTemp()
	l.emit(Inst{Op: op, Dst: t, A: a, B: b})
	return t
}

func (l *llcLift) slotValue(off int64) Value {
	n, ok := l.slots[off]
	if !ok {
		n = len(l.slots)
		l.slots[off] = n
	}
	return regValue(llcSlot0 + n)
}

func mask(size int) uint64 {
	if size >= 64 {
		return ^uint64(0)
	}
	return 1<<uint(size) - 1
}

// truncate is v's low size bits, known to have lz leading zeros.
func (l *llcLift) truncate(v Value, lz, size int) (Value, int) {
	if size >= 64 || lz >= 64-size {
		return v, lz
	}
	if v.Kind == Immediate {
		return immediate(v.Imm & mask(size)), max(lz, 64-size)
	}
	return l.op(OpAnd, v, immediate(mask(size))), 64 - size
}

// signExtend is the low size bits of v, sign-extended.
func (l *llcLift) signExtend(v Value, lz, size int) Value {
	if size >= 64 || lz > 64-size {
		return v
	}
	if v.Kind == Immediate {
		s := uint(64 - size)
		return immediate(uint64(int64(v.Imm<<s) >> s))
	}
	s := immediate(uint64(64 - size))
	return l.op(OpSar, l.op(OpShl, v, s), s)
}

// llcMem is a memory operand resolved: a stack word, a global, or an
// address the lifted function computes, base + index·scale + disp.
type llcMem struct {
	// arena: the thread's arena pointer, %fs:0 (x86-64) or the word at
	// the thread pointer (AArch64).
	arena    bool
	stack    bool
	off      int64  // stack: offset from the entry stack pointer
	global   uint64 // PC-relative: the address
	isGlobal bool
	base     Value // computed: an immediate 0 without a base register
	index    Value
	indexed  bool
	scale    uint8
	disp     int64
}

// offset is index·scale + disp, the bytes from the base.
func (l *llcLift) offset(m llcMem) Value {
	if !m.indexed {
		return immediate(uint64(m.disp))
	}
	off := m.index
	if m.scale > 1 {
		off = l.op(OpShl, off, immediate(uint64(bits.TrailingZeros8(m.scale))))
	}
	if m.disp != 0 {
		off = l.op(OpAdd, off, immediate(uint64(m.disp)))
	}
	return off
}

// word is the word access of a computed address as OpLoad's base and
// word index: base + 8·index, keeping the base register the base.
func (l *llcLift) word(m llcMem) (Value, Value) {
	switch {
	case !m.indexed && m.disp%8 == 0:
		return m.base, immediate(uint64(m.disp / 8))
	case m.indexed && m.scale == 8 && m.disp%8 == 0:
		if m.disp == 0 {
			return m.base, m.index
		}
		return m.base, l.op(OpAdd, m.index, immediate(uint64(m.disp/8)))
	case m.base.Kind == Immediate && m.base.Imm == 0:
		return l.offset(m), immediate(0)
	}
	return l.op(OpAdd, m.base, l.offset(m)), immediate(0)
}

// byteAddr is the byte access of a computed address as OpLoadByte's base
// and byte index.
func (l *llcLift) byteAddr(m llcMem) (Value, Value) {
	return m.base, l.offset(m)
}

// llcGlobal classifies a global address of the module's data.
type llcGlobal struct {
	sym   *llvmSym
	delta uint64 // from the symbol's start
}

func (l *llcLift) global(a uint64) (llcGlobal, bool) {
	s, ok := l.o.object(a)
	if !ok {
		return llcGlobal{}, false
	}
	return llcGlobal{sym: s, delta: a - s.addr}, true
}

// dataAddr emits the address of byte delta of the module's data symbol
// s (hi.rodata or hi.bss) as OpDataAddr of the item holding it.
func (l *llcLift) dataAddr(g llcGlobal) (Value, error) {
	m, err := l.dataMem(g)
	if err != nil || m.disp == 0 {
		return m.base, err
	}
	return l.op(OpAdd, m.base, immediate(uint64(m.disp))), nil
}

// dataMem is byte delta of the module's data symbol g.sym as an access
// of the item holding it: the item's OpDataAddr plus a displacement.
func (l *llcLift) dataMem(g llcGlobal) (llcMem, error) {
	items := l.data.consts
	if g.sym == l.data.bss {
		items = l.data.static
	} else if g.sym != l.data.rodata {
		return llcMem{}, fmt.Errorf("address of %s", g.sym.name)
	}
	item, ok := dataItem(items, int(g.delta))
	if !ok {
		return llcMem{}, fmt.Errorf("address %s+%d is no data item", g.sym.name, g.delta)
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpDataAddr, Dst: t, Target: item.Name})
	return llcMem{base: t, disp: int64(g.delta) - int64(item.Offset)}, nil
}

// load reads n bytes (1 or 8) at m, zero-extended.
func (l *llcLift) load(st *llcState, m llcMem, n int) (Value, llcVal, error) {
	switch {
	case m.arena:
		if n != 8 {
			return Value{}, llcVal{}, fmt.Errorf("%d-byte access of the arena pointer", n)
		}
		t := l.newTemp()
		l.emit(Inst{Op: OpHeapMark, Dst: t})
		return t, llcAny, nil
	case m.stack && n == 1:
		// A byte the function stored alone (stackByte) or a byte of a
		// stack word.
		if v, ok := st.slots[m.off]; ok && v.kind == llcDef && v.bits >= 8 {
			if v.bits == 8 {
				return l.slotValue(m.off), llcWord(56), nil
			}
			return l.op(OpAnd, l.slotValue(m.off), immediate(0xff)), llcWord(56), nil
		}
		k := (m.off%8 + 8) % 8
		if v, ok := st.slots[m.off-k]; ok && v.word() {
			return l.op(OpAnd, l.op(OpSar, l.slotValue(m.off-k), immediate(uint64(8*k))), immediate(0xff)), llcWord(56), nil
		}
		return Value{}, llcVal{}, fmt.Errorf("stack byte %d holds no lifted value", m.off)
	case m.stack:
		if n != 8 || m.off%8 != 0 {
			return Value{}, llcVal{}, fmt.Errorf("%d-byte stack access at %d", n, m.off)
		}
		v, ok := st.slots[m.off]
		if !ok || !v.word() {
			return Value{}, llcVal{}, fmt.Errorf("stack word %d holds no lifted value", m.off)
		}
		return l.slotValue(m.off), v, nil
	case m.isGlobal:
		if b, ok := l.o.bytesAt(m.global, n); ok && !l.o.sections[l.sectionIndex(m.global)].write {
			var v uint64
			for i := n - 1; i >= 0; i-- {
				v = v<<8 | uint64(b[i])
			}
			return immediate(v), llcConst(v), nil
		}
		g, ok := l.global(m.global)
		if !ok {
			return Value{}, llcVal{}, fmt.Errorf("load of %#x", m.global)
		}
		switch {
		case n == 8 && g.sym == l.data.args && g.delta == 0:
			t := l.newTemp()
			l.emit(Inst{Op: OpArgv, Dst: t})
			return t, llcAny, nil
		case n == 8 && g.sym == l.data.ptr && g.delta == 0:
			t := l.newTemp()
			l.emit(Inst{Op: OpHeapMark, Dst: t})
			return t, llcAny, nil
		case g.sym == l.data.bss:
			dm, err := l.dataMem(g)
			if err != nil {
				return Value{}, llcVal{}, err
			}
			return l.load(st, dm, n)
		}
		return Value{}, llcVal{}, fmt.Errorf("load of %s+%d", g.sym.name, g.delta)
	}
	t := l.newTemp()
	switch n {
	case 1:
		a, b := l.byteAddr(m)
		l.emit(Inst{Op: OpLoadByte, Dst: t, A: a, B: b})
		return t, llcWord(56), nil
	case 8:
		a, b := l.word(m)
		l.emit(Inst{Op: OpLoad, Dst: t, A: a, B: b})
		return t, llcAny, nil
	case 2, 4:
		// Bytes k..k+n−1 of the word at disp − k, k = disp mod 8 (the
		// MIR's word llc narrowed the load of): its value shifted down
		// by 8k and masked to n bytes, little-endian.
		k := (m.disp%8 + 8) % 8
		if k+int64(n) > 8 || m.indexed && m.scale != 8 {
			return Value{}, llcVal{}, fmt.Errorf("%d-byte load at %+d", n, m.disp)
		}
		m.disp -= k
		a, b := l.word(m)
		l.emit(Inst{Op: OpLoad, Dst: t, A: a, B: b})
		v := t
		if k > 0 {
			v = l.op(OpSar, v, immediate(uint64(8*k)))
		}
		return l.op(OpAnd, v, immediate(mask(8*n))), llcWord(64 - 8*n), nil
	}
	return Value{}, llcVal{}, fmt.Errorf("%d-byte load", n)
}

func (l *llcLift) sectionIndex(a uint64) int { return int(a/llvmSectionSpan) - 1 }

// store writes v's low n bytes (1 or 8) at m.
func (l *llcLift) store(st *llcState, m llcMem, n int, v Value, info llcVal) error {
	switch {
	case m.arena:
		if n != 8 || !info.word() {
			return fmt.Errorf("arena pointer set to no lifted word")
		}
		l.emit(Inst{Op: OpHeapReset, A: v})
		return nil
	case m.stack:
		if n != 8 && n != 1 || n == 8 && m.off%8 != 0 {
			return fmt.Errorf("%d-byte stack access at %d", n, m.off)
		}
		if m.off+int64(n) > l.argTop {
			return fmt.Errorf("store above the stack arguments at entry (%d)", m.off)
		}
		if m.off < st.sp-l.redZone {
			return fmt.Errorf("store below the red zone (%d)", m.off)
		}
		if n == 1 {
			return l.stackByte(st, m.off, v, info)
		}
		clearStackBytes(st, m.off)
		if info.kind == llcDef {
			l.emit(Inst{Op: OpMov, Dst: l.slotValue(m.off), A: v})
		}
		st.slots[m.off] = info
		return nil
	case m.isGlobal:
		g, ok := l.global(m.global)
		if !ok {
			return fmt.Errorf("store to %#x", m.global)
		}
		if !info.word() {
			return fmt.Errorf("store of a value not lifted")
		}
		switch {
		case n == 8 && g.sym == l.data.ptr && g.delta == 0:
			l.emit(Inst{Op: OpHeapReset, A: v})
			return nil
		case g.sym == l.data.bss:
			dm, err := l.dataMem(g)
			if err != nil {
				return err
			}
			return l.store(st, dm, n, v, info)
		}
		return fmt.Errorf("store to %s+%d", g.sym.name, g.delta)
	}
	if !info.word() {
		return fmt.Errorf("store of a value not lifted")
	}
	switch n {
	case 1:
		a, b := l.byteAddr(m)
		l.emit(Inst{Op: OpStoreByte, A: a, B: b, C: v})
		return nil
	case 8:
		a, b := l.word(m)
		l.emit(Inst{Op: OpStore, A: a, B: b, C: v})
		return nil
	}
	return fmt.Errorf("%d-byte store", n)
}

// stackByte stores v's low byte at stack offset off. Into a stack word
// holding a lifted value it is merged, the word's other bytes kept;
// otherwise the slot keyed by off itself holds the byte alone (its info
// 8 bits wide: a word read there knows only its low byte), which byte
// loads at off read (load) and a word store over it forgets
// (clearStackBytes). The word containing off then no longer holds a
// lifted value.
func (l *llcLift) stackByte(st *llcState, off int64, v Value, info llcVal) error {
	k := (off%8 + 8) % 8
	if w, ok := st.slots[off-k]; ok && w.word() {
		if info.kind != llcDef || info.bits < 8 {
			return fmt.Errorf("stack byte %d set to no lifted value", off)
		}
		keep := l.op(OpAnd, l.slotValue(off-k), immediate(^(uint64(0xff) << (8 * k))))
		b := l.op(OpShl, l.op(OpAnd, v, immediate(0xff)), immediate(uint64(8*k)))
		l.emit(Inst{Op: OpMov, Dst: l.slotValue(off - k), A: l.op(OpOr, keep, b)})
		lz := 0
		if k < 7 {
			lz = min(int(w.lz), 56-8*int(k))
		}
		st.slots[off-k] = llcWord(lz)
		return nil
	}
	if k != 0 {
		delete(st.slots, off-k)
	}
	if info.kind != llcDef || info.bits < 8 {
		delete(st.slots, off)
		return nil
	}
	l.emit(Inst{Op: OpMov, Dst: l.slotValue(off), A: l.op(OpAnd, v, immediate(0xff))})
	st.slots[off] = llcVal{kind: llcDef, bits: 8}
	return nil
}

// clearStackBytes forgets the bytes stored alone (stackByte) within the
// stack word at off, which a word store overwrites.
func clearStackBytes(st *llcState, off int64) {
	for j := int64(1); j < 8; j++ {
		delete(st.slots, off+j)
	}
}

// llcCond is a condition: the signed comparison cmp of a and b, or
// (cmp = CondNZ) the 0/1 value a.
type llcCond struct {
	cmp  Cond
	a, b Value
}

// boolean is c as a 0/1 value.
func (l *llcLift) boolean(c llcCond) Value {
	if c.cmp == CondNZ {
		return c.a
	}
	ops := map[Cond]Opcode{CondEq: OpSetEq, CondNe: OpSetNe, CondLt: OpSetLt, CondLe: OpSetLe, CondGt: OpSetGt, CondGe: OpSetGe}
	return l.op(ops[c.cmp], c.a, c.b)
}

func (l *llcLift) not(v Value) Value { return l.op(OpXor, v, immediate(1)) }

func negate(c Cond) Cond {
	switch c {
	case CondEq:
		return CondNe
	case CondNe:
		return CondEq
	case CondLt:
		return CondGe
	case CondGe:
		return CondLt
	case CondLe:
		return CondGt
	}
	return CondLe
}

// faultValue is the exit value of a machine fault (ud2, a reachable
// trap): a function address no MIR function has, so no MIR outcome
// equals it.
const faultName = "\x00fault"

func (l *llcLift) fault() Term {
	t := l.newTemp()
	l.emit(Inst{Op: OpFuncAddr, Dst: t, Target: faultName})
	return Term{Kind: TermExit, Value: t}
}

// sameValue reports whether registers a and b hold one value at the
// end of the instructions lifted so far in the current block: one was
// last written as a copy of the other, which was not written after, or
// both as copies of one source neither the source nor they were
// written after.
func (l *llcLift) sameValue(a, b int) bool {
	if a == b {
		return true
	}
	last := func(r int) int {
		for k := len(l.out) - 1; k >= 0; k-- {
			if d := l.out[k].Dst; d.Kind == VReg && d.ID == r {
				return k
			}
		}
		return -1
	}
	ka, kb := last(a), last(b)
	copyOf := func(k, r int) bool {
		in := &l.out[k]
		return in.Op == OpMov && in.A.Kind == VReg && in.A.ID == r
	}
	// A copy of a register not written after it (in this block or not
	// at all): a loop's block copies a value set before the loop.
	if ka > kb && copyOf(ka, b) || kb > ka && copyOf(kb, a) {
		return true
	}
	if ka < 0 || kb < 0 {
		return false
	}
	ia, ib := &l.out[ka], &l.out[kb]
	switch {
	case ia.Op == OpMov && ib.Op == OpMov && ia.A == ib.A:
		if ia.A.Kind != VReg {
			return true // one constant
		}
		src := ia.A.ID
		return last(src) < min(ka, kb)
	}
	return false
}

// lshr is a's logical right shift by n (0 < n < 64): the arithmetic
// shift with the copies of the sign masked off, as the vector expansion
// writes it (vectorExpansion.lshr).
func (l *llcLift) lshr(a Value, n uint64) Value {
	return l.op(OpAnd, l.op(OpSar, a, immediate(n)), immediate(1<<(64-n)-1))
}
