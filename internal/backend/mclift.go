package backend

import (
	"fmt"
	"slices"
	"sort"
	"strconv"

	"golang.org/x/arch/x86/x86asm"

	"hilang/internal/vg"
)

// Machine-code translation validation, level 2: the decoded machine code
// of a function is lifted back into allocated MIR over its machine
// registers (colors), one block per machine basic block, and its value
// graph (valueGraphAllocated) is proved equal to the allocated MIR's.
// Each decoded instruction is lifted by its architectural semantics
// alone (never by the encoder's intent); an instruction outside the
// lifted subset fails the lift, and the function keeps the level-1
// check.

// liftMachine adds fn's decoded machine code to g as a value graph with
// the same vocabulary and register/world model as valueGraphAllocated,
// so vg.Prove can compare it with the allocated MIR. starts names call
// targets. The x86 lifter may compact insts in place.
func liftMachine(g *vg.Graph, target Target, insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (root int32, ok bool) {
	fn, err := liftFunction(target, insts, fm, starts, rf)
	if err != nil {
		return 0, false
	}
	return valueGraphAllocated(g, fn, rf, target)
}

// liftFunction lifts fm's decoded instructions, or explains why not.
func liftFunction(target Target, insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	if len(insts) == 0 {
		return nil, fmt.Errorf("no instructions")
	}
	switch target {
	case X86_64, "":
		return liftX86(insts, fm, starts, rf)
	case AArch64:
		return liftArm64(insts, fm, starts, rf)
	case RISCV64:
		return liftRiscv64(insts, fm, starts, rf)
	case BPF:
		return liftBPF(insts, fm, starts, rf)
	}
	return nil, fmt.Errorf("no lifter for %s", target)
}

// liftCallArgs is the argument list of a lifted call to name: the color
// each register parameter of sig is passed in, and for each stack
// parameter (word k of the outgoing area) the value stack(k) reports the
// caller's code stored there before the call. stack is nil for a lifter
// without an outgoing area.
func liftCallArgs(rf *regFile, name string, sig Signature, stack func(k int) (Value, bool)) ([]Value, error) {
	if sig.C != nil {
		// A C call's arena synchronization and result stores are not
		// lifted: the function keeps the level-1 check.
		return nil, fmt.Errorf("call to %s by the C ABI", name)
	}
	var buf [16]int
	locs := rf.argLocs(buf[:0], sig)
	args := make([]Value, len(locs))
	for i, loc := range locs {
		if loc >= 0 {
			args[i] = regValue(loc)
			continue
		}
		var ok bool
		if stack != nil {
			args[i], ok = stack(-1 - loc)
		}
		if !ok {
			return nil, fmt.Errorf("call to %s with stack word %d not stored before it", name, -1-loc)
		}
	}
	return args, nil
}

// liftTemp0 is the first virtual register a lifter uses for temporaries;
// colors and other machine registers (their hardware numbers) stay below it.
const liftTemp0 = 1 << 10

// liftEntry is the label of a lifted function's entry block, which reads
// the register parameters (the ABI's argument registers) and continues
// at the first machine block.
const liftEntry = "entry"

// liftedFunction fills the reserved entry block and compacts the reachable
// machine blocks in place: the entry reads each register parameter (locs
// from regFile.argLocs; the entry function has none) into its color. A
// lift error only matters for a reachable block. No jump can target the
// first machine block: its prologue runs once. The lifted code must make
// its tail calls as jumps (checkTailJumps): out marks the calls lifted
// from them.
func liftedFunction(fm FuncMap, locs []int, blocks []Block, errs []error, out *liftOutput) (*Function, error) {
	entry := &blocks[0]
	entry.Label = liftEntry
	entry.Term = Term{Kind: TermBranch, Then: blocks[1].Label}
	for i, loc := range locs {
		if loc >= 0 {
			entry.Insts = append(entry.Insts, Inst{Op: OpLoadParam, Dst: regValue(loc), B: immediate(uint64(i))})
		}
	}
	index := make(map[string]int, len(blocks)-1)
	for i := 1; i < len(blocks); i++ {
		index[blocks[i].Label] = i
	}
	reached := make([]bool, len(blocks))
	stack := []int{1}
	reached[1] = true
	for len(stack) > 0 {
		at := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if errs[at] != nil {
			return nil, errs[at]
		}
		b := &blocks[at]
		var succ []string
		switch b.Term.Kind {
		case TermBranch:
			succ = []string{b.Term.Then}
		case TermIf:
			succ = []string{b.Term.Then, b.Term.Else}
		}
		for _, l := range succ {
			i, ok := index[l]
			if !ok {
				return nil, fmt.Errorf("branch to unknown block %s", l)
			}
			if i == 1 {
				return nil, fmt.Errorf("branch to the function start")
			}
			if !reached[i] {
				reached[i] = true
				stack = append(stack, i)
			}
		}
	}
	write := 1
	for i := 1; i < len(blocks); i++ {
		if reached[i] {
			blocks[write] = blocks[i]
			write++
		}
	}
	clear(blocks[write:])
	fn := &Function{Name: fm.Name, Params: fm.Sig.Params, Result: fm.Sig.Result, Facts: Facts{}, Blocks: blocks[:write:write]}
	if !fm.Entry && fm.Sig.C == nil && !out.boundedCalls {
		// A function C calls returns to C, which its tail calls do too.
		if err := checkTailJumps(fn, out.jumped); err != nil {
			return nil, err
		}
	}
	return fn, nil
}

// liftOutput accumulates the whole function in one arena. Empty or
// unsupported blocks that emit nothing need no instruction storage.
// jumps indexes the calls in insts lifted from tail jumps, and jumped
// holds the labels of the blocks they end once liftedBlocks published
// them.
type liftOutput struct {
	insts   []Inst
	reserve int
	jumps   []int
	jumped  map[string]bool
	// boundedCalls: the target bounds the depth of calls (eBPF: no
	// cycle, at most 8 frames, checked before encoding and again by the
	// kernel verifier), so a tail call left a call keeps the stack
	// bounded; the tail calls that recur are jumps within one function
	// (bpfTailCalls).
	boundedCalls bool
}

func (out *liftOutput) emit(inst Inst) {
	if out.insts == nil {
		out.insts = make([]Inst, 0, out.reserve)
	}
	out.insts = append(out.insts, inst)
}

// tailJump marks the call just emitted as a tail jump's.
func (out *liftOutput) tailJump() { out.jumps = append(out.jumps, len(out.insts)-1) }

// liftedBlocks starts the first block after the prologue, and reserves
// position zero for the synthetic entry created by liftedFunction.
func liftedBlocks(insts []machineInst, leaders []int, body int, out *liftOutput, lift func([]machineInst, string) (Term, error)) ([]Block, []error, error) {
	blocks := make([]Block, len(leaders)+1)
	errs := make([]error, len(blocks))
	var inline [32]int
	ends := inline[:min(len(leaders), len(inline))]
	if len(leaders) > len(inline) {
		ends = make([]int, len(leaders))
	}
	out.reserve = len(insts) - body
	label := liftLabel(insts[0].at)
	for k, first := range leaders {
		last := len(insts)
		if k+1 < len(leaders) {
			last = leaders[k+1]
		}
		next := ""
		if last < len(insts) {
			next = liftLabel(insts[last].at)
		}
		start := first
		if k == 0 {
			if body > last {
				return nil, nil, fmt.Errorf("a block starts inside the prologue")
			}
			start = body
		}
		startInst := len(out.insts)
		term, err := lift(insts[start:last], next)
		if err != nil {
			clear(out.insts[startInst:])
			out.insts = out.insts[:startInst]
			out.jumps = slices.DeleteFunc(out.jumps, func(i int) bool { return i >= startInst })
		}
		blocks[k+1] = Block{Label: label, Term: term}
		errs[k+1], ends[k] = err, len(out.insts)
		label = next
	}
	// Publish slices only after the arena has stopped growing. Limit
	// each block's capacity so an append cannot overwrite its neighbor.
	start := 0
	for i, end := range ends {
		if end != start {
			blocks[i+1].Insts = out.insts[start:end:end]
		}
		if end > start && slices.Contains(out.jumps, end-1) {
			if out.jumped == nil {
				out.jumped = map[string]bool{}
			}
			out.jumped[blocks[i+1].Label] = true
		}
		start = end
	}
	return blocks, errs, nil
}

// machineBlocks splits insts into basic blocks: leaders are the function
// start, the block starts, the jump targets inside the function and the
// instructions after a jump or a block-ending instruction (ends). It
// returns the leaders' instruction indices in order.
func machineBlocks(insts []machineInst, fm FuncMap, ends func(*machineInst) bool) ([]int, error) {
	index := func(at int) int {
		i := sort.Search(len(insts), func(i int) bool { return insts[i].at >= at })
		if i < len(insts) && insts[i].at == at {
			return i
		}
		return -1
	}
	leaders := newBitset(len(insts))
	leaders.set(0)
	for _, b := range fm.BlockStarts {
		if i := index(b); i >= 0 {
			leaders.set(i)
		}
	}
	for i := range insts {
		mi := &insts[i]
		if mi.hasTo && !mi.call && mi.target >= fm.Start && mi.target < fm.End {
			t := index(mi.target)
			if t < 0 {
				return nil, fmt.Errorf("branch at %#x into an instruction", mi.at)
			}
			leaders.set(t)
		}
		if ends(mi) && i+1 < len(insts) {
			leaders.set(i + 1)
		}
	}
	out := make([]int, 0, leaders.count())
	leaders.forEach(func(i int) { out = append(out, i) })
	return out, nil
}

func liftLabel(at int) string {
	var buf [18]byte // prefix, optional sign, and 16 hex digits
	buf[0] = 'm'
	return string(strconv.AppendInt(buf[:1], int64(at), 16))
}

// x86Lifter lifts one function's x86-64 code.
type x86Lifter struct {
	fm      FuncMap
	byStart map[int]*FuncMap
	rf      *regFile
	locs    []int // each parameter's location (regFile.argLocs)
	pushed  []int // callee-saved registers the prologue pushes, in order
	frame   int64 // bytes the prologue reserves below them
	temp    int
	liftOutput
	// Per-block facts about the current state, each invalidated when its
	// register is written: flags are the operands of the last cmp/test
	// (copied to temporaries), zero the registers xor-cleared, low the
	// registers whose low byte a setcc wrote with the 0/1 value low[r],
	// konst known constants, addr the registers holding base + 8·index
	// and sum those holding base + index computed by lea (operands
	// copied), cqo whether rdx holds rax's sign.
	flags *[2]Value
	zero  map[int]bool
	low   map[int]Value
	konst map[int]uint64
	addr  map[int][2]Value
	sum   map[int][2]Value
	cqo   bool
	// fcmp maps a register holding the all-ones or zero mask of a cmpsd
	// (or a copy of it) to the temporary holding the comparison's 0/1.
	fcmp map[int]Value
	// out is the outgoing area's words ([rsp + 8k] below the spill
	// slots) stored in this block.
	out outgoingArea
	// tail is the stack shuffle of the tail call ending the block, once
	// lifted up to its jump (tailShuffle), and unwound whether the block
	// freed the frame (epilogue).
	tail    *liftTail
	unwound bool
	// ovf indexes the lifted add, sub or mul whose overflow flag is
	// current (-1 when none); stubs are the starts of overflow exits
	// (mov edi, 74; mov eax, exit_group; syscall). A jo to a stub right
	// after the operation makes it the checked operation.
	ovf   int
	stubs map[int]bool
	// vectors are the encodings of fm.Vectors (x86VectorEncodings),
	// made on first use.
	vectors []x86VectorEncoding
}

func liftX86(insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	l := &x86Lifter{fm: fm, rf: rf, byStart: starts, temp: liftTemp0}
	if !fm.Entry {
		l.locs = rf.argLocs(nil, fm.Sig)
	}
	// Prologue: an endbr64 landing pad, pushes of callee-saved
	// registers, then the frame.
	body := 0
	if len(insts) > 0 && insts[0].endbr {
		body++
	}
	for body < len(insts) && insts[body].x86.Op == x86asm.PUSH {
		r, size, ok := x86AsmReg(insts[body].x86.Args[0])
		if !ok || size != 64 {
			return nil, fmt.Errorf("prologue push %v", insts[body].x86)
		}
		l.pushed = append(l.pushed, r)
		body++
	}
	if body < len(insts) && isRSPAdjust(&insts[body].x86, x86asm.SUB) {
		l.frame = int64(insts[body].x86.Args[1].(x86asm.Imm))
		body++
	}
	insts = l.collapseBuiltins(insts, body)
	l.stubs = overflowStubs(insts, fm, starts)
	ends := func(mi *machineInst) bool {
		switch mi.x86.Op {
		case x86asm.RET, x86asm.SYSCALL, x86asm.JMP:
			return true
		}
		return mi.hasTo && !mi.call
	}
	leaders, err := machineBlocks(insts, fm, ends)
	if err != nil {
		return nil, err
	}
	blocks, errs, err := liftedBlocks(insts, leaders, body, &l.liftOutput, l.block)
	if err != nil {
		return nil, err
	}
	return liftedFunction(fm, l.locs, blocks, errs, &l.liftOutput)
}

// overflowStubs finds the overflow exits of encode.go's checked
// arithmetic among insts.
func overflowStubs(insts []machineInst, fm FuncMap, starts map[int]*FuncMap) map[int]bool {
	stubs := map[int]bool{}
	for i := 0; i+1 < len(insts); i++ {
		m := &x86Match{insts: insts, at: i, ok: true}
		m.halt(fm, starts, overflowExitCode)
		if m.ok {
			stubs[insts[i].at] = true
		}
	}
	return stubs
}

// isHalt reports whether mi is freestanding code's jump to hi_halt.
func isHalt(fm FuncMap, mi *machineInst) bool {
	ext, ok := externCall(X86_64, fm, mi)
	return ok && ext.Symbol == rtHalt && mi.x86.Op == x86asm.JMP
}

// checkedOf is the checked form of a lifted add, sub or mul.
var checkedOf = map[Opcode]Opcode{OpAdd: OpAddChecked, OpSub: OpSubChecked, OpMul: OpMulChecked}

func isRSPAdjust(in *x86asm.Inst, op x86asm.Op) bool {
	if in.Op != op {
		return false
	}
	r, ok := in.Args[0].(x86asm.Reg)
	_, imm := in.Args[1].(x86asm.Imm)
	return ok && r == x86asm.RSP && imm
}

// x86AsmReg maps a general-purpose register to its color and width; the
// legacy high-byte registers are not lifted.
func x86AsmReg(a x86asm.Arg) (color, size int, ok bool) {
	r, isReg := a.(x86asm.Reg)
	switch {
	case !isReg:
	case r >= x86asm.RAX && r <= x86asm.R15:
		return int(r - x86asm.RAX), 64, true
	case r >= x86asm.EAX && r <= x86asm.R15L:
		return int(r - x86asm.EAX), 32, true
	case r >= x86asm.AL && r <= x86asm.BL:
		return int(r - x86asm.AL), 8, true
	case r >= x86asm.SPB && r <= x86asm.R15B:
		return int(r-x86asm.SPB) + 4, 8, true
	case r >= x86asm.X0 && r <= x86asm.X15:
		return 16 + int(r-x86asm.X0), 64, true
	}
	return 0, 0, false
}

// x86SyscallInfo maps Linux x86-64 syscall numbers emitted by OpSys to their
// canonical OpSys target name and the register indices holding its MIR operands
// (matching sys.go's linuxSys operand layout).
var x86SyscallInfo = map[uint64]struct {
	name string
	regs []int
}{
	0:   {sysRead, []int{x86RDI, x86RSI, x86RDX}},
	1:   {sysWrite, []int{x86RDI, x86RSI, x86RDX}},
	3:   {sysClose, []int{x86RDI}},
	237: {sysMbind, []int{x86RDI, x86RSI, x86R10}},
	271: {sysPoll, []int{x86RDI, x86RDX}},
	35:  {sysNanosleep, []int{x86RDI}},
	217: {sysGetdents, []int{x86RDI, x86RSI, x86RDX}},
	228: {sysClockGettime, []int{x86RDI, x86RSI}},
}

// x86Cond maps a condition-code suffix (of jcc, setcc, cmovcc) to its
// predicate; unsigned reports an unsigned comparison (below/above).
func x86Cond(op x86asm.Op) (c Cond, unsigned, ok bool) {
	switch op {
	case x86asm.JE, x86asm.SETE, x86asm.CMOVE:
		return CondEq, false, true
	case x86asm.JNE, x86asm.SETNE, x86asm.CMOVNE:
		return CondNe, false, true
	case x86asm.JL, x86asm.SETL, x86asm.CMOVL:
		return CondLt, false, true
	case x86asm.JLE, x86asm.SETLE, x86asm.CMOVLE:
		return CondLe, false, true
	case x86asm.JG, x86asm.SETG, x86asm.CMOVG:
		return CondGt, false, true
	case x86asm.JGE, x86asm.SETGE, x86asm.CMOVGE:
		return CondGe, false, true
	case x86asm.JB, x86asm.SETB, x86asm.CMOVB:
		return CondLt, true, true
	case x86asm.JBE, x86asm.SETBE, x86asm.CMOVBE:
		return CondLe, true, true
	case x86asm.JA, x86asm.SETA, x86asm.CMOVA:
		return CondGt, true, true
	case x86asm.JAE, x86asm.SETAE, x86asm.CMOVAE:
		return CondGe, true, true
	}
	return 0, false, false
}

// condition is the predicate of a condition-code suffix over the flags'
// operands; an unsigned comparison becomes the signed one of the
// operands with their sign bits flipped.
func (l *x86Lifter) condition(op x86asm.Op) (Cond, Value, Value, bool) {
	c, unsigned, ok := x86Cond(op)
	if !ok || l.flags == nil {
		return 0, Value{}, Value{}, false
	}
	a, b := l.flags[0], l.flags[1]
	if unsigned {
		flip := func(v Value) Value {
			if v.Kind == Immediate {
				return immediate(v.Imm ^ 1<<63)
			}
			t := l.newTemp()
			l.emit(Inst{Op: OpXor, Dst: t, A: v, B: immediate(1 << 63)})
			return t
		}
		a, b = flip(a), flip(b)
	}
	return c, a, b, true
}

func (l *x86Lifter) newTemp() Value {
	l.temp++
	return regValue(l.temp)
}

// wrote forgets the facts about color r after a write to it.
func (l *x86Lifter) wrote(r int) {
	delete(l.zero, r)
	delete(l.low, r)
	delete(l.konst, r)
	delete(l.addr, r)
	delete(l.sum, r)
	delete(l.fcmp, r)
	if r == x86RAX || r == x86RDX {
		l.cqo = false
	}
}

// copyOf is a temporary holding v's current value (v itself when it
// cannot change).
func (l *x86Lifter) copyOf(v Value) Value {
	if v.Kind == Immediate {
		return v
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpMov, Dst: t, A: v})
	return t
}

// location is a writable 64-bit operand: a register or a spill slot.
func (l *x86Lifter) location(a x86asm.Arg) (Value, error) {
	if r, size, ok := x86AsmReg(a); ok {
		if size != 64 || r == x86RSP {
			return Value{}, fmt.Errorf("register %v", a)
		}
		return regValue(r), nil
	}
	if m, ok := a.(x86asm.Mem); ok {
		return l.slot(m)
	}
	return Value{}, fmt.Errorf("operand %v", a)
}

// slot maps [rsp + disp] to its spill slot. The slots lie below the
// pushed registers and the return address, at rsp + frame and above,
// which no slot access may reach: the return would not reach the caller.
func (l *x86Lifter) slot(m x86asm.Mem) (Value, error) {
	off := m.Disp - int64(l.fm.SlotBase)
	if m.Segment != 0 || m.Base != x86asm.RSP || m.Index != 0 || off < 0 || off%8 != 0 || m.Disp+8 > l.frame {
		return Value{}, fmt.Errorf("memory operand %v", m)
	}
	return Value{Kind: StackSlot, ID: int(off)}, nil
}

// operand is a 64-bit source operand's value; incoming stack parameters
// and element loads (memElement) are read into temporaries.
func (l *x86Lifter) operand(a x86asm.Arg) (Value, error) {
	switch a := a.(type) {
	case x86asm.Imm:
		return immediate(uint64(int64(a))), nil
	case x86asm.Mem:
		if a.Segment == 0 && a.Base == x86asm.RSP && a.Index == 0 && !l.fm.Entry {
			// Above the return address: the stack parameters.
			if off := a.Disp - (l.frame + 8*int64(len(l.pushed)) + 8); off >= 0 && off%8 == 0 {
				if i := slices.Index(l.locs, -1-int(off/8)); i >= 0 {
					t := l.newTemp()
					l.emit(Inst{Op: OpLoadParam, Dst: t, B: immediate(uint64(i))})
					return t, nil
				}
			}
		}
		if base, ok := l.memElement(a); ok {
			t := l.newTemp()
			l.emit(Inst{Op: OpLoad, Dst: t, A: base[0], B: base[1]})
			return t, nil
		}
	}
	return l.location(a)
}

// memElement recognizes an element address: [r10] holding a lea-computed one,
// or the encoder's direct forms [base + 8·index] and [base + 8·k], word
// index of the block at base (base not rsp, whose operands are slots).
func (l *x86Lifter) memElement(m x86asm.Mem) ([2]Value, bool) {
	if m.Segment != 0 {
		return [2]Value{}, false
	}
	if m.Base == x86asm.R10 && m.Index == 0 && m.Disp == 0 {
		if a, ok := l.addr[x86R10]; ok {
			return a, true
		}
	}
	base, size, ok := x86AsmReg(m.Base)
	if !ok || size != 64 || base == x86RSP {
		return [2]Value{}, false
	}
	b := l.copyOf(regValue(base))
	if m.Index == 0 {
		if m.Disp%8 != 0 {
			return [2]Value{}, false
		}
		return [2]Value{b, immediate(uint64(m.Disp / 8))}, true
	}
	idx, size, ok := x86AsmReg(m.Index)
	if !ok || size != 64 || m.Scale != 8 || m.Disp != 0 {
		return [2]Value{}, false
	}
	return [2]Value{b, l.copyOf(regValue(idx))}, true
}

// byteR10 recognizes the byte operand [r10] of in with r10 holding a
// lea-computed byte address base + index: the encoder's OpLoadByte and
// OpStoreByte.
func (l *x86Lifter) byteR10(in *x86asm.Inst, a x86asm.Arg) ([2]Value, bool) {
	m, ok := a.(x86asm.Mem)
	if !ok || in.MemBytes != 1 || m.Segment != 0 || m.Base != x86asm.R10 || m.Index != 0 || m.Disp != 0 {
		return [2]Value{}, false
	}
	s, ok := l.sum[x86R10]
	return s, ok
}

// define emits in, whose destination is color or slot dst.
func (l *x86Lifter) define(in Inst) {
	l.emit(in)
	if in.Dst.Kind == VReg && in.Dst.ID < liftTemp0 {
		l.wrote(in.Dst.ID)
	}
}

// constant reports the value register r is known to hold in this block:
// an immediate moved in, or zero after xor r32, r32.
func (l *x86Lifter) constant(r int) (uint64, bool) {
	if l.zero[r] {
		return 0, true
	}
	v, ok := l.konst[r]
	return v, ok
}

func (l *x86Lifter) unsupported(in *x86asm.Inst) error {
	return fmt.Errorf("unsupported %v", in)
}

// epilogue checks that rest (from an rsp adjustment or pop on) is the
// epilogue: add rsp, frame; pops of the pushed registers in reverse;
// then a return or a tail jump. It returns how many instructions it
// covers before the final one.
func (l *x86Lifter) epilogue(rest []machineInst) (int, error) {
	i := 0
	if l.frame > 0 {
		if !isRSPAdjust(&rest[0].x86, x86asm.ADD) || int64(rest[0].x86.Args[1].(x86asm.Imm)) != l.frame {
			return 0, fmt.Errorf("epilogue %v", rest[0].x86)
		}
		i++
	}
	for k := len(l.pushed) - 1; k >= 0; k, i = k-1, i+1 {
		if i >= len(rest) || rest[i].x86.Op != x86asm.POP {
			return 0, fmt.Errorf("epilogue misses a pop")
		}
		if r, _, ok := x86AsmReg(rest[i].x86.Args[0]); !ok || r != l.pushed[k] {
			return 0, fmt.Errorf("epilogue pops %v", rest[i].x86)
		}
	}
	if i >= len(rest) || rest[i].x86.Op != x86asm.RET && rest[i].x86.Op != x86asm.JMP {
		return 0, fmt.Errorf("epilogue not followed by a return")
	}
	l.unwound = true
	return i, nil
}

// block emits one basic block's instructions and returns its terminator.
func (l *x86Lifter) block(insts []machineInst, next string) (Term, error) {
	l.flags, l.cqo, l.ovf, l.tail, l.unwound = nil, false, -1, nil, false
	l.zero, l.low, l.konst, l.addr, l.sum = map[int]bool{}, map[int]Value{}, map[int]uint64{}, map[int][2]Value{}, map[int][2]Value{}
	l.fcmp, l.out = map[int]Value{}, map[int]Value{}
	for k := 0; k < len(insts); k++ {
		mi := &insts[k]
		in := &mi.x86
		ovf := l.ovf
		l.ovf = -1
		switch {
		case in.Op == x86asm.JO && mi.hasTo && mi.bmi == nil && mi.builtin == nil && l.stubs[mi.target]:
			if ovf < 0 || next == "" {
				return Term{}, l.unsupported(in)
			}
			l.insts[ovf].Op = checkedOf[l.insts[ovf].Op]
			return Term{Kind: TermBranch, Then: next}, nil
		case in.Op == x86asm.NOP || in.Op == x86asm.PREFETCHT0:
			continue // prefetcht0 is OpPrefetch: a hint, no value
		case in.Op == x86asm.MFENCE:
			if l.fm.MMIO[mi.at] {
				l.emit(Inst{Op: OpFence, Target: fenceIO}) // x86 orders device accesses with one fence
				continue
			}
			l.emit(Inst{Op: OpFence})
			continue
		case l.fm.MMIO[mi.at]:
			if err := l.device(in); err != nil {
				return Term{}, err
			}
		case in.Op == x86asm.CALL && !mi.hasTo && l.fm.Indirect[mi.at] != "":
			sig, err := l.callIndirect(in, l.fm.Indirect[mi.at], l.out.word)
			if err != nil {
				return Term{}, err
			}
			if k, err = l.repush(insts, k, sig); err != nil {
				return Term{}, err
			}
		case l.tail == nil && in.Op == x86asm.MOV && l.returnAddressLoad(in):
			n, err := l.tailShuffle(insts[k:])
			if err != nil {
				return Term{}, err
			}
			k += n - 1
			continue
		case in.Op == x86asm.POP || l.frame > 0 && isRSPAdjust(in, x86asm.ADD):
			n, err := l.epilogue(insts[k:])
			if err != nil {
				return Term{}, err
			}
			k += n - 1
			continue
		case in.Op == x86asm.RET:
			// ret imm16 pops the stack parameters (callee-pops).
			pops := int64(0)
			if imm, ok := in.Args[0].(x86asm.Imm); ok {
				pops = int64(imm)
			}
			if pops != int64(8*l.rf.popped(l.fm.Sig)) {
				return Term{}, fmt.Errorf("%v pops %d bytes of stack parameters, not %d", in, pops, 8*l.rf.popped(l.fm.Sig))
			}
			if !l.unwound && (l.frame > 0 || len(l.pushed) > 0) {
				return Term{}, fmt.Errorf("return without freeing the frame")
			}
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case isHalt(l.fm, mi):
			return Term{Kind: TermExit, Value: regValue(x86RDI)}, nil
		case in.Op == x86asm.JMP && mi.hasTo:
			// A jump to the function's own start is a sibling call of
			// itself: the prologue runs again.
			if _, ext := externCall(X86_64, l.fm, mi); !ext && mi.target > l.fm.Start && mi.target < l.fm.End {
				return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
			}
			// A tail jump: the callee returns to this function's caller.
			t, err := l.tailJumped()
			if err != nil {
				return Term{}, err
			}
			sig, err := l.call(mi, t.stack())
			if err != nil {
				return Term{}, err
			}
			if err := t.check(l.rf, sig); err != nil {
				return Term{}, err
			}
			l.tailJump()
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case in.Op == x86asm.JMP && !mi.hasTo && l.fm.Indirect[mi.at] != "":
			// An indirect tail jump (jmp rax).
			t, err := l.tailJumped()
			if err != nil {
				return Term{}, err
			}
			sig, err := l.callIndirect(in, l.fm.Indirect[mi.at], t.stack())
			if err != nil {
				return Term{}, err
			}
			if err := t.check(l.rf, sig); err != nil {
				return Term{}, err
			}
			l.tailJump()
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig))}, nil
		case in.Op == x86asm.SYSCALL:
			num, ok := l.constant(x86RAX)
			if !ok {
				return Term{}, l.unsupported(in)
			}
			if num == x86ExitGroup {
				return Term{Kind: TermExit, Value: regValue(x86RDI)}, nil
			}
			var kind string
			var sargs []Value
			if info, known := x86SyscallInfo[num]; known {
				kind, sargs = info.name, make([]Value, len(info.regs))
				for i, r := range info.regs {
					sargs[i] = regValue(r)
				}
			} else {
				// The calls whose constant arguments tell them apart
				// (futex wait and wake).
				var err error
				kind, sargs, err = liftLinuxSyscall(X86_64, num, func(i int) Value { return regValue(x86SysRegs[i]) },
					func(i int) (uint64, bool) { return l.constant(x86SysRegs[i]) })
				if err != nil {
					return Term{}, err
				}
			}
			l.define(Inst{Op: OpSys, Dst: regValue(x86RAX), Target: kind, Args: sargs})
			delete(l.konst, x86RCX)
			delete(l.konst, x86R11)
			l.flags = nil
			continue
		case mi.hasTo && !mi.call:
			c, a, b, ok := l.condition(in.Op)
			if !ok || next == "" {
				return Term{}, l.unsupported(in)
			}
			return Term{Kind: TermIf, Cmp: c, A: a, B: b, Then: liftLabel(mi.target), Else: next}, nil
		case mi.call:
			sig, err := l.call(mi, l.out.word)
			if err != nil {
				return Term{}, err
			}
			if k, err = l.repush(insts, k, sig); err != nil {
				return Term{}, err
			}
		case mi.bmi != nil:
			if err := l.bmi(mi.bmi); err != nil {
				return Term{}, err
			}
		case mi.builtin != nil:
			for _, b := range mi.builtin.insts {
				l.define(b)
				if b.Op == OpSpawn || b.Op == OpJoin {
					// The system calls clobber every caller-saved register.
					for _, r := range callClobbers(X86_64) {
						l.wrote(r)
					}
				}
			}
			l.flags, l.cqo = nil, false
		case in.Op == x86asm.LEA && l.fm.Data[mi.at+mi.size-4] != "":
			// lea r, [rip + constant]: the encoder's OpDataAddr.
			dst, err := l.location(in.Args[0])
			if err != nil || dst.Kind != VReg {
				return Term{}, l.unsupported(in)
			}
			l.define(Inst{Op: OpDataAddr, Dst: dst, Target: l.fm.Data[mi.at+mi.size-4]})
		case in.Op == x86asm.LEA && l.fm.Funcs[mi.at+mi.size-4] != "":
			// lea r, [rip + function]: the encoder's OpFuncAddr.
			dst, err := l.location(in.Args[0])
			if err != nil || dst.Kind != VReg {
				return Term{}, l.unsupported(in)
			}
			l.define(Inst{Op: OpFuncAddr, Dst: dst, Target: l.fm.Funcs[mi.at+mi.size-4]})
		case (in.Op == x86asm.MOV || in.Op == x86asm.MOVQ) && l.outgoingWord(in.Args[0]) >= 0:
			if err := l.storeOutgoing(in, l.outgoingWord(in.Args[0])); err != nil {
				return Term{}, err
			}
		default:
			if err := l.inst(in); err != nil {
				return Term{}, err
			}
		}
	}
	if next == "" {
		return Term{}, fmt.Errorf("falls off the function end")
	}
	return Term{Kind: TermBranch, Then: next}, nil
}

// call lifts a direct call (or tail jump) to a function start: the callee
// reads its parameters from their argument colors and its stack words
// from stack. It returns the callee's signature.
func (l *x86Lifter) call(mi *machineInst, stack func(int) (Value, bool)) (Signature, error) {
	var name string
	var sig Signature
	if ext, ok := externCall(X86_64, l.fm, mi); ok {
		name, sig = ext.Symbol, ext.Sig
	} else if callee, ok := l.byStart[mi.target]; ok {
		name, sig = callee.Name, callee.Sig
	} else {
		return Signature{}, fmt.Errorf("call to %#x", mi.target)
	}
	args, err := liftCallArgs(l.rf, name, sig, stack)
	if err != nil {
		return Signature{}, err
	}
	if name == rtWrite {
		// Freestanding code's write (freestanding.go).
		l.emit(Inst{Op: OpSys, Dst: regValue(x86RAX), Target: sysWrite, Args: args})
	} else {
		l.emit(Inst{Op: OpCall, Dst: regValue(l.rf.resultColor(sig)), Target: name, Args: args})
	}
	l.flags, l.cqo = nil, false
	l.zero, l.low, l.konst, l.addr, l.sum = map[int]bool{}, map[int]Value{}, map[int]uint64{}, map[int][2]Value{}, map[int][2]Value{}
	l.fcmp, l.out = map[int]Value{}, map[int]Value{}
	return sig, nil
}

// callIndirect lifts call r/m64 (or the tail jump jmp rax) with signature
// sig: a call to an unknown function, which reads its parameters from
// their argument colors and its stack words from stack.
func (l *x86Lifter) callIndirect(in *x86asm.Inst, sig string, stack func(int) (Value, bool)) (Signature, error) {
	s, err := parseSig(sig)
	if err != nil {
		return Signature{}, err
	}
	code, err := l.location(in.Args[0])
	if err != nil {
		return Signature{}, err
	}
	args, err := liftCallArgs(l.rf, "an indirect callee", s, stack)
	if err != nil {
		return Signature{}, err
	}
	l.emit(Inst{Op: OpCallIndirect, Dst: regValue(l.rf.resultColor(s)), A: code, Target: sig, Args: args})
	l.flags, l.cqo = nil, false
	l.zero, l.low, l.konst, l.addr, l.sum = map[int]bool{}, map[int]Value{}, map[int]uint64{}, map[int][2]Value{}, map[int][2]Value{}
	l.fcmp, l.out = map[int]Value{}, map[int]Value{}
	return s, nil
}

// repush checks that the call at insts[k], to a function of signature
// sig, is followed by sub rsp, 8·popped(sig) when the callee pops stack
// words: the frame is the same again. It returns the index of the last
// instruction it covers.
func (l *x86Lifter) repush(insts []machineInst, k int, sig Signature) (int, error) {
	pops := int64(8 * l.rf.popped(sig))
	if pops == 0 {
		return k, nil
	}
	if k+1 >= len(insts) || !isRSPAdjust(&insts[k+1].x86, x86asm.SUB) || int64(insts[k+1].x86.Args[1].(x86asm.Imm)) != pops {
		return k, fmt.Errorf("a call popping %d bytes not followed by sub rsp, %d", pops, pops)
	}
	return k + 1, nil
}

// liftTail is what a function's frame teardown before a tail jump left
// its callee (the encoders' tailCall): its first words stack words, moved
// there from the outgoing area out, and room for pops bytes of stack
// parameters above the return address, which the callee pops on return
// so that the caller finds its stack pointer where it left it. kept marks
// a jump no teardown precedes (keptFrameTail): the callee's stack words
// are the outgoing area's, in place.
type liftTail struct {
	words int
	pops  int64
	out   outgoingArea
	kept  bool
}

// keptFrameTail is what a tail jump no teardown precedes leaves its
// callee, or nil when the function saved registers (restored) it would
// first reload: nothing is freed, so the callee finds its stack words in
// the outgoing area at sp and must pop the frame (frame bytes, holding
// nothing else) and this function's stack parameters (pops bytes).
func keptFrameTail(restored bool, frame, pops int64, out outgoingArea) *liftTail {
	if restored {
		return nil
	}
	return &liftTail{pops: frame + pops, out: out, kept: true}
}

// stack is where the callee finds its stack words.
func (t *liftTail) stack() func(int) (Value, bool) {
	return func(k int) (Value, bool) {
		if k >= t.words && !t.kept {
			return Value{}, false
		}
		return t.out.word(k)
	}
}

// check checks that a callee of signature sig takes and pops exactly the
// stack words the teardown left it.
func (t *liftTail) check(rf *regFile, sig Signature) error {
	if !t.kept && t.words != rf.stackArgs(sig) {
		return fmt.Errorf("tail call moves %d stack words, its callee takes %d", t.words, rf.stackArgs(sig))
	}
	if got := int64(8 * rf.popped(sig)); got != t.pops {
		return fmt.Errorf("tail call's callee pops %d bytes, the jump left room for %d", got, t.pops)
	}
	return nil
}

// returnAddressLoad reports whether in is mov r11, [rsp + s], the load of
// the return address that starts a tail call's stack shuffle.
func (l *x86Lifter) returnAddressLoad(in *x86asm.Inst) bool {
	m, ok := in.Args[1].(x86asm.Mem)
	r, isReg := in.Args[0].(x86asm.Reg)
	return ok && isReg && r == x86asm.R11 && m.Segment == 0 && m.Base == x86asm.RSP && m.Index == 0 &&
		m.Disp == l.frame+8*int64(len(l.pushed))
}

// tailShuffle checks that rest, from the load of the return address on,
// is a tail call's stack shuffle up to the jump (encoder tailShuffle):
// the return address into r11; each pushed register reloaded from its
// slot; for j from some words−1 down to 0, word j of the outgoing area
// copied through r10 to [rsp + shift + 8 + 8j]; r11 stored at
// [rsp + shift]; add rsp, shift. The callee then finds word j of the
// outgoing area as its stack word j and the return address below them,
// and the stack parameters of both end at the same address, so it pops
// pops = s + popped − shift bytes (s the return address's offset); the
// jump checks its signature against them (tailPops). It returns how many
// instructions it covers before the jump.
func (l *x86Lifter) tailShuffle(rest []machineInst) (int, error) {
	s := l.frame + 8*int64(len(l.pushed))
	load := func(i int, r x86asm.Reg, disp int64) bool {
		in := &rest[i].x86
		m, ok := in.Args[1].(x86asm.Mem)
		dst, isReg := in.Args[0].(x86asm.Reg)
		return in.Op == x86asm.MOV && in.MemBytes == 8 && ok && isReg && dst == r && m.Segment == 0 && m.Base == x86asm.RSP && m.Index == 0 && m.Disp == disp
	}
	store := func(i int, r x86asm.Reg) (int64, bool) {
		in := &rest[i].x86
		m, ok := in.Args[0].(x86asm.Mem)
		src, isReg := in.Args[1].(x86asm.Reg)
		if in.Op != x86asm.MOV || in.MemBytes != 8 || !ok || !isReg || src != r || m.Segment != 0 || m.Base != x86asm.RSP || m.Index != 0 {
			return 0, false
		}
		return m.Disp, true
	}
	i := 1
	for k, r := range l.pushed {
		if i >= len(rest) || !load(i, x86asm.RAX+x86asm.Reg(r), l.frame+8*int64(len(l.pushed)-1-k)) {
			return 0, fmt.Errorf("tail call does not restore %v", x86asm.RAX+x86asm.Reg(r))
		}
		i++
	}
	// The copies, the highest word first:
	// mov r10, [rsp + 8j]; mov [rsp + shift + 8 + 8j], r10.
	words, copies, shift := 0, 0, int64(0)
	for i+1 < len(rest) {
		in := &rest[i].x86
		m, ok := in.Args[1].(x86asm.Mem)
		if dst, isReg := in.Args[0].(x86asm.Reg); in.Op != x86asm.MOV || !ok || !isReg || dst != x86asm.R10 {
			break
		}
		if !load(i, x86asm.R10, m.Disp) || m.Disp < 0 || m.Disp%8 != 0 {
			return 0, fmt.Errorf("tail call copies %v", *in)
		}
		j := m.Disp / 8
		if copies == 0 {
			words = int(j) + 1
		}
		to, ok := store(i+1, x86asm.R10)
		if j != int64(words-1-copies) || !ok || copies > 0 && to-8-8*j != shift {
			return 0, fmt.Errorf("tail call copies %v to %v", *in, rest[i+1].x86)
		}
		shift = to - 8 - 8*j
		copies++
		i += 2
	}
	if copies != words {
		return 0, fmt.Errorf("tail call copies %d of %d stack words", copies, words)
	}
	if i >= len(rest) {
		return 0, fmt.Errorf("tail call ends early")
	}
	to, ok := store(i, x86asm.R11)
	if !ok || words > 0 && to != shift {
		return 0, fmt.Errorf("tail call stores the return address with %v", rest[i].x86)
	}
	shift = to
	i++
	if i >= len(rest) || !isRSPAdjust(&rest[i].x86, x86asm.ADD) || int64(rest[i].x86.Args[1].(x86asm.Imm)) != shift {
		return 0, fmt.Errorf("tail call does not free its frame")
	}
	i++
	if i >= len(rest) || rest[i].x86.Op != x86asm.JMP {
		return 0, fmt.Errorf("tail call shuffle not followed by a jump")
	}
	// Each word moves up by shift + 8, copied from the top down, so no
	// copy overwrites a word still to be read.
	pops := s + int64(8*l.rf.popped(l.fm.Sig)) - shift
	if shift <= 0 || pops < 0 || pops%16 != 0 {
		return 0, fmt.Errorf("tail call moves the return address to [rsp%+d]", shift)
	}
	l.tail = &liftTail{words: words, pops: pops, out: l.out}
	return i, nil
}

// tailJumped returns the teardown before a tail jump: the stack shuffle's,
// or a plain epilogue's (or none in a function without a frame), which
// leaves the callee this function's own stack parameters' room.
func (l *x86Lifter) tailJumped() (*liftTail, error) {
	if l.tail != nil {
		return l.tail, nil
	}
	if !l.unwound && (l.frame > 0 || len(l.pushed) > 0) {
		return nil, fmt.Errorf("tail jump without freeing the frame")
	}
	return &liftTail{pops: int64(8 * l.rf.popped(l.fm.Sig))}, nil
}

// outgoingArea maps word k of a function's outgoing stack-argument area
// (at the bottom of its frame) to the temporary holding the value the
// current block stored there since its last call; a call reads its stack
// arguments from it.
type outgoingArea map[int]Value

func (o outgoingArea) word(k int) (Value, bool) {
	v, ok := o[k]
	return v, ok
}

// outgoingWord is k for [rsp + 8k], word k of the outgoing area, which
// lies below the spill slots (fm.SlotBase is its size; a leaf has none),
// else -1.
func (l *x86Lifter) outgoingWord(a x86asm.Arg) int {
	m, ok := a.(x86asm.Mem)
	if !ok || m.Segment != 0 || m.Base != x86asm.RSP || m.Index != 0 || m.Disp < 0 || m.Disp%8 != 0 || m.Disp >= int64(l.fm.SlotBase) {
		return -1
	}
	return int(m.Disp / 8)
}

// storeOutgoing lifts mov qword [rsp + 8k], src (a register, a
// sign-extended imm32 or, by movq, an xmm register): the store of stack
// argument word k, kept in a temporary for the next call to read.
func (l *x86Lifter) storeOutgoing(in *x86asm.Inst, k int) error {
	if in.MemBytes != 8 {
		return l.unsupported(in)
	}
	if _, isMem := in.Args[1].(x86asm.Mem); isMem {
		return l.unsupported(in)
	}
	src, err := l.operand(in.Args[1])
	if err != nil {
		return err
	}
	t := l.newTemp()
	l.emit(Inst{Op: OpMov, Dst: t, A: src})
	l.out[k] = t
	return nil
}

// device lifts a device access the encoder marked (FuncMap.MMIO) by its
// semantics: movzx r32, byte/word [r10] or mov r32/r64, [r10] (a load,
// zero-extended), or mov [r10], r8/r16/r32/r64 (a store of the low
// bytes).
func (l *x86Lifter) device(in *x86asm.Inst) error {
	r10 := x86asm.Arg(x86asm.Mem{Base: x86asm.R10})
	switch {
	case (in.Op == x86asm.MOVZX || in.Op == x86asm.MOV) && in.Args[1] == r10:
		r, size, ok := x86AsmReg(in.Args[0])
		if !ok || r == x86RSP || size < 32 {
			return l.unsupported(in)
		}
		l.define(Inst{Op: OpMMIORead, Dst: regValue(r), A: regValue(x86R10), B: immediate(uint64(in.MemBytes))})
	case in.Op == x86asm.MOV && in.Args[0] == r10:
		r, size, ok := x86AsmReg(in.Args[1])
		if w, isReg := in.Args[1].(x86asm.Reg); isReg && w >= x86asm.AX && w <= x86asm.R15W {
			r, size, ok = int(w-x86asm.AX), 16, true // the word store's operand
		}
		if !ok || r == x86RSP || size != 8*in.MemBytes {
			return l.unsupported(in)
		}
		l.emit(Inst{Op: OpMMIOWrite, A: regValue(x86R10), B: immediate(uint64(in.MemBytes)), C: regValue(r)})
	default:
		return l.unsupported(in)
	}
	return nil
}

// bmi lifts andn (dst = ^vvvv & rm) and the shlx/sarx shifts.
func (l *x86Lifter) bmi(b *bmiInst) error {
	if b.dst == x86RSP || b.rm == x86RSP || b.vvvv == x86RSP {
		return fmt.Errorf("unsupported %s with rsp", b.op)
	}
	in := Inst{Dst: regValue(b.dst), A: regValue(b.rm), B: regValue(b.vvvv)}
	switch b.op {
	case "andn":
		in.Op = OpAndNot
		l.flags = nil
	case "shlx":
		in.Op = OpShl
	case "sarx":
		in.Op = OpSar
	default:
		return fmt.Errorf("unsupported %s", b.op)
	}
	l.define(in)
	return nil
}

var x86Binary = map[x86asm.Op]Opcode{
	x86asm.ADD: OpAdd, x86asm.SUB: OpSub, x86asm.AND: OpAnd, x86asm.OR: OpOr, x86asm.XOR: OpXor,
}

// inst lifts one instruction that neither branches nor calls.
func (l *x86Lifter) inst(in *x86asm.Inst) error {
	if done, err := l.heapMove(in); done || err != nil {
		return err
	}
	dstReg, dstSize, dstIsReg := x86AsmReg(in.Args[0])
	switch {
	case in.Op == x86asm.XOR && dstIsReg && dstSize == 32 && in.Args[1] == in.Args[0]:
		// xor r32, r32 zeroes the full register.
		l.define(Inst{Op: OpMov, Dst: regValue(dstReg), A: immediate(0)})
		l.zero[dstReg] = true
		l.flags = nil
		return nil
	case in.Op == x86asm.MOV && dstIsReg && dstSize == 32:
		// mov r32, imm32 zero-extends.
		imm, ok := in.Args[1].(x86asm.Imm)
		if !ok {
			return l.unsupported(in)
		}
		v := uint64(uint32(imm))
		l.define(Inst{Op: OpMov, Dst: regValue(dstReg), A: immediate(v)})
		l.konst[dstReg] = v
		return nil
	case in.Op == x86asm.MOVZX && dstIsReg && dstSize == 32 && in.MemBytes == 1:
		// movzx r32, byte [r10]: the load zero-extends into the full
		// register.
		s, ok := l.byteR10(in, in.Args[1])
		if !ok || dstReg == x86RSP {
			return l.unsupported(in)
		}
		l.define(Inst{Op: OpLoadByte, Dst: regValue(dstReg), A: s[0], B: s[1]})
		return nil
	case in.Op == x86asm.MOV && in.MemBytes == 1:
		// mov byte [r10], r8: stores the register's low byte.
		s, ok := l.byteR10(in, in.Args[0])
		src, size, okSrc := x86AsmReg(in.Args[1])
		if !ok || !okSrc || size != 8 || src == x86RSP {
			return l.unsupported(in)
		}
		l.emit(Inst{Op: OpStoreByte, A: s[0], B: s[1], C: regValue(src)})
		return nil
	case in.Op == x86asm.MOVAPD || in.Op == x86asm.MOVQ:
		if m, ok := in.Args[0].(x86asm.Mem); ok {
			if a, ok := l.memElement(m); ok {
				// movq [r10], xmm: a binary64 OpStore.
				v, err := l.location(in.Args[1])
				if err != nil {
					return err
				}
				l.emit(Inst{Op: OpStore, A: a[0], B: a[1], C: v})
				return nil
			}
		}
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.operand(in.Args[1])
		if err != nil {
			return err
		}
		mask, isMask := l.fcmp[src.ID]
		l.define(Inst{Op: OpMov, Dst: dst, A: src})
		if isMask && src.Kind == VReg && dst.Kind == VReg {
			l.fcmp[dst.ID] = mask
		}
		return nil
	case in.Op == x86asm.XORPD && in.Args[0] == in.Args[1]:
		// xorpd x, x zeroes x.
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		l.define(Inst{Op: OpMov, Dst: dst, A: immediate(0)})
		return nil
	case in.Op == x86asm.CMPSD_XMM:
		// cmpsd x, src, pred: x becomes all ones when pred holds, else
		// zero; eq, lt and le are false on unordered operands, neq true.
		pred, ok := in.Args[2].(x86asm.Imm)
		op, known := map[x86asm.Imm]Opcode{0: OpFEq, 1: OpFLt, 2: OpFLe, 4: OpFNe}[pred]
		if !ok || !known {
			return l.unsupported(in)
		}
		dst, err := l.location(in.Args[0])
		if err != nil || dst.Kind != VReg {
			return l.unsupported(in)
		}
		src, err := l.location(in.Args[1])
		if err != nil {
			return err
		}
		bit := l.newTemp()
		l.emit(Inst{Op: op, Dst: bit, A: l.copyOf(dst), B: l.copyOf(src)})
		l.define(Inst{Op: OpSub, Dst: dst, A: immediate(0), B: bit})
		l.fcmp[dst.ID] = bit
		return nil
	case in.Op == x86asm.AND && dstIsReg && dstSize == 64 && in.Args[1] == x86asm.Imm(1) && l.fcmp[dstReg] != (Value{}):
		// The low bit of a cmpsd mask: the comparison's 0/1.
		l.define(Inst{Op: OpMov, Dst: regValue(dstReg), A: l.fcmp[dstReg]})
		l.flags = nil
		return nil
	case in.Op == x86asm.XCHG || in.Op == x86asm.XADD || in.Op == x86asm.CMPXCHG:
		return l.atomic(in)
	case in.Op == x86asm.ADDSD || in.Op == x86asm.SUBSD || in.Op == x86asm.MULSD || in.Op == x86asm.DIVSD:
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.location(in.Args[1])
		if err != nil {
			return err
		}
		fop := map[x86asm.Op]Opcode{
			x86asm.ADDSD: OpFAdd, x86asm.SUBSD: OpFSub, x86asm.MULSD: OpFMul, x86asm.DIVSD: OpFDiv,
		}[in.Op]
		l.define(Inst{Op: fop, Dst: dst, A: dst, B: src})
		return nil
	case in.Op == x86asm.SQRTSD || in.Op == x86asm.CVTSI2SD:
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.location(in.Args[1])
		if err != nil {
			return err
		}
		fop := OpFSqrt
		if in.Op == x86asm.CVTSI2SD {
			fop = OpIntToFloat
		}
		l.define(Inst{Op: fop, Dst: dst, A: src})
		return nil
	case in.Op == x86asm.MOVZX && dstIsReg && dstSize == 32:
		src, size, ok := x86AsmReg(in.Args[1])
		if !ok || size != 8 || src != dstReg {
			return l.unsupported(in)
		}
		if v, ok := l.low[dstReg]; ok {
			l.define(Inst{Op: OpMov, Dst: regValue(dstReg), A: v})
		} else {
			l.define(Inst{Op: OpAnd, Dst: regValue(dstReg), A: regValue(dstReg), B: immediate(0xff)})
		}
		return nil
	case dstIsReg && dstSize == 8:
		c, a, b, ok := l.condition(in.Op)
		if !ok {
			return l.unsupported(in)
		}
		set, _ := SetOf(c)
		bit := l.newTemp()
		l.emit(Inst{Op: set, Dst: bit, A: a, B: b})
		r := regValue(dstReg)
		if l.zero[dstReg] {
			l.define(Inst{Op: OpMov, Dst: r, A: bit})
		} else {
			kept := l.newTemp()
			l.emit(Inst{Op: OpAnd, Dst: kept, A: r, B: immediate(^uint64(0xff))})
			l.define(Inst{Op: OpOr, Dst: r, A: kept, B: bit})
		}
		l.low[dstReg] = bit
		return nil
	}
	if in.DataSize != 64 && in.Op != x86asm.CQO {
		return l.unsupported(in)
	}
	switch op := in.Op; op {
	case x86asm.MOV:
		if m, ok := in.Args[0].(x86asm.Mem); ok {
			if a, ok := l.memElement(m); ok {
				v, err := l.operand(in.Args[1])
				if err != nil {
					return err
				}
				l.emit(Inst{Op: OpStore, A: a[0], B: a[1], C: v})
				return nil
			}
		}
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.operand(in.Args[1])
		if err != nil {
			return err
		}
		l.define(Inst{Op: OpMov, Dst: dst, A: src})
		if dst.Kind == VReg && src.Kind == Immediate {
			l.konst[dst.ID] = src.Imm
		}
	case x86asm.ADD, x86asm.SUB, x86asm.AND, x86asm.OR, x86asm.XOR:
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.operand(in.Args[1])
		if err != nil {
			return err
		}
		l.define(Inst{Op: x86Binary[op], Dst: dst, A: dst, B: src})
		l.flags = nil
		if op == x86asm.ADD || op == x86asm.SUB {
			l.ovf = len(l.insts) - 1
		}
	case x86asm.CMP, x86asm.TEST:
		a, err := l.operand(in.Args[0])
		if err != nil {
			return err
		}
		b := immediate(0)
		switch {
		case op == x86asm.CMP:
			if b, err = l.operand(in.Args[1]); err != nil {
				return err
			}
		case in.Args[1] != in.Args[0]:
			// test a, b sets the flags of cmp (a & b), 0: both clear
			// CF and OF and set ZF and SF from a & b.
			m, err := l.operand(in.Args[1])
			if err != nil {
				return err
			}
			t := l.newTemp()
			l.emit(Inst{Op: OpAnd, Dst: t, A: a, B: m})
			a = t
		}
		l.flags = &[2]Value{l.copyOf(a), l.copyOf(b)}
	case x86asm.LEA:
		return l.lea(in)
	case x86asm.IMUL:
		return l.imul(in)
	case x86asm.MUL:
		// The one-operand unsigned multiply: RDX:RAX = RAX * src.
		src, err := l.operand(in.Args[0])
		if err != nil {
			return err
		}
		a := l.copyOf(regValue(x86RAX))
		l.define(Inst{Op: OpUMulHi, Dst: regValue(x86RDX), A: a, B: src})
		l.define(Inst{Op: OpMul, Dst: regValue(x86RAX), A: a, B: src})
	case x86asm.NEG, x86asm.NOT:
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		if op == x86asm.NEG {
			l.define(Inst{Op: OpSub, Dst: dst, A: immediate(0), B: dst})
		} else {
			l.define(Inst{Op: OpXor, Dst: dst, A: dst, B: immediate(^uint64(0))})
		}
		l.flags = nil
	case x86asm.SHR:
		// x >>u k = (x >>s k) & (^0 >>u k)
		dst, err := l.location(in.Args[0])
		k, ok := in.Args[1].(x86asm.Imm)
		if err != nil || !ok {
			return l.unsupported(in)
		}
		if k &= 63; k != 0 {
			t := l.newTemp()
			l.emit(Inst{Op: OpSar, Dst: t, A: dst, B: immediate(uint64(k))})
			l.define(Inst{Op: OpAnd, Dst: dst, A: t, B: immediate(^uint64(0) >> uint64(k))})
		}
		l.flags = nil
	case x86asm.SHL, x86asm.SAR:
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		var count Value
		switch c := in.Args[1].(type) {
		case x86asm.Imm:
			count = immediate(uint64(c) & 63)
		case x86asm.Reg:
			if c != x86asm.CL {
				return l.unsupported(in)
			}
			count = regValue(x86RCX) // the shift masks the count to 6 bits, as OpShl/OpSar do
		default:
			return l.unsupported(in)
		}
		mop := OpShl
		if op == x86asm.SAR {
			mop = OpSar
		}
		l.define(Inst{Op: mop, Dst: dst, A: dst, B: count})
		l.flags = nil
	case x86asm.CQO:
		if in.DataSize != 64 {
			return l.unsupported(in)
		}
		l.define(Inst{Op: OpSar, Dst: regValue(x86RDX), A: regValue(x86RAX), B: immediate(63)})
		l.cqo = true
	case x86asm.IDIV:
		if !l.cqo {
			return l.unsupported(in)
		}
		div, err := l.operand(in.Args[0])
		if err != nil {
			return err
		}
		l.define(Inst{Op: OpDiv, Dst: regValue(x86RAX), A: regValue(x86RAX), B: div})
		l.wrote(x86RDX)
		l.flags = nil
	case x86asm.CMOVE, x86asm.CMOVNE, x86asm.CMOVL, x86asm.CMOVLE, x86asm.CMOVG, x86asm.CMOVGE,
		x86asm.CMOVB, x86asm.CMOVBE, x86asm.CMOVA, x86asm.CMOVAE:
		dst, err := l.location(in.Args[0])
		if err != nil || dst.Kind != VReg {
			return l.unsupported(in)
		}
		src, err := l.operand(in.Args[1])
		if err != nil {
			return err
		}
		c, a, b, ok := l.condition(op)
		if !ok {
			return l.unsupported(in)
		}
		l.define(Inst{Op: OpSelect, Dst: dst, Cmp: c, A: a, B: b, C: src, D: dst})
	case x86asm.POPCNT, x86asm.LZCNT, x86asm.TZCNT:
		dst, err := l.location(in.Args[0])
		if err != nil || dst.Kind != VReg {
			return l.unsupported(in)
		}
		src, err := l.operand(in.Args[1])
		if err != nil {
			return err
		}
		mop := map[x86asm.Op]Opcode{x86asm.POPCNT: OpPopcnt, x86asm.LZCNT: OpClz, x86asm.TZCNT: OpCtz}[op]
		l.define(Inst{Op: mop, Dst: dst, A: src})
		l.flags = nil
	default:
		return l.unsupported(in)
	}
	return nil
}

// lea lifts dst = base + index·scale + disp; an element address base +
// 8·index (or base + 8·k) is remembered for the [r10] access after it.
func (l *x86Lifter) lea(in *x86asm.Inst) error {
	dst, err := l.location(in.Args[0])
	m, ok := in.Args[1].(x86asm.Mem)
	if err != nil || dst.Kind != VReg || !ok || m.Segment != 0 || in.AddrSize != 64 {
		return l.unsupported(in)
	}
	base, _, ok := x86AsmReg(m.Base)
	if ok && base == x86RSP && l.fm.Entry && m.Index == 0 && m.Disp == l.frame {
		// lea r, [rsp + frame] in the entry: the argument block (OpArgv).
		l.define(Inst{Op: OpArgv, Dst: dst})
		return nil
	}
	if !ok || base == x86RSP {
		return l.unsupported(in)
	}
	b := l.copyOf(regValue(base))
	var elem, bytes [2]Value
	elemOK, bytesOK := false, false
	sum := b
	if m.Index != 0 {
		idx, _, ok := x86AsmReg(m.Index)
		if !ok {
			return l.unsupported(in)
		}
		i := l.copyOf(regValue(idx))
		scaled := i
		if m.Scale > 1 {
			scaled = l.newTemp()
			shift := map[uint8]uint64{2: 1, 4: 2, 8: 3}[m.Scale]
			l.emit(Inst{Op: OpShl, Dst: scaled, A: i, B: immediate(shift)})
		}
		t := l.newTemp()
		l.emit(Inst{Op: OpAdd, Dst: t, A: b, B: scaled})
		sum = t
		elem, elemOK = [2]Value{b, i}, m.Scale == 8 && m.Disp == 0
		bytes, bytesOK = [2]Value{b, i}, m.Scale == 1 && m.Disp == 0
	} else {
		elem, elemOK = [2]Value{b, immediate(uint64(m.Disp / 8))}, m.Disp%8 == 0
		bytes, bytesOK = [2]Value{b, immediate(uint64(m.Disp))}, true
	}
	if m.Disp != 0 {
		t := l.newTemp()
		l.emit(Inst{Op: OpAdd, Dst: t, A: sum, B: immediate(uint64(m.Disp))})
		sum = t
	}
	l.define(Inst{Op: OpMov, Dst: dst, A: sum})
	if elemOK {
		l.addr[dst.ID] = elem
	}
	if bytesOK {
		l.sum[dst.ID] = bytes
	}
	return nil
}

// imul lifts the one-, two- and three-operand signed multiplies.
func (l *x86Lifter) imul(in *x86asm.Inst) error {
	switch {
	case in.Args[1] == nil:
		src, err := l.operand(in.Args[0])
		if err != nil {
			return err
		}
		a := l.copyOf(regValue(x86RAX))
		l.define(Inst{Op: OpMulHi, Dst: regValue(x86RDX), A: a, B: src})
		l.define(Inst{Op: OpMul, Dst: regValue(x86RAX), A: a, B: src})
	case in.Args[2] == nil:
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.operand(in.Args[1])
		if err != nil {
			return err
		}
		l.define(Inst{Op: OpMul, Dst: dst, A: dst, B: src})
		l.ovf = len(l.insts) - 1
	default:
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.operand(in.Args[1])
		if err != nil {
			return err
		}
		k, err := l.operand(in.Args[2])
		if err != nil {
			return err
		}
		l.define(Inst{Op: OpMul, Dst: dst, A: src, B: k})
		l.ovf = len(l.insts) - 1
	}
	l.flags = nil
	return nil
}

// liftLinuxSyscall names the Linux system call (sys.go's linuxSyscall)
// that number makes on target with argument register i read by arg and
// its known constant by konst: the one kind whose number it is and whose
// constant arguments the registers hold. It returns the OpSys operands the
// call passes to the kernel (sysOperands), in operand order: the machine
// reference (kernelReference) keeps those alone. A kind passing one
// operand twice is not lifted: the
// registers would have to be proved equal.
func liftLinuxSyscall(target Target, number uint64, arg func(i int) Value, konst func(i int) (uint64, bool)) (string, []Value, error) {
	var kinds []string
	for kind := range linuxNumbers {
		kinds = append(kinds, kind)
	}
	slices.Sort(kinds)
	found := ""
	var args []Value
	for _, kind := range kinds {
		call, err := linuxSyscall(kind, target)
		if err != nil || call.number != number {
			continue
		}
		operands := map[int]Value{}
		ok := true
		for i, a := range call.args {
			if a.operand < 0 {
				v, known := konst(i)
				ok = ok && known && v == a.value
				continue
			}
			if _, twice := operands[a.operand]; twice {
				ok = false
			}
			operands[a.operand] = arg(i)
		}
		if !ok {
			continue
		}
		if found != "" {
			return "", nil, fmt.Errorf("system call %d is %s or %s", number, found, kind)
		}
		found, args = kind, args[:0]
		for _, j := range sysOperands(call) {
			args = append(args, operands[j])
		}
	}
	if found == "" {
		return "", nil, fmt.Errorf("system call %d with unknown arguments", number)
	}
	return found, args, nil
}

// atomic lifts the read-modify-write atomics on the word at [r10] (an
// element address computed by lea): xchg [r10], r11 (implicitly locked)
// is the store of atomic set, lock xadd [r10], r11 the fetch-and-add and
// lock cmpxchg [r10], r11 the compare-and-swap with rax expected; each
// leaves the word's old value in r11 (rax for cmpxchg).
func (l *x86Lifter) atomic(in *x86asm.Inst) error {
	m, okM := in.Args[0].(x86asm.Mem)
	r, okR := in.Args[1].(x86asm.Reg)
	if in.Op == x86asm.XCHG && !okM {
		m, okM = in.Args[1].(x86asm.Mem)
		r, okR = in.Args[0].(x86asm.Reg)
	}
	locked := in.Op == x86asm.XCHG
	for _, p := range in.Prefix {
		locked = locked || p&0xff == x86asm.PrefixLOCK
	}
	addr, okA := l.memElement(m)
	if !okM || !okR || r != x86asm.R11 || !okA || !locked || in.DataSize != 64 {
		return l.unsupported(in)
	}
	value := regValue(x86R11)
	at := Inst{Op: OpAtomic, Dst: value, Args: []Value{addr[0], addr[1], value}}
	switch in.Op {
	case x86asm.XCHG:
		at.Target = atomicSet
	case x86asm.XADD:
		at.Target = atomicAdd
	default:
		at.Target, at.Dst, at.Args = atomicCAS, regValue(x86RAX), []Value{addr[0], addr[1], regValue(x86RAX), value}
	}
	l.define(at)
	l.flags = nil
	return nil
}
