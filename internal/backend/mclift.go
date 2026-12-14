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
// each parameter of sig is passed in. Stack arguments are not lifted.
func liftCallArgs(rf *regFile, name string, sig Signature) ([]Value, error) {
	var buf [16]int
	locs := rf.argLocs(buf[:0], sig.Params)
	args := make([]Value, len(locs))
	for i, loc := range locs {
		if loc < 0 {
			return nil, fmt.Errorf("call to %s with stack arguments", name)
		}
		args[i] = regValue(loc)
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
// first machine block: its prologue runs once.
func liftedFunction(fm FuncMap, locs []int, blocks []Block, errs []error) (*Function, error) {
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
	return &Function{Name: fm.Name, Params: fm.Sig.Params, Result: fm.Sig.Result, Facts: Facts{}, Blocks: blocks[:write:write]}, nil
}

// liftOutput accumulates the whole function in one arena. Empty or
// unsupported blocks that emit nothing need no instruction storage.
type liftOutput struct {
	insts   []Inst
	reserve int
}

func (out *liftOutput) emit(inst Inst) {
	if out.insts == nil {
		out.insts = make([]Inst, 0, out.reserve)
	}
	out.insts = append(out.insts, inst)
}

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
	// ovf indexes the lifted add, sub or mul whose overflow flag is
	// current (-1 when none); stubs are the starts of overflow exits
	// (mov edi, 74; mov eax, exit_group; syscall). A jo to a stub right
	// after the operation makes it the checked operation.
	ovf   int
	stubs map[int]bool
}

func liftX86(insts []machineInst, fm FuncMap, starts map[int]*FuncMap, rf *regFile) (*Function, error) {
	l := &x86Lifter{fm: fm, rf: rf, byStart: starts, temp: liftTemp0}
	if !fm.Entry {
		l.locs = rf.argLocs(nil, fm.Sig.Params)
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
		case x86asm.RET, x86asm.SYSCALL:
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
	return liftedFunction(fm, l.locs, blocks, errs)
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

// slot maps [rsp + disp] to its spill slot.
func (l *x86Lifter) slot(m x86asm.Mem) (Value, error) {
	off := m.Disp - int64(l.fm.SlotBase)
	if m.Segment != 0 || m.Base != x86asm.RSP || m.Index != 0 || off < 0 || off%8 != 0 {
		return Value{}, fmt.Errorf("memory operand %v", m)
	}
	return Value{Kind: StackSlot, ID: int(off)}, nil
}

// operand is a 64-bit source operand's value; incoming stack parameters
// and [r10] loads are read into temporaries.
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
		if base, ok := l.memR10(a); ok {
			t := l.newTemp()
			l.emit(Inst{Op: OpLoad, Dst: t, A: base[0], B: base[1]})
			return t, nil
		}
	}
	return l.location(a)
}

// memR10 recognizes [r10] holding a lea-computed element address.
func (l *x86Lifter) memR10(m x86asm.Mem) ([2]Value, bool) {
	if m.Segment != 0 || m.Base != x86asm.R10 || m.Index != 0 || m.Disp != 0 {
		return [2]Value{}, false
	}
	a, ok := l.addr[x86R10]
	return a, ok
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
	return i, nil
}

// block emits one basic block's instructions and returns its terminator.
func (l *x86Lifter) block(insts []machineInst, next string) (Term, error) {
	l.flags, l.cqo, l.ovf = nil, false, -1
	l.zero, l.low, l.konst, l.addr, l.sum = map[int]bool{}, map[int]Value{}, map[int]uint64{}, map[int][2]Value{}, map[int][2]Value{}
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
			l.emit(Inst{Op: OpFence})
			continue
		case in.Op == x86asm.POP || l.frame > 0 && isRSPAdjust(in, x86asm.ADD):
			n, err := l.epilogue(insts[k:])
			if err != nil {
				return Term{}, err
			}
			k += n - 1
			continue
		case in.Op == x86asm.RET:
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig.Result))}, nil
		case isHalt(l.fm, mi):
			return Term{Kind: TermExit, Value: regValue(x86RDI)}, nil
		case in.Op == x86asm.JMP && mi.hasTo:
			// A jump to the function's own start is a sibling call of
			// itself: the prologue runs again.
			if _, ext := externCall(X86_64, l.fm, mi); !ext && mi.target > l.fm.Start && mi.target < l.fm.End {
				return Term{Kind: TermBranch, Then: liftLabel(mi.target)}, nil
			}
			// A sibling call: the callee returns to this function's caller.
			if err := l.call(mi); err != nil {
				return Term{}, err
			}
			return Term{Kind: TermReturn, Value: regValue(l.rf.resultColor(l.fm.Sig.Result))}, nil
		case in.Op == x86asm.SYSCALL:
			num, ok := l.konst[x86RAX]
			if !ok {
				return Term{}, l.unsupported(in)
			}
			if num == x86ExitGroup {
				return Term{Kind: TermExit, Value: regValue(x86RDI)}, nil
			}
			info, known := x86SyscallInfo[num]
			if !known {
				return Term{}, l.unsupported(in)
			}
			sargs := make([]Value, len(info.regs))
			for i, r := range info.regs {
				sargs[i] = regValue(r)
			}
			l.define(Inst{Op: OpSys, Dst: regValue(x86RAX), Target: info.name, Args: sargs})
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
			if err := l.call(mi); err != nil {
				return Term{}, err
			}
		case mi.bmi != nil:
			if err := l.bmi(mi.bmi); err != nil {
				return Term{}, err
			}
		case mi.builtin != nil:
			for _, b := range mi.builtin.insts {
				l.define(b)
			}
			l.flags, l.cqo = nil, false
		case in.Op == x86asm.LEA && l.fm.Data[mi.at+mi.size-4] != "":
			// lea r, [rip + constant]: the encoder's OpDataAddr.
			dst, err := l.location(in.Args[0])
			if err != nil || dst.Kind != VReg {
				return Term{}, l.unsupported(in)
			}
			l.define(Inst{Op: OpDataAddr, Dst: dst, Target: l.fm.Data[mi.at+mi.size-4]})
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

// call lifts a direct call (or sibling-call jump) to a function start:
// the callee reads its parameters from their argument colors.
func (l *x86Lifter) call(mi *machineInst) error {
	var name string
	var sig Signature
	if ext, ok := externCall(X86_64, l.fm, mi); ok {
		name, sig = ext.Symbol, ext.Sig
	} else if callee, ok := l.byStart[mi.target]; ok {
		name, sig = callee.Name, callee.Sig
	} else {
		return fmt.Errorf("call to %#x", mi.target)
	}
	args, err := liftCallArgs(l.rf, name, sig)
	if err != nil {
		return err
	}
	if name == rtWrite {
		// Freestanding code's write (freestanding.go).
		l.emit(Inst{Op: OpSys, Dst: regValue(x86RAX), Target: sysWrite, Args: args})
	} else {
		l.emit(Inst{Op: OpCall, Dst: regValue(l.rf.resultColor(sig.Result)), Target: name, Args: args})
	}
	l.flags, l.cqo = nil, false
	l.zero, l.low, l.konst, l.addr, l.sum = map[int]bool{}, map[int]Value{}, map[int]uint64{}, map[int][2]Value{}, map[int][2]Value{}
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
		dst, err := l.location(in.Args[0])
		if err != nil {
			return err
		}
		src, err := l.location(in.Args[1])
		if err != nil {
			return err
		}
		l.define(Inst{Op: OpMov, Dst: dst, A: src})
		return nil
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
			if a, ok := l.memR10(m); ok {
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
		if op == x86asm.CMP {
			if b, err = l.operand(in.Args[1]); err != nil {
				return err
			}
		} else if in.Args[1] != in.Args[0] {
			return l.unsupported(in)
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
