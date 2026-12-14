package backend

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"hilang/internal/hash"
)

// Targets without an overflow flag (RISC-V, Wasm, eBPF) receive their
// checked arithmetic as MIR: expandOverflowChecks replaces each checked
// add, sub and mul the optimizer left by the wrapping operation and a test
// branching to the function's overflow exit, a cold block exiting with
// overflowExitCode. x86-64 and AArch64 encode the checked operations with
// their flags instead (jo, b.vs).
//
//   - a + b overflows iff (b < 0) ≠ (a + b < a); a − b iff (b > 0) ≠
//     (a − b < a) (Hacker's Delight 2-13). Against a constant c the test
//     is one comparison of the result with a.
//   - a · c for a constant c ∉ {−1, 0, 1} overflows iff a lies outside
//     [⌈MinInt/c⌉, ⌊MaxInt/c⌋] (two comparisons).
//   - a · b otherwise: with a high-multiply instruction (RISC-V mulh) iff
//     mulhi(a, b) ≠ (a · b) >>s 63; without one iff a ≠ 0 and either
//     a = −1 ∧ b = MinInt or (a · b) / a ≠ b (the quotient by a ∉ {0, −1}
//     cannot fault and is exact only without overflow).

// relOverflow proves expandOverflowChecks lowered checked arithmetic on a
// target without hardware overflow flags: the payload holds mulHi, flush,
// and the before and after MIR texts separated by NUL bytes.
const relOverflow = "overflow-lowering"

func overflowProof(before, after *Function, mulHi, flush bool) (ruleClaim, bool) {
	if !before.Signature().Equal(after.Signature()) {
		return ruleClaim{}, false
	}
	var hdr [2]byte
	if mulHi {
		hdr[0] = 1
	}
	if flush {
		hdr[1] = 1
	}
	p := append([]byte{}, hdr[:]...)
	p = before.appendText(p)
	p = append(p, 0)
	p = after.appendText(p)
	if checkOverflowPayload(before.Hash(), after.Hash(), p) != nil {
		return ruleClaim{}, false
	}
	return ruleClaim{relation: relOverflow, lhs: p}, true
}

func checkOverflowPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	if len(payload) < 3 {
		return fmt.Errorf("backend: overflow-lowering claim: truncated payload")
	}
	mulHi, flush := payload[0] != 0, payload[1] != 0
	bText, aText, ok := strings.Cut(string(payload[2:]), "\x00")
	if !ok {
		return fmt.Errorf("backend: overflow-lowering claim: want before and after texts")
	}
	before, err := ParseFunction(bText)
	if err != nil {
		return err
	}
	after, err := ParseFunction(aText)
	if err != nil {
		return err
	}
	if beforeHash != (hash.Hash{}) && before.Hash() != beforeHash {
		return fmt.Errorf("backend: overflow-lowering claim: before function does not match claim digest")
	}
	if afterHash != (hash.Hash{}) && after.Hash() != afterHash {
		return fmt.Errorf("backend: overflow-lowering claim: after function does not match claim digest")
	}
	if err := verifySSA(before); err != nil {
		return err
	}
	if err := verifySSA(after); err != nil {
		return err
	}
	replay := cloneFunction(before)
	expandFunctionOverflow(replay, mulHi, flush)
	if replay.Hash() != after.Hash() {
		return fmt.Errorf("backend: overflow-lowering claim: replayed expansion differs from after")
	}
	return nil
}

// flagOverflow reports whether t's encoder checks overflow with flags.
func flagOverflow(t Target) bool { return t == X86_64 || t == AArch64 || t == "" }

// expandOverflowChecks lowers every checked operation of m's functions on
// targets without overflow flags.
func expandOverflowChecks(m *Module) {
	if flagOverflow(m.Target) {
		return
	}
	flush := m.flushesOutput()
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		expandFunctionOverflow(fn, targetHasMulHi(m.Target), flush && !isRuntimeFunction(fn.Name))
	}
}

type overflowExpander struct {
	fn     *Function
	used   map[string]bool
	next   int // next free VReg
	trap   string
	mulHi  bool
	bi     int     // block being split
	blocks []Block // blocks the current check appended, in layout order
}

// expandFunctionOverflow expands fn's checked operations; with flush the
// overflow exit first writes the pending output (io.go).
func expandFunctionOverflow(fn *Function, mulHi, flush bool) {
	x := &overflowExpander{fn: fn, used: labelSet(fn), next: maxVReg(fn) + 1, mulHi: mulHi}
	for bi := 0; bi < len(fn.Blocks); bi++ {
		k := slices.IndexFunc(fn.Blocks[bi].Insts, func(inst Inst) bool { return isCheckedOp(inst.Op) })
		if k < 0 {
			continue
		}
		x.split(bi, k)
	}
	if x.trap != "" {
		trap := Block{Label: x.trap, Cold: true, Term: Term{Kind: TermExit, Value: immediate(overflowExitCode)}}
		if flush {
			trap.Insts = []Inst{{Op: OpCall, Dst: x.vreg(), Target: rtFlush}}
		}
		fn.Blocks = append(fn.Blocks, trap)
	}
}

func (x *overflowExpander) vreg() Value {
	v := Value{Kind: VReg, ID: x.next}
	x.next++
	return v
}

// trapLabel is the function's overflow exit, created on first use.
func (x *overflowExpander) trapLabel() string {
	if x.trap == "" {
		x.trap = uniqueLabel(x.fn, x.used, "overflow_trap")
	}
	return x.trap
}

// split rewrites the checked instruction k of block bi: the block keeps
// what precedes it, the wrapping operation and the test; a new block
// continues with the rest and the original terminator.
func (x *overflowExpander) split(bi, k int) {
	fn := x.fn
	orig := &fn.Blocks[bi]
	inst := orig.Insts[k]
	rest := Block{Label: uniqueLabel(fn, x.used, orig.Label+".ok"), Insts: slices.Clone(orig.Insts[k+1:]),
		Term: orig.Term, Cold: orig.Cold, Hot: orig.Hot}
	for _, s := range successorLabels(&orig.Term) {
		for si := range fn.Blocks {
			if fn.Blocks[si].Label == s {
				renamePhiPred(&fn.Blocks[si], orig.Label, rest.Label)
			}
		}
	}
	orig.Insts = append(orig.Insts[:k:k], Inst{Op: wrapping(inst.Op), Dst: inst.Dst, A: inst.A, B: inst.B})
	x.bi, x.blocks = bi, nil
	x.check(inst, rest.Label)
	fn.Blocks = slices.Insert(fn.Blocks, bi+1, append(x.blocks, rest)...)
}

// at appends ops to the block the test is being built in.
func (x *overflowExpander) at() *Block {
	if len(x.blocks) == 0 {
		return &x.fn.Blocks[x.bi]
	}
	return &x.blocks[len(x.blocks)-1]
}

func (x *overflowExpander) emit(op Opcode, a, b Value) Value {
	d := x.vreg()
	blk := x.at()
	blk.Insts = append(blk.Insts, Inst{Op: op, Dst: d, A: a, B: b})
	return d
}

// branch ends the current test block: overflow when a cmp b holds,
// otherwise on to the next test block (or ok when last).
func (x *overflowExpander) branch(cmp Cond, a, b Value, last bool, ok string) {
	next := ok
	if !last {
		next = uniqueLabel(x.fn, x.used, x.fn.Blocks[x.bi].Label+".ck")
	}
	x.at().Term = Term{Kind: TermIf, Cmp: cmp, A: a, B: b, Then: x.trapLabel(), Else: next}
	if !last {
		x.blocks = append(x.blocks, Block{Label: next, Cold: x.fn.Blocks[x.bi].Cold})
	}
}

// pass ends the current test block in a jump to ok: no overflow.
func (x *overflowExpander) pass(cmp Cond, a, b Value, ok string) {
	next := uniqueLabel(x.fn, x.used, x.fn.Blocks[x.bi].Label+".ck")
	x.at().Term = Term{Kind: TermIf, Cmp: cmp, A: a, B: b, Then: ok, Else: next}
	x.blocks = append(x.blocks, Block{Label: next, Cold: x.fn.Blocks[x.bi].Cold})
}

func (x *overflowExpander) check(inst Inst, ok string) {
	a, b, d := inst.A, inst.B, inst.Dst
	switch inst.Op {
	case OpAddChecked:
		if a.Kind == Immediate {
			a, b = b, a
		}
		switch {
		case b.Kind == Immediate && int64(b.Imm) > 0:
			x.branch(CondLt, d, a, true, ok)
		case b.Kind == Immediate && int64(b.Imm) < 0:
			x.branch(CondGt, d, a, true, ok)
		case b.Kind == Immediate:
			x.at().Term = Term{Kind: TermBranch, Then: ok}
		default:
			neg, less := x.emit(OpSetLt, b, immediate(0)), x.emit(OpSetLt, d, a)
			x.branch(CondNe, neg, less, true, ok)
		}
	case OpSubChecked:
		switch {
		case b.Kind == Immediate && int64(b.Imm) > 0:
			x.branch(CondGt, d, a, true, ok)
		case b.Kind == Immediate && int64(b.Imm) < 0:
			x.branch(CondLt, d, a, true, ok)
		case b.Kind == Immediate:
			x.at().Term = Term{Kind: TermBranch, Then: ok}
		default:
			pos, less := x.emit(OpSetGt, b, immediate(0)), x.emit(OpSetLt, d, a)
			x.branch(CondNe, pos, less, true, ok)
		}
	default:
		if a.Kind == Immediate {
			a, b = b, a
		}
		switch {
		case b.Kind == Immediate:
			c := int64(b.Imm)
			switch c {
			case 0, 1:
				x.at().Term = Term{Kind: TermBranch, Then: ok}
			case -1:
				x.branch(CondEq, a, immediate(1<<63), true, ok)
			default:
				lo, hi := math.MinInt64/c, math.MaxInt64/c
				if lo > hi {
					lo, hi = hi, lo
				}
				x.branch(CondLt, a, immediate(uint64(lo)), false, ok)
				x.branch(CondGt, a, immediate(uint64(hi)), true, ok)
			}
		case x.mulHi:
			high, sign := x.emit(OpMulHi, a, b), x.emit(OpSar, d, immediate(63))
			x.branch(CondNe, high, sign, true, ok)
		default:
			x.pass(CondEq, a, immediate(0), ok)
			minusOne := uniqueLabel(x.fn, x.used, x.fn.Blocks[x.bi].Label+".ck")
			divide := uniqueLabel(x.fn, x.used, x.fn.Blocks[x.bi].Label+".ck")
			x.at().Term = Term{Kind: TermIf, Cmp: CondEq, A: a, B: immediate(^uint64(0)), Then: minusOne, Else: divide}
			cold := x.fn.Blocks[x.bi].Cold
			x.blocks = append(x.blocks, Block{Label: minusOne, Cold: cold})
			x.branch(CondEq, b, immediate(1<<63), true, ok)
			x.blocks = append(x.blocks, Block{Label: divide, Cold: cold})
			q := x.emit(OpDiv, d, a)
			x.branch(CondNe, q, b, true, ok)
		}
	}
}
