package backend

import (
	"fmt"
	"slices"
)

// mergeTails undoes llc's tail duplication in a lifted function: a block
// copied into its predecessors (a loop's exit test into its preheader and
// latch, which rotates the loop; a shared return into each path) leaves
// blocks ending in the same instructions and terminator. Wherever two
// blocks end alike, the common tail becomes one block both jump to. The
// lifted function's registers are the machine's locations, so two
// blocks ending in the same instructions over the same locations (the
// lifter's block-local temporaries renamed one-to-one) run the same
// computation from the same state into the same successors: the merged
// function makes every execution the same steps, and its value graph has
// the loops and joins of the code before duplication. Jumps to empty
// blocks are first followed to their targets, which likewise changes no
// execution. isTemp tells the lifter's temporaries, each defined and
// used in one block only.
func mergeTails(fn *Function, isTemp func(Value) bool) *Function {
	out := cloneFunction(fn)
	threadLiftedJumps(out)
	next := 0
	for {
		changed := false
		for i := 0; i < len(out.Blocks) && !changed; i++ {
			for j := i + 1; j < len(out.Blocks) && !changed; j++ {
				a, b := &out.Blocks[i], &out.Blocks[j]
				if a.Label == liftEntry || b.Label == liftEntry {
					continue
				}
				n, whole, ok, insts, term := commonTail(a, b, isTemp)
				// A test alone is a tail too (a rotated loop's guard and
				// latch on a machine whose branches compare registers);
				// a jump alone is not.
				if !ok || n == 0 && !whole && term.Kind != TermIf {
					continue
				}
				if whole {
					// Two copies of one block: one serves both.
					a.Insts, a.Term = insts, term
					redirect(out, b.Label, a.Label)
					out.Blocks = slices.Delete(out.Blocks, j, j+1)
					changed = true
					continue
				}
				label := fmt.Sprintf("tail%d", next)
				next++
				tail := Block{Label: label, Insts: insts, Term: term}
				a.Insts = a.Insts[: len(a.Insts)-n : len(a.Insts)-n]
				a.Term = Term{Kind: TermBranch, Then: label}
				b.Insts = b.Insts[: len(b.Insts)-n : len(b.Insts)-n]
				b.Term = Term{Kind: TermBranch, Then: label}
				out.Blocks = append(out.Blocks, tail)
				changed = true
			}
		}
		if !changed {
			return out
		}
		threadLiftedJumps(out)
	}
}

// threadLiftedJumps makes every edge to an empty block that only jumps go to
// that jump's final target, and drops the blocks no edge reaches.
func threadLiftedJumps(fn *Function) {
	byLabel := map[string]*Block{}
	for i := range fn.Blocks {
		byLabel[fn.Blocks[i].Label] = &fn.Blocks[i]
	}
	final := func(l string) string {
		for range len(fn.Blocks) {
			b := byLabel[l]
			if b == nil || len(b.Insts) != 0 || b.Term.Kind != TermBranch || b.Label == liftEntry || b.Term.Then == l {
				return l
			}
			l = b.Term.Then
		}
		return l
	}
	for i := range fn.Blocks {
		t := &fn.Blocks[i].Term
		switch t.Kind {
		case TermBranch:
			t.Then = final(t.Then)
		case TermIf:
			t.Then, t.Else = final(t.Then), final(t.Else)
			if t.Then == t.Else {
				*t = Term{Kind: TermBranch, Then: t.Then}
			}
		}
	}
	reached := map[string]bool{liftEntry: true}
	work := []string{liftEntry}
	for len(work) > 0 {
		b := byLabel[work[len(work)-1]]
		work = work[:len(work)-1]
		for _, s := range successorLabels(&b.Term) {
			if !reached[s] {
				reached[s] = true
				work = append(work, s)
			}
		}
	}
	fn.Blocks = slices.DeleteFunc(fn.Blocks, func(b Block) bool { return !reached[b.Label] })
}

// redirect makes every edge to label from go to to.
func redirect(fn *Function, from, to string) {
	for i := range fn.Blocks {
		t := &fn.Blocks[i].Term
		if t.Then == from {
			t.Then = to
		}
		if t.Kind == TermIf && t.Else == from {
			t.Else = to
		}
	}
}

// commonTail is the number of instructions a and b end alike in, their
// terminators alike (flip: b's is a's with its condition negated and its
// targets swapped), with whole reporting that the blocks are alike
// entirely; ok is false when their terminators differ. A tail's
// temporaries correspond one to one and are all defined in it. An
// operand that is a constant k in one block and a location r in the
// other is alike when the first block's last write of r before it moves
// k there (llc reads 0 from the zero register where the location holds
// it: a rotated loop's guard and its latch); the tail, insts and term,
// reads r, which holds the operand in both.
func commonTail(a, b *Block, isTemp func(Value) bool) (n int, whole, ok bool, insts []Inst, term Term) {
	ta, tb := &a.Term, &b.Term
	if ta.Kind != tb.Kind || ta.Kind != TermBranch && ta.Kind != TermIf {
		return 0, false, false, nil, Term{}
	}
	if ta.Kind == TermBranch && ta.Then != tb.Then {
		return 0, false, false, nil, Term{}
	}
	if ta.Kind == TermIf {
		alike := ta.Cmp == tb.Cmp && ta.Then == tb.Then && ta.Else == tb.Else
		flipped := negatedCond(ta.Cmp) != ta.Cmp && negatedCond(ta.Cmp) == tb.Cmp && ta.Then == tb.Else && ta.Else == tb.Then
		if !alike && !flipped {
			return 0, false, false, nil, Term{}
		}
	}
	// Temporaries renamed from a's to b's and back, scanning backwards.
	ab, ba := map[int]int{}, map[int]int{}
	pending := map[int]bool{} // a's temporaries used and not yet defined
	var same func(x, y Value, def bool) bool
	// holds reports whether blk's last write of location r before its
	// i-th instruction moves k there.
	holds := func(blk *Block, i int, r Value, k Value) bool {
		if r.Kind != VReg || k.Kind != Immediate || isTemp(r) {
			return false
		}
		for j := i - 1; j >= 0; j-- {
			if in := &blk.Insts[j]; in.Dst == r {
				return in.Op == OpMov && in.A == k
			}
		}
		return false
	}
	// operand is the tail's operand for a's x and b's y, read before
	// their ia-th and ib-th instructions: the location where one block
	// reads a constant the other's location holds.
	operand := func(x, y Value, ia, ib int) (Value, bool) {
		switch {
		case x.Kind == Immediate && holds(a, ia, y, x):
			return y, true
		case y.Kind == Immediate && holds(b, ib, x, y):
			return x, true
		}
		return x, same(x, y, false)
	}
	same = func(x, y Value, def bool) bool {
		if x.Kind != VReg || y.Kind != VReg || isTemp(x) != isTemp(y) {
			return x == y
		}
		if !isTemp(x) {
			return x.ID == y.ID
		}
		if m, ok := ab[x.ID]; ok && m != y.ID {
			return false
		}
		if m, ok := ba[y.ID]; ok && m != x.ID {
			return false
		}
		ab[x.ID], ba[y.ID] = y.ID, x.ID
		if def {
			delete(pending, x.ID)
		} else {
			pending[x.ID] = true
		}
		return true
	}
	term = *ta
	if ta.Kind == TermIf {
		var okA, okB bool
		la, lb := len(a.Insts), len(b.Insts)
		term.A, okA = operand(ta.A, tb.A, la, lb)
		term.B, okB = operand(ta.B, tb.B, la, lb)
		if !okA || !okB {
			return 0, false, false, nil, Term{}
		}
	}
	best := -1
	if len(pending) == 0 {
		best = 0
	}
	var picked []Inst // the tail's instructions, last first
	ia, ib := len(a.Insts)-1, len(b.Insts)-1
	for k := 1; ia >= 0 && ib >= 0; k, ia, ib = k+1, ia-1, ib-1 {
		x, y := &a.Insts[ia], &b.Insts[ib]
		if !sameInstShape(x, y) || !same(x.Dst, y.Dst, true) {
			break
		}
		in := *x
		alike := true
		for _, f := range [...]struct{ to, x, y *Value }{{&in.A, &x.A, &y.A}, {&in.B, &x.B, &y.B}, {&in.C, &x.C, &y.C}, {&in.D, &x.D, &y.D}} {
			v, ok := operand(*f.x, *f.y, ia, ib)
			*f.to, alike = v, alike && ok
		}
		if len(x.Args) > 0 {
			in.Args = slices.Clone(x.Args)
			for i := range x.Args {
				v, ok := operand(x.Args[i], y.Args[i], ia, ib)
				in.Args[i], alike = v, alike && ok
			}
		}
		if !alike {
			break
		}
		picked = append(picked, in)
		if len(pending) == 0 {
			best = k
		}
	}
	if best < 0 {
		return 0, false, false, nil, Term{}
	}
	insts = make([]Inst, best)
	for i := range best {
		insts[best-1-i] = picked[i]
	}
	return best, best == len(a.Insts) && best == len(b.Insts), true, insts, term
}

// sameInstShape compares the parts of two instructions that are not
// registers: operation, condition, target, argument count; phis never
// occur in lifted code.
func sameInstShape(x, y *Inst) bool {
	return x.Op == y.Op && x.Cmp == y.Cmp && x.Target == y.Target && len(x.Args) == len(y.Args) &&
		len(x.Phi) == 0 && len(y.Phi) == 0 && x.Dst.Kind == y.Dst.Kind
}

// negatedCond is the condition holding exactly when c does not, for the
// comparisons; c itself for the others.
func negatedCond(c Cond) Cond {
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
	case CondGt:
		return CondLe
	case CondTestZ:
		return CondTestNZ
	case CondTestNZ:
		return CondTestZ
	}
	return c
}
