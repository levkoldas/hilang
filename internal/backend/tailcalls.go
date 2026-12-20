package backend

import "fmt"

// Proper tail calls are a guarantee of the language (choices.md, "Proper
// tail calls"), not an optimization: a call in tail position — its result
// is the function's result and nothing of the caller runs after it —
// replaces the caller's activation on every target at every optimization
// level, so a chain of tail calls of any length runs in bounded stack.
//
// In MIR a tail call is a call ending its block whose terminator returns
// the call's result (TailCall). The builder joins the arms of an if or a
// match in a block of phis that returns, so a call in an arm reaches the
// return only through jumps and phis; the tail-calls stage
// (exposeTailCalls), which runs at every level after the optimizer,
// gives each such call a return of its own. Register allocation keeps
// the shape (it neither inserts nor moves code after a call), and the
// LIR check rejects a call left in tail position without it
// (hiddenTailCall). Each encoder turns the shape into a jump:
// native code tears its frame down and jumps (callee-pops stack
// arguments, so a tail call may pass more stack words than its caller
// received), Wasm uses return_call and return_call_indirect, LLVM IR
// musttail calls under tailcc (under the C convention with one uniform
// prototype on RISC-V, whose LLVM has no tailcc: codegen.llvmUniform),
// and eBPF jumps within one function to a copy of the callee
// (bpfTailCalls): its other calls form an acyclic graph of at most 8
// frames, so they stay bounded calls. The machine lifters check the
// jumps (checkTailJumps).

// TailCall returns the call ending b when b returns its result, or nil.
func TailCall(b *Block) *Inst {
	n := len(b.Insts)
	if n == 0 || b.Term.Kind != TermReturn {
		return nil
	}
	last := &b.Insts[n-1]
	if !isCall(last.Op) || last.Dst.Kind == NoValue || b.Term.Value != last.Dst {
		return nil
	}
	return last
}

// tailReturns reports whether the result of the call at index ci of
// block bi reaches a return with nothing else running after the call:
// only copies of it (moves, phis) and unconditional jumps lie between,
// and the return hands back one of the copies. jumps is the number of
// jumps crossed. index maps labels to block indices.
func tailReturns(fn *Function, index map[string]int, bi, ci int) (jumps int, ok bool) {
	var inline [8]Value
	carry := append(inline[:0], fn.Blocks[bi].Insts[ci].Dst)
	holds := func(v Value) bool {
		for _, c := range carry {
			if c == v {
				return true
			}
		}
		return false
	}
	set := func(dst Value, copied bool) {
		for i, c := range carry {
			if c == dst {
				carry = append(carry[:i], carry[i+1:]...)
				break
			}
		}
		if copied {
			carry = append(carry, dst)
		}
	}
	moves := func(insts []Inst) bool {
		for ii := range insts {
			in := &insts[ii]
			if in.Op != OpMov {
				return false
			}
			set(in.Dst, holds(in.A))
		}
		return true
	}
	b := &fn.Blocks[bi]
	if !moves(b.Insts[ci+1:]) {
		return 0, false
	}
	for range len(fn.Blocks) {
		switch b.Term.Kind {
		case TermReturn:
			return jumps, holds(b.Term.Value)
		case TermBranch:
		default:
			return 0, false
		}
		j, found := index[b.Term.Then]
		if !found {
			return 0, false
		}
		next := &fn.Blocks[j]
		// A block's phis read their arguments at once.
		phis := phiCount(next)
		var copiedInline [8]bool
		copied := copiedInline[:0]
		for ii := range phis {
			v, _ := phiArgFor(&next.Insts[ii], b.Label)
			copied = append(copied, holds(v))
		}
		for ii := range phis {
			set(next.Insts[ii].Dst, copied[ii])
		}
		if !moves(next.Insts[phis:]) {
			return 0, false
		}
		b = next
		jumps++
	}
	return 0, false
}

// exposeTailCalls gives every call in tail position a return of its own:
// a block ending in a call (perhaps followed by copies of its result)
// whose jumps lead, through blocks of phis and copies, to the return of
// the result returns it directly, and the join it jumped to forgets it.
// It reports whether it changed fn.
func exposeTailCalls(fn *Function) bool {
	index := blockIndex(fn)
	changed := false
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		if b.Term.Kind != TermBranch {
			continue
		}
		ci := len(b.Insts) - 1
		for ci >= 0 && b.Insts[ci].Op == OpMov {
			ci--
		}
		if ci < 0 || !isCall(b.Insts[ci].Op) || b.Insts[ci].Dst.Kind != VReg {
			continue
		}
		if _, ok := tailReturns(fn, index, bi, ci); !ok {
			continue
		}
		// The copies after the call fed only the path to the return,
		// which this block leaves.
		dropPhiPred(&fn.Blocks[index[b.Term.Then]], b.Label)
		b.Insts = b.Insts[:ci+1]
		b.Term = Term{Kind: TermReturn, Value: b.Insts[ci].Dst}
		changed = true
	}
	if changed {
		removeUnreachableBlocks(fn)
	}
	return changed
}

// exposeModuleTailCalls runs the tail-calls stage on every function of
// m, under translation validation; on eBPF it then turns the tail calls
// within a strongly connected component into jumps (bpfTailCalls).
func exposeModuleTailCalls(m *Module, rep *Report) error {
	for i := range m.Functions {
		fn := &m.Functions[i]
		if _, err := runStage(stageTailCalls, fn, m, rep, func() bool { return exposeTailCalls(fn) }); err != nil {
			return err
		}
	}
	if m.Target == BPF {
		return runModuleStage(stageTailCalls, m, rep, nil, func() error { return bpfTailCalls(m) })
	}
	return nil
}

// hiddenTailCall reports a call of fn in tail position without the tail
// call shape: its result reaches a return through jumps or copies.
func hiddenTailCall(fn *Function) error {
	var index map[string]int
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ci := range b.Insts {
			if !isCall(b.Insts[ci].Op) || b.Insts[ci].Dst.Kind == NoValue {
				continue
			}
			if ci == len(b.Insts)-1 && b.Term.Kind == TermReturn {
				continue // the shape, or a return of something else
			}
			if index == nil {
				index = blockIndex(fn)
			}
			if _, ok := tailReturns(fn, index, bi, ci); ok {
				return fmt.Errorf("backend: %s/%s: the call of %s in tail position does not end its block with the return of its result", fn.Name, b.Label, b.Insts[ci].Target)
			}
		}
	}
	return nil
}

// checkTailJumps checks that the lifted machine code fn makes its tail
// calls as jumps: a call whose result reaches a return with nothing else
// running after it (tailReturns) must end its block, lifted from a tail
// jump (jumped holds the labels of the blocks such calls end). A call
// instruction there would leave this function's frame on the stack for
// the callee's lifetime.
func checkTailJumps(fn *Function, jumped map[string]bool) error {
	var index map[string]int
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ci := range b.Insts {
			if !isCall(b.Insts[ci].Op) {
				continue
			}
			if ci == len(b.Insts)-1 && b.Term.Kind == TermReturn && jumped[b.Label] {
				continue
			}
			if index == nil {
				index = blockIndex(fn)
			}
			if _, ok := tailReturns(fn, index, bi, ci); ok {
				return fmt.Errorf("the call of %s in tail position returns into the frame: not a tail jump", b.Insts[ci].Target)
			}
		}
	}
	return nil
}
