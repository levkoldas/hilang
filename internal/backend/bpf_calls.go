package backend

import "strings"

// The Linux verifier's limits on bpf-to-bpf calls (kernel/bpf/verifier.c:
// check_max_stack_depth, MAX_CALL_FRAMES, MAX_BPF_STACK): the call graph
// has no cycle, a chain of calls is at most 8 frames deep counting the
// entry's, and the frames along a chain total at most 512 bytes, each
// rounded up to 32 bytes (one byte at least) as the verifier rounds it
// for the interpreter.
const (
	bpfMaxCallFrames  = 8
	bpfCombinedStack  = 512
	bpfFrameRoundUnit = 32
)

// bpfChains is what a function's calls need: the chain of the most frames
// and the chain of the most stack below and including it.
type bpfChains struct {
	deepest, largest []string
	stack            int
}

// checkBPFCalls rejects, before encoding, the call graphs of funcs from
// entry that the eBPF verifier rejects: recursion (CapRecursion), a chain
// deeper than bpfMaxCallFrames (CapDeepCalls) and a chain whose frames
// exceed bpfCombinedStack bytes (CapLargeFrames).
func checkBPFCalls(funcs []Function, entry string) error {
	byName := make(map[string]*Function, len(funcs))
	for i := range funcs {
		byName[funcs[i].Name] = &funcs[i]
	}
	traps := bpfTrapsOf(funcs, entry)
	done := map[string]*bpfChains{}
	onPath := map[string]bool{}
	var path []string
	var visit func(name string) (*bpfChains, error)
	visit = func(name string) (*bpfChains, error) {
		if c := done[name]; c != nil {
			return c, nil
		}
		if onPath[name] {
			at := len(path) - 1
			for path[at] != name {
				at--
			}
			cycle := append(append([]string(nil), path[at:]...), name)
			return nil, limitf(CapRecursion, "backend: eBPF forbids recursion, which the verifier rejects: %s", strings.Join(cycle, " → "))
		}
		fn := byName[name]
		onPath[name], path = true, append(path, name)
		var deepest, largest []string
		stack := 0
		for _, blk := range fn.Blocks {
			for _, inst := range blk.Insts {
				if inst.Op != OpCall || byName[inst.Target] == nil {
					continue
				}
				c, err := visit(inst.Target)
				if err != nil {
					return nil, err
				}
				if len(c.deepest) > len(deepest) {
					deepest = c.deepest
				}
				if c.stack > stack {
					largest, stack = c.largest, c.stack
				}
			}
		}
		onPath[name], path = false, path[:len(path)-1]
		frame := (max(traps.frameBytes(fn), 1) + bpfFrameRoundUnit - 1) / bpfFrameRoundUnit * bpfFrameRoundUnit
		c := &bpfChains{
			deepest: append([]string{name}, deepest...),
			largest: append([]string{name}, largest...),
			stack:   stack + frame,
		}
		done[name] = c
		return c, nil
	}
	if byName[entry] == nil {
		return nil
	}
	c, err := visit(entry)
	switch {
	case err != nil:
		return err
	case len(c.deepest) > bpfMaxCallFrames:
		return limitf(CapDeepCalls, "backend: the call chain %s is %d frames deep; the eBPF verifier allows %d", strings.Join(c.deepest, " → "), len(c.deepest), bpfMaxCallFrames)
	case c.stack > bpfCombinedStack:
		return limitf(CapLargeFrames, "backend: the call chain %s needs %d bytes of stack; the eBPF verifier allows %d along a chain", strings.Join(c.largest, " → "), c.stack, bpfCombinedStack)
	}
	return nil
}

// Ending the program. eBPF's exit ends the program only in the entry; in
// a subprogram it returns to the caller. A subprogram that may end the
// program (an exit, a bounds trap, or a call of such a subprogram: it
// raises) therefore takes, after its arguments, the address of a trap
// flag word of the entry's frame, which the entry zeroes first, and keeps
// it in a trap word of its own frame. It ends the program by setting the
// flag and returning with the status in r0; every call of a raising
// subprogram is followed by a check of the flag that returns at once,
// r0 unchanged, when it is set, so the entry exits with the status the
// subprogram chose (encode_bpf_isa.go encodes the sequences, mclift_bpf.go
// lifts each back as the exit or call it implements).

// bpfTraps is an eBPF module's trap convention: the entry and the
// subprograms that raise.
type bpfTraps struct {
	entry   string
	raising map[string]bool
}

// bpfTrapsOf finds the raising subprograms of funcs.
func bpfTrapsOf(funcs []Function, entry string) bpfTraps {
	t := bpfTraps{entry: entry, raising: map[string]bool{}}
	for changed := true; changed; {
		changed = false
		for i := range funcs {
			fn := &funcs[i]
			if fn.Name != entry && !t.raising[fn.Name] && t.raises(fn) {
				t.raising[fn.Name], changed = true, true
			}
		}
	}
	return t
}

// raises reports whether fn exits, may trap on a variable-index frame or
// block access, or calls a raising subprogram.
func (t bpfTraps) raises(fn *Function) bool {
	for _, b := range fn.Blocks {
		if b.Term.Kind == TermExit {
			return true
		}
		for _, inst := range b.Insts {
			switch inst.Op {
			case OpFrameLoad, OpFrameStore, OpBlockLoad, OpBlockStore:
				if inst.A.Kind != Immediate {
					return true
				}
			case OpCall:
				if t.raising[inst.Target] {
					return true
				}
			}
		}
	}
	return false
}

// word reports whether fn keeps a trap word: a raising subprogram the
// flag's address, the entry the flag when it calls a raising subprogram.
func (t bpfTraps) word(fn *Function) bool {
	if fn.Name != t.entry {
		return t.raising[fn.Name]
	}
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			if inst.Op == OpCall && t.raising[inst.Target] {
				return true
			}
		}
	}
	return false
}

// frameBytes is the size of fn's frame below r10: its frame blocks, spill
// slots and scratch words (bpfSpillBytes), then its trap word.
func (t bpfTraps) frameBytes(fn *Function) int {
	if t.word(fn) {
		return bpfSpillBytes(*fn) + 8
	}
	return bpfSpillBytes(*fn)
}
