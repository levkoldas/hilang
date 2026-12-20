package backend

// Bit-test branches and selects: instruction selection fuses `t = and x, y`
// into the branch or select that tests t against zero, when that is t's
// only use, so the target tests the shared bits of x and y without
// computing t (x and y dominate the and, hence its user): x86-64
// `test x, y` and AArch64 `tst x, y` set the flags of x & y, which the
// branch (Jcc, B.cond) or select (CMOVcc, CSEL) then reads. The user
// becomes CondTestZ (true when x & y == 0) or CondTestNZ, and the and is
// deleted. A RISC-V branch compares two registers, so there the and stays
// (andi + beqz); WebAssembly and eBPF keep it too.

// nativeBitTest reports whether target t branches on a bit test.
func nativeBitTest(t Target) bool { return t == X86_64 || t == "" || t == AArch64 }

// bitTestCond is the bit-test predicate equivalent to testing a value
// against zero with cmp and b, if there is one.
func bitTestCond(cmp Cond, b Value) (Cond, bool) {
	switch {
	case cmp == CondNZ, cmp == CondNe && b == immediate(0):
		return CondTestNZ, true
	case cmp == CondEq && b == immediate(0):
		return CondTestZ, true
	}
	return 0, false
}

// formTestBranches fuses every eligible and into its branch or select
// (see above).
func formTestBranches(m *Module) {
	if !nativeBitTest(m.Target) {
		return
	}
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		var uses map[int]int
		var def map[int][2]int // and result → its block and index
		fused := false
		// fuse rewrites the test (cmp, a, b) of a branch or select into
		// a bit test of the and defining a, when that and has no other use.
		fuse := func(cmp *Cond, a, b *Value) {
			if a.Kind != VReg {
				return
			}
			cond, ok := bitTestCond(*cmp, *b)
			if !ok {
				return
			}
			if uses == nil {
				uses, def = useCounts(fn), map[int][2]int{}
				for di := range fn.Blocks {
					for ii, inst := range fn.Blocks[di].Insts {
						if inst.Op == OpAnd && inst.Dst.Kind == VReg {
							def[inst.Dst.ID] = [2]int{di, ii}
						}
					}
				}
			}
			at, ok := def[a.ID]
			if !ok || uses[a.ID] != 1 {
				return
			}
			and := &fn.Blocks[at[0]].Insts[at[1]]
			x, y := and.A, and.B
			if x.Kind != VReg {
				x, y = y, x
			}
			if x.Kind != VReg {
				return
			}
			*cmp, *a, *b = cond, x, y
			// The and has no use left: marked here, removed below.
			and.Dst = Value{}
			fused = true
		}
		for bi := range fn.Blocks {
			blk := &fn.Blocks[bi]
			for ii := range blk.Insts {
				if in := &blk.Insts[ii]; in.Op == OpSelect {
					fuse(&in.Cmp, &in.A, &in.B)
				}
			}
			if t := &blk.Term; t.Kind == TermIf {
				fuse(&t.Cmp, &t.A, &t.B)
			}
		}
		if !fused {
			continue
		}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			kept := b.Insts[:0]
			for _, inst := range b.Insts {
				if inst.Op == OpAnd && inst.Dst.Kind == NoValue {
					continue
				}
				kept = append(kept, inst)
			}
			b.Insts = kept
		}
	}
}
