package backend

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/cert"
	"hilang/internal/hash"
)

// Register-allocation validation after Rideau and Leroy, "Validating
// Register Allocation and Spilling" (CC 2010). The allocator (allocator.
// rewrite) keeps blocks and their order and maps each instruction to one
// instruction, except that rematerialized and coalesced Movs disappear;
// operands become colors, stack slots or immediates. checkAllocation
// re-derives, by a backward dataflow, the equations variable = location
// that after needs for computing what before computes, and fails when an
// instruction of after destroys one of them.

// equation states that before's variable v is held by after's location
// loc (a color, a stack slot, or the immediate a rematerialized constant
// became).
type equation struct {
	v   int
	loc Value
}

// The transfer scans the live equations frequently. Keep them contiguous
// and unique; their order is not part of the dataflow state.
type equations []equation

func (s *equations) add(e equation) {
	if !slices.Contains(*s, e) {
		*s = append(*s, e)
	}
}

func (s *equations) remove(i int) {
	a := *s
	a[i] = a[len(a)-1]
	*s = a[:len(a)-1]
}

func (s equations) equal(t equations) bool {
	if len(s) != len(t) {
		return false
	}
	if slices.Equal(s, t) {
		return true
	}
	for _, e := range s {
		if !slices.Contains(t, e) {
			return false
		}
	}
	return true
}

// checkAllocation validates after against before by a backward dataflow
// of equation sets {(variable, location)}: at each point, the equations
// that must hold for after to compute what before computes. Instructions
// align one-to-one per block, skipping before's Movs that after deleted
// (a deleted v = u substitutes u for v in the set; a deleted v = #k
// requires every equation of v to name #k and removes them). The
// allocator's witness deleted lists, per block, the indices of before's
// deleted instructions, which makes the alignment exact; a nil witness
// (a parsed function without one) aligns greedily. A wrong witness can
// only fail the check: the dataflow still validates every equation. For
// an aligned pair x = op(args) / l = op(locs): remove (x, l); fail if any
// remaining equation mentions x or location l, or a location clobbered by
// the instruction (clobberMask); then add (args[i], locs[i]). Join: union
// of successors' sets. At entry the set must be empty. Iterated to a
// fixpoint over the CFG in post-order.
func checkAllocation(before, after *Function, rf *regFile, deleted [][]int) error {
	fail := func(b *Block, format string, args ...any) error {
		return fmt.Errorf("backend: regalloc check %s: block %s: %s", before.Name, b.Label, fmt.Sprintf(format, args...))
	}
	if len(before.Blocks) != len(after.Blocks) || !before.Signature().Equal(after.Signature()) {
		return fmt.Errorf("backend: regalloc check %s: block structure changed", before.Name)
	}
	if deleted != nil && len(deleted) != len(before.Blocks) {
		return fmt.Errorf("backend: regalloc check %s: witness has %d blocks, want %d", before.Name, len(deleted), len(before.Blocks))
	}
	for i := range before.Blocks {
		bb, ab := &before.Blocks[i], &after.Blocks[i]
		bt, at := bb.Term, ab.Term
		if bb.Label != ab.Label || bt.Kind != at.Kind || bt.Cmp != at.Cmp || bt.Then != at.Then || bt.Else != at.Else {
			return fail(bb, "terminator changed")
		}
	}
	cfg := reachableCFG(before)
	in := make([]equations, len(before.Blocks))
	var small [8]equation
	scratch := equations(small[:0])
	for changed := true; changed; {
		changed = false
		for k := len(cfg.rpo) - 1; k >= 0; k-- {
			bi := cfg.rpo[k]
			scratch = scratch[:0]
			for i, s := range cfg.succ[bi] {
				if i == 0 {
					scratch = append(scratch, in[s]...)
					continue
				}
				for _, e := range in[s] {
					scratch.add(e)
				}
			}
			var witness []int
			if deleted != nil {
				witness = deleted[bi]
			}
			if err := transferBlock(&before.Blocks[bi], &after.Blocks[bi], witness, deleted != nil, &scratch, rf, fail); err != nil {
				return err
			}
			if !scratch.equal(in[bi]) {
				// Hand off the new state and reuse the old one's storage.
				scratch, in[bi] = in[bi], scratch
				changed = true
			}
		}
	}
	if len(in[0]) != 0 {
		return fail(&before.Blocks[0], "%d equations live at entry", len(in[0]))
	}
	return nil
}

// transferBlock walks one aligned block backwards, updating eqs in place.
// With exact, witness lists the deleted instructions.
func transferBlock(bb, ab *Block, witness []int, exact bool, eqs *equations, rf *regFile, fail func(*Block, string, ...any) error) error {
	use := func(bv, av Value) error {
		if bv.Kind != VReg {
			if bv != av {
				return fail(bb, "operand %v became %v", bv, av)
			}
			return nil
		}
		if av.Kind == NoValue {
			return fail(bb, "operand %v vanished", bv)
		}
		eqs.add(equation{bv.ID, av})
		return nil
	}
	if err := termUses(&bb.Term, &ab.Term, use); err != nil {
		return err
	}
	ai := len(ab.Insts) - 1
	var deleted bitset
	var local [4]uint64
	if len(witness) != 0 {
		if n := (len(bb.Insts) + 63) >> 6; n <= len(local) {
			deleted = local[:n]
		} else {
			deleted = newBitset(len(bb.Insts))
		}
		for _, i := range witness {
			if uint(i) < uint(len(bb.Insts)) {
				deleted.set(i)
			}
		}
	}
	for bi := len(bb.Insts) - 1; bi >= 0; bi-- {
		b := &bb.Insts[bi]
		var pair bool
		if exact {
			pair = deleted == nil || !deleted.has(bi)
			if !pair && (b.Op != OpMov || b.Dst.Kind != VReg) {
				return fail(bb, "witness deletes a non-move at %d", bi)
			}
			if pair && (ai < 0 || !aligned(b, &ab.Insts[ai])) {
				return fail(bb, "misaligned at %d", bi)
			}
		} else {
			pair = ai >= 0 && aligned(b, &ab.Insts[ai])
		}
		if pair {
			a := &ab.Insts[ai]
			ai--
			remove := -1
			clobbered := clobberMask(rf, a)
			for i, e := range *eqs {
				switch {
				case b.Dst.Kind == VReg && e.v == b.Dst.ID:
					if e.loc == a.Dst {
						remove = i // this definition supplies the equation
						continue
					}
					return fail(bb, "%s %v: %v needed in %v", b.Op, b.Dst, b.Dst, e.loc)
				case a.Dst.Kind != NoValue && e.loc == a.Dst:
					return fail(bb, "%s %v overwrites %v holding v%d", b.Op, a.Dst, e.loc, e.v)
				case e.loc.Kind == VReg && (e.loc.ID < 0 || e.loc.ID >= 64):
					return fail(bb, "%s uses out-of-range register %v", b.Op, e.loc)
				case e.loc.Kind == VReg && clobbered&(1<<uint(e.loc.ID)) != 0:
					return fail(bb, "%s clobbers %v holding v%d", b.Op, e.loc, e.v)
				}
			}
			if remove >= 0 {
				eqs.remove(remove)
			}
			if b.Dst.Kind != VReg && b.Dst != a.Dst {
				return fail(bb, "destination %v became %v", b.Dst, a.Dst)
			}
			if err := instUses(b, a, use); err != nil {
				return err
			}
			continue
		}
		if b.Op != OpMov || b.Dst.Kind != VReg {
			return fail(bb, "misaligned at %d", bi)
		}
		// A deleted move v = a: every equation of v now needs a.
		if b.A.Kind == VReg && b.A.ID == b.Dst.ID {
			continue
		}
		// Removal swaps in the last element, which has already been
		// visited when walking backwards.
		for i := len(*eqs) - 1; i >= 0; i-- {
			e := (*eqs)[i]
			if e.v != b.Dst.ID {
				continue
			}
			if b.A.Kind == VReg {
				replacement := equation{b.A.ID, e.loc}
				if !slices.Contains(*eqs, replacement) {
					(*eqs)[i] = replacement
					continue
				}
			} else if e.loc != b.A {
				return fail(bb, "deleted move %v = %v but %v is needed in %v", b.Dst, b.A, b.Dst, e.loc)
			}
			eqs.remove(i)
		}
	}
	if ai >= 0 {
		return fail(bb, "misaligned: %d extra instructions", ai+1)
	}
	return nil
}

// aligned reports whether after instruction a is the image of before
// instruction b: same operation and shape.
func aligned(b, a *Inst) bool {
	return b.Op == a.Op && b.Cmp == a.Cmp && b.Target == a.Target && len(b.Args) == len(a.Args) && len(b.Phi) == 0
}

// instUses pairs the operands b and a read; operand fields an operation
// does not read (forEachUse) must be unchanged.
func instUses(b, a *Inst, use func(bv, av Value) error) error {
	callLike := isCall(b.Op) || b.Op == OpSys || b.Op == OpAtomic || b.Op == OpSpawn || b.Op == OpJoin
	// An indirect call reads its code address (A) and its arguments.
	read := [4]bool{!callLike || b.Op == OpCallIndirect, !callLike, !callLike, !callLike && (b.Op == OpSelect || b.Op == OpVector)}
	bf, af := [4]Value{b.A, b.B, b.C, b.D}, [4]Value{a.A, a.B, a.C, a.D}
	for k := range bf {
		if !read[k] {
			if bf[k] != af[k] {
				return fmt.Errorf("backend: regalloc check: %s field %v became %v", b.Op, bf[k], af[k])
			}
			continue
		}
		if err := use(bf[k], af[k]); err != nil {
			return err
		}
	}
	for i := range b.Args {
		if !callLike && b.Op != OpVector {
			if b.Args[i] != a.Args[i] {
				return fmt.Errorf("backend: regalloc check: %s argument %v became %v", b.Op, b.Args[i], a.Args[i])
			}
			continue
		}
		if err := use(b.Args[i], a.Args[i]); err != nil {
			return err
		}
	}
	return nil
}

func termUses(b, a *Term, use func(bv, av Value) error) error {
	switch b.Kind {
	case TermReturn, TermExit:
		return use(b.Value, a.Value)
	case TermIf:
		if err := use(b.A, a.A); err != nil {
			return err
		}
		return use(b.B, a.B)
	}
	return nil
}

// regFileByKey inverts regFileKey (regfile.go).
func regFileByKey(key string) (*regFile, error) {
	target, idx, indexed := strings.Cut(key, ":")
	var variants *regFileVariants
	switch Target(target) {
	case X86_64:
		variants = &x86Files
	case AArch64:
		variants = &armFiles
	case RISCV64:
		variants = &riscvFiles
	case BPF:
		if !indexed {
			return &bpfRegFile, nil
		}
	case WASM32, WASM64:
		if !indexed {
			return &wasmRegFile, nil
		}
	}
	if variants == nil || !indexed {
		return nil, fmt.Errorf("backend: bad register file %q", key)
	}
	i, err := strconv.Atoi(idx)
	if err != nil || i < 0 || i >= len(variants) {
		return nil, fmt.Errorf("backend: bad register file %q", key)
	}
	return &variants[i], nil
}

// relEquations: a register allocation validated by checkAllocation; the
// payload is the register file key, before, after and the deletion
// witness (encodeWitness), NUL-separated.
const relEquations = "equations"

// encodeWitness writes one line per block, each terminated by a newline,
// of the space-separated indices the allocator deleted.
func encodeWitness(deleted [][]int) string {
	var sb strings.Builder
	for _, blk := range deleted {
		for i, d := range blk {
			if i > 0 {
				sb.WriteByte(' ')
			}
			sb.WriteString(strconv.Itoa(d))
		}
		sb.WriteByte('\n')
	}
	return sb.String()
}

// decodeWitness inverts encodeWitness.
func decodeWitness(s string) ([][]int, error) {
	deleted := [][]int{}
	if s == "" {
		return deleted, nil
	}
	if !strings.HasSuffix(s, "\n") {
		return nil, fmt.Errorf("backend: equations claim: unterminated witness")
	}
	for line := range strings.SplitSeq(strings.TrimSuffix(s, "\n"), "\n") {
		blk := []int{}
		for f := range strings.FieldsSeq(line) {
			d, err := strconv.Atoi(f)
			if err != nil {
				return nil, fmt.Errorf("backend: equations claim: witness: %w", err)
			}
			blk = append(blk, d)
		}
		deleted = append(deleted, blk)
	}
	return deleted, nil
}

// validateAllocatedLocations ensures every VReg color in after belongs to rf's
// allocatable GPR/FP registers (in [0, 63]) and every StackSlot is 8-byte aligned.
func validateAllocatedLocations(after *Function, rf *regFile) error {
	allowed := rf.avail | rf.fpAvail
	checkVal := func(b *Block, v Value) error {
		switch v.Kind {
		case VReg:
			if v.ID < 0 || v.ID >= 64 || allowed&(1<<uint(v.ID)) == 0 {
				return fmt.Errorf("backend: regalloc check %s/%s: illegal register color r%d", after.Name, b.Label, v.ID)
			}
		case StackSlot:
			if v.ID < 0 || v.ID%8 != 0 {
				return fmt.Errorf("backend: regalloc check %s/%s: unaligned stack slot %v", after.Name, b.Label, v)
			}
		}
		return nil
	}
	for bi := range after.Blocks {
		b := &after.Blocks[bi]
		for ii := range b.Insts {
			in := &b.Insts[ii]
			if err := checkVal(b, in.Dst); err != nil {
				return err
			}
			var ferr error
			forEachUse(in, func(u *Value) {
				if ferr == nil {
					ferr = checkVal(b, *u)
				}
			})
			if ferr != nil {
				return ferr
			}
		}
		var ferr error
		forEachTermUse(&b.Term, func(u *Value) {
			if ferr == nil {
				ferr = checkVal(b, *u)
			}
		})
		if ferr != nil {
			return ferr
		}
	}
	return nil
}

// checkEquationsPayload re-runs checkAllocation on a claim payload and binds
// the embedded before/after functions to the claim's before/after hashes.
func checkEquationsPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	parts := strings.SplitN(string(payload), "\x00", 4)
	if len(parts) != 4 {
		return fmt.Errorf("backend: equations claim: want 4 parts")
	}
	rf, err := regFileByKey(parts[0])
	if err != nil {
		return err
	}
	before, err := ParseFunction(parts[1])
	if err != nil {
		return err
	}
	after, err := ParseFunction(parts[2])
	if err != nil {
		return err
	}
	if beforeHash != (hash.Hash{}) && before.Hash() != beforeHash {
		return fmt.Errorf("backend: equations claim: before function does not match claim digest")
	}
	if afterHash != (hash.Hash{}) && after.Hash() != afterHash {
		return fmt.Errorf("backend: equations claim: after function does not match claim digest")
	}
	deleted, err := decodeWitness(parts[3])
	if err != nil {
		return err
	}
	if err := validateAllocatedLocations(after, rf); err != nil {
		return err
	}
	if err := checkAllocation(before, after, rf, deleted); err != nil {
		return err
	}
	cfg := analyzeCFG(after)
	_, err = checkLIRTypes(after, rf, cfg, len(cfg.loops) == 0)
	return err
}

// ClaimCheckers are the backend's claim checkers for cert.ReflCert.Verify:
// relations whose payloads only the backend can re-check.
func ClaimCheckers() map[string]cert.ClaimChecker {
	return map[string]cert.ClaimChecker{
		relEquations:     checkEquationsPayload,
		relDecoded:       checkDecodedPayload,
		relRanges:        checkRangesPayload,
		relBlockOrder:    checkBlockOrderPayload,
		relCallSummary:   checkCallSummaryPayload,
		relConstResult:   checkConstResultPayload,
		relReference:     checkBuildPayload,
		relOverflow:      checkOverflowPayload,
		relBPFStack:      checkBPFStackPayload,
		relWasmValidated: checkWasmValidatedPayload,
		relWitness:       checkWitnessPayload,
	}
}
