package backend

// Bit counting and and-not, selected for the target CPU at compile time.
//
// OpPopcnt, OpClz and OpCtz reach the encoders only when the target CPU
// executes them with an instruction (or, for x86-64 clz/ctz without
// lzcnt/tzcnt, bsr/bsf plus a conditional move). Otherwise expandBitCounts
// rewrites them, before optimization, into the branch-free shift-and-mask
// sequences of Hacker's Delight (2nd ed., §5-1 "counting 1-bits", Figure
// 5-2, and §5-3 "counting leading and trailing 0's"): O(log w) operations
// for w = 64 bits, no tables and no loops. The optimizer then folds and
// schedules them like any other arithmetic.
//
// OpAndNot is formed after optimization (formAndNot) only where one
// instruction computes it: x86-64 with BMI1 (andn), AArch64 (bic) and
// RISC-V with Zbb (andn).

// nativeBitCount reports whether target t with CPU features cpu encodes the
// bit-count operation op directly.
func nativeBitCount(t Target, cpu Features, op Opcode) bool {
	switch t {
	case X86_64, "":
		return op != OpPopcnt || cpu.Has(FeaturePOPCNT)
	case AArch64, WASM32, WASM64:
		return true
	case RISCV64:
		return cpu.Has(FeatureZbb)
	}
	return false
}

// nativeAndNot reports whether target t with CPU features cpu has an
// and-not instruction.
func nativeAndNot(t Target, cpu Features) bool {
	switch t {
	case X86_64, "":
		return cpu.Has(FeatureBMI1)
	case AArch64:
		return true
	case RISCV64:
		return cpu.Has(FeatureZbb)
	}
	return false
}

const (
	popMask1  = 0x5555555555555555
	popMask2  = 0x3333333333333333
	popMask4  = 0x0f0f0f0f0f0f0f0f
	popOnes01 = 0x0101010101010101
)

// expandBitCounts rewrites the bit-count operations m's target CPU has no
// instruction for. The backend has an arithmetic but no logical right
// shift; every arithmetic shift below either reads a non-negative value
// or has the sign copies it shifts in cleared by the following mask (see
// the comments), so it computes the logical shift.
func expandBitCounts(m *Module) {
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		next := maxVReg(fn) + 1
		reg := func() Value {
			v := regValue(next)
			next++
			return v
		}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			var out []Inst
			for _, inst := range b.Insts {
				if (inst.Op != OpPopcnt && inst.Op != OpClz && inst.Op != OpCtz) || nativeBitCount(m.Target, m.CPU, inst.Op) {
					out = append(out, inst)
					continue
				}
				emit := func(op Opcode, a, b Value) Value {
					d := reg()
					out = append(out, Inst{Op: op, Dst: d, A: a, B: b})
					return d
				}
				x := inst.A
				switch inst.Op {
				case OpClz:
					// Smear the leading one bit rightwards; the zeros left
					// above it are the leading zeros. A negative x smears
					// to all ones (clz 0), so the arithmetic shifts are right.
					for _, s := range []uint64{1, 2, 4, 8, 16, 32} {
						x = emit(OpOr, x, emit(OpSar, x, immediate(s)))
					}
					x = emit(OpXor, x, immediate(^uint64(0)))
				case OpCtz:
					// The trailing zeros of x are the ones of ^x & (x − 1);
					// for x = 0 that is all 64 bits.
					x = emit(OpAnd, emit(OpXor, x, immediate(^uint64(0))), emit(OpSub, x, immediate(1)))
				}
				// Figure 5-2. The mask after each shift clears the bits a
				// sign copy can reach (bit 63 of M1, bits 62–63 of M2); the
				// nibble sums and the final product are non-negative.
				x = emit(OpSub, x, emit(OpAnd, emit(OpSar, x, immediate(1)), immediate(popMask1)))
				x = emit(OpAdd, emit(OpAnd, x, immediate(popMask2)), emit(OpAnd, emit(OpSar, x, immediate(2)), immediate(popMask2)))
				x = emit(OpAnd, emit(OpAdd, x, emit(OpSar, x, immediate(4))), immediate(popMask4))
				x = emit(OpMul, x, immediate(popOnes01))
				out = append(out, Inst{Op: OpSar, Dst: inst.Dst, A: x, B: immediate(56)})
			}
			b.Insts = out
		}
	}
}

// expandMulHigh rewrites OpMulHi and OpUMulHi on targets without a
// high-product instruction (Wasm, eBPF) into four 32×32→64-bit products
// (Hacker's Delight 2nd ed., §8-2 "multiword multiplication"): with
// a = a₁·2³² + a₀ and b = b₁·2³² + b₀ in unsigned halves, the middle
// column (a₀b₀ >> 32) + lo(a₀b₁) + lo(a₁b₀) is below 3·2³², and the high
// word is a₁b₁ + hi(a₀b₁) + hi(a₁b₀) + (middle >> 32). The signed high
// word subtracts b where a is negative and a where b is negative (§8-3).
// Every arithmetic shift by 32 below is masked to its low 32 bits or reads
// a non-negative value, so it computes the logical shift.
func expandMulHigh(m *Module) {
	if targetHasMulHi(m.Target) {
		return
	}
	const low32 = 0xffffffff
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		next := maxVReg(fn) + 1
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			var out []Inst
			for _, inst := range b.Insts {
				if inst.Op != OpMulHi && inst.Op != OpUMulHi {
					out = append(out, inst)
					continue
				}
				emit := func(op Opcode, a, b Value) Value {
					d := regValue(next)
					next++
					out = append(out, Inst{Op: op, Dst: d, A: a, B: b, pos: inst.pos, scope: inst.scope})
					return d
				}
				lo := func(x Value) Value { return emit(OpAnd, x, immediate(low32)) }
				hi := func(x Value) Value { return lo(emit(OpSar, x, immediate(32))) }
				a0, a1, b0, b1 := lo(inst.A), hi(inst.A), lo(inst.B), hi(inst.B)
				p01, p10 := emit(OpMul, a0, b1), emit(OpMul, a1, b0)
				mid := emit(OpAdd, emit(OpAdd, hi(emit(OpMul, a0, b0)), lo(p01)), lo(p10))
				h := emit(OpAdd, emit(OpAdd, emit(OpMul, a1, b1), hi(p01)), emit(OpAdd, hi(p10), emit(OpSar, mid, immediate(32))))
				if inst.Op == OpMulHi {
					negA := emit(OpAnd, emit(OpSar, inst.A, immediate(63)), inst.B)
					negB := emit(OpAnd, emit(OpSar, inst.B, immediate(63)), inst.A)
					h = emit(OpSub, emit(OpSub, h, negA), negB)
				}
				out = append(out, Inst{Op: OpMov, Dst: inst.Dst, A: h, pos: inst.pos, scope: inst.scope})
			}
			b.Insts = out
		}
	}
}

// formAndNot fuses x & (y ^ −1), when the xor has no other use, into
// OpAndNot on targets with an and-not instruction, and deletes the xor.
func formAndNot(m *Module) {
	if !nativeAndNot(m.Target, m.CPU) {
		return
	}
	for fi := range m.Functions {
		fn := &m.Functions[fi]
		uses := useCounts(fn)
		inverted := map[int]Value{} // single-use xor result → the value it inverts
		for bi := range fn.Blocks {
			for _, inst := range fn.Blocks[bi].Insts {
				if inst.Op != OpXor || inst.Dst.Kind != VReg || uses[inst.Dst.ID] != 1 {
					continue
				}
				switch {
				case inst.B.Kind == Immediate && inst.B.Imm == ^uint64(0) && inst.A.Kind == VReg:
					inverted[inst.Dst.ID] = inst.A
				case inst.A.Kind == Immediate && inst.A.Imm == ^uint64(0) && inst.B.Kind == VReg:
					inverted[inst.Dst.ID] = inst.B
				}
			}
		}
		fused := map[int]bool{} // xors folded into an and-not
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				if inst.Op != OpAnd {
					continue
				}
				if y, ok := inverted[inst.B.ID]; ok && inst.B.Kind == VReg && inst.A.Kind == VReg {
					fused[inst.B.ID] = true
					inst.Op, inst.B = OpAndNot, y
				} else if y, ok := inverted[inst.A.ID]; ok && inst.A.Kind == VReg && inst.B.Kind == VReg {
					fused[inst.A.ID] = true
					inst.Op, inst.A, inst.B = OpAndNot, inst.B, y
				}
			}
		}
		if len(fused) == 0 {
			continue
		}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			kept := b.Insts[:0]
			for _, inst := range b.Insts {
				if inst.Op == OpXor && inst.Dst.Kind == VReg && fused[inst.Dst.ID] {
					continue
				}
				kept = append(kept, inst)
			}
			b.Insts = kept
		}
	}
}
