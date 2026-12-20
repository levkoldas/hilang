package backend

import (
	"math/bits"

	"hilang/internal/bv"
)

func immediate(v uint64) Value { return Value{Kind: Immediate, Imm: v} }

// isPureOp reports whether op computes its result from its operands alone.
// Div, Mod and the checked operations are pure but may trap; see
// isSpeculatable.
func isPureOp(op Opcode) bool {
	switch op {
	case OpMov, OpAdd, OpSub, OpMul, OpMulHi, OpUMulHi, OpDiv, OpMod, OpAnd, OpOr, OpXor,
		OpShl, OpSar, OpSetEq, OpSetNe, OpSetLt, OpSetLe, OpSetGt, OpSetGe, OpSelect,
		OpPopcnt, OpClz, OpCtz, OpAndNot, OpAddChecked, OpSubChecked, OpMulChecked:
		return true
	}
	return isFloatOp(op)
}

// Exit statuses of the arithmetic traps (choices.md C2).
const (
	overflowExitCode      = 74
	stackOverflowExitCode = 75
	divZeroExitCode       = 76
	// generationExitCode is generation_check's trap: a generational
	// reference whose epoch is not its slot's generation (stale).
	generationExitCode = 79
)

// isCheckedOp reports whether op exits with overflowExitCode when its
// signed result does not fit in 64 bits.
func isCheckedOp(op Opcode) bool {
	return op == OpAddChecked || op == OpSubChecked || op == OpMulChecked
}

// wrapping is the modular opcode computing a checked opcode's result when
// it does not overflow; other opcodes map to themselves.
func wrapping(op Opcode) Opcode {
	switch op {
	case OpAddChecked:
		return OpAdd
	case OpSubChecked:
		return OpSub
	case OpMulChecked:
		return OpMul
	}
	return op
}

// checkedOverflows reports whether a checked inst with constant operands
// traps; ok is false when an operand is not a constant.
func checkedOverflows(inst *Inst) (overflows, ok bool) {
	if inst.A.Kind != Immediate || inst.B.Kind != Immediate {
		return false, false
	}
	_, fits := evalOp(inst.Op, inst.A.Imm, inst.B.Imm)
	return !fits, true
}

// isFloatOp reports whether op is a binary64 operation (OpFAdd..OpFloatToInt).
func isFloatOp(op Opcode) bool { return op >= OpFAdd && op <= OpFloatToInt }

// isUnaryFloatOp reports whether the float operation op reads only A.
func isUnaryFloatOp(op Opcode) bool {
	return op == OpFSqrt || op == OpIntToFloat || op == OpFloatToInt
}

// evalFloat evaluates a binary64 operation (bv.EvalOp). It declines
// results that are NaN: NaN payloads differ between targets, so only the
// hardware may make one.
func evalFloat(op Opcode, a, b uint64) (uint64, bool) {
	if !isFloatOp(op) {
		return 0, false
	}
	return bv.EvalOp(op.String(), a, b)
}

// isSpeculatable reports whether inst may execute on paths where the original
// program would not have executed it: pure, and never trapping.
func isSpeculatable(inst *Inst) bool {
	if !isPureOp(inst.Op) {
		return false
	}
	if inst.Op == OpDiv || inst.Op == OpMod {
		return safeDivisor(inst.B)
	}
	if isCheckedOp(inst.Op) {
		overflows, ok := checkedOverflows(inst)
		return ok && !overflows
	}
	return true
}

// hasSideEffect reports whether inst must execute even when its result is
// unused: impure calls, argv parsing, possibly trapping divisions, stores
// and arena resets. Allocations and loads are removable when unused.
func hasSideEffect(inst *Inst, pure map[string]bool) bool {
	switch inst.Op {
	case OpCall:
		return !pure[inst.Target]
	case OpStore, OpHeapReset, OpStoreByte, OpSys, OpFence, OpAtomic, OpSpawn, OpJoin, OpRegionExit, OpFreeTop, OpPrefetch,
		OpMMIORead, OpMMIOWrite, OpCallIndirect, OpFrameStore, OpBlockStore:
		// A device read changes the device (a FIFO pops, a status
		// clears): it runs even when its value is unused.
		return true
	case OpFrameLoad, OpBlockLoad:
		// A variable index, or a constant outside the block, traps.
		return inst.A.Kind != Immediate || inst.A.Imm >= inst.C.Imm
	case OpVector:
		return vectorStores(inst) // a reduction or fold only reads
	case OpDiv, OpMod:
		return !safeDivisor(inst.B)
	case OpAddChecked, OpSubChecked, OpMulChecked:
		overflows, ok := checkedOverflows(inst)
		return !ok || overflows
	}
	return false
}

// safeDivisor reports whether dividing by v can never trap.
func safeDivisor(v Value) bool {
	return v.Kind == Immediate && v.Imm != 0 && v.Imm != ^uint64(0)
}

func isCommutative(op Opcode) bool {
	switch op {
	case OpAdd, OpMul, OpMulHi, OpUMulHi, OpAnd, OpOr, OpXor, OpSetEq, OpSetNe, OpAddChecked, OpMulChecked:
		return true
	}
	return false
}

func isSetOp(op Opcode) bool { return op >= OpSetEq && op <= OpSetGe }

// evalOp evaluates a pure binary opcode. It reports false when the operation
// traps (signed overflow of a checked operation, division by zero or
// MinInt / -1). It dispatches on the opcode: bv.EvalOp, which defines the
// same operations by name, is reached only for the binary64 ones.
func evalOp(op Opcode, a, b uint64) (uint64, bool) {
	switch op {
	case OpMov:
		return a, true
	case OpAdd:
		return a + b, true
	case OpSub:
		return a - b, true
	case OpMul:
		return a * b, true
	case OpMulHi:
		return mulHiSigned(a, b), true
	case OpUMulHi:
		hi, _ := bits.Mul64(a, b)
		return hi, true
	case OpAnd:
		return a & b, true
	case OpOr:
		return a | b, true
	case OpXor:
		return a ^ b, true
	case OpShl:
		return a << (b & 63), true
	case OpSar:
		return uint64(int64(a) >> (b & 63)), true
	case OpPopcnt:
		return uint64(bits.OnesCount64(a)), true
	case OpClz:
		return uint64(bits.LeadingZeros64(a)), true
	case OpCtz:
		return uint64(bits.TrailingZeros64(a)), true
	case OpAndNot:
		return a &^ b, true
	case OpAddChecked:
		r := a + b
		return r, (a^r)&(b^r)>>63 == 0
	case OpSubChecked:
		r := a - b
		return r, (a^b)&(a^r)>>63 == 0
	case OpMulChecked:
		r := a * b
		return r, mulHiSigned(a, b) == uint64(int64(r)>>63)
	case OpDiv, OpMod:
		if b == 0 || (a == 1<<63 && b == ^uint64(0)) {
			return 0, false
		}
		if op == OpDiv {
			return uint64(int64(a) / int64(b)), true
		}
		return uint64(int64(a) % int64(b)), true
	case OpSetEq:
		return boolWord(a == b), true
	case OpSetNe:
		return boolWord(a != b), true
	case OpSetLt:
		return boolWord(int64(a) < int64(b)), true
	case OpSetLe:
		return boolWord(int64(a) <= int64(b)), true
	case OpSetGt:
		return boolWord(int64(a) > int64(b)), true
	case OpSetGe:
		return boolWord(int64(a) >= int64(b)), true
	}
	if isFloatOp(op) {
		return bv.EvalOp(op.String(), a, b)
	}
	return 0, false
}

// mulHiSigned is the high word of the signed 128-bit product (Hacker's
// Delight 8-3).
func mulHiSigned(a, b uint64) uint64 {
	hi, _ := bits.Mul64(a, b)
	if int64(a) < 0 {
		hi -= b
	}
	if int64(b) < 0 {
		hi -= a
	}
	return hi
}

func boolWord(c bool) uint64 {
	if c {
		return 1
	}
	return 0
}

// targetHasMulHi reports whether the target encodes OpMulHi and OpUMulHi
// natively.
func targetHasMulHi(t Target) bool {
	switch t {
	case X86_64, AArch64, RISCV64:
		return true
	}
	return false
}

// opCost approximates the latency of an operation on a modern out-of-order
// core; extraction minimizes the sum over the selected expression tree.
func opCost(op Opcode) int {
	switch op {
	case OpMul:
		return 3
	case OpAddChecked, OpSubChecked:
		return 2
	case OpMulChecked:
		return 4
	case OpMulHi, OpUMulHi:
		return 4
	case OpDiv, OpMod:
		return 40
	case OpSelect:
		return 2
	case OpFAdd, OpFSub, OpFMul, OpIntToFloat, OpFloatToInt:
		return 4
	case OpFEq, OpFNe, OpFLt, OpFLe:
		return 3
	case OpFDiv, OpFSqrt:
		return 15
	}
	return 1
}

func isPowerOfTwo(v uint64) bool { return v != 0 && v&(v-1) == 0 }

func log2(v uint64) uint64 { return uint64(bits.TrailingZeros64(v)) }

// signedMagic computes the multiplier M and shift s for signed division by
// the constant d (|d| >= 2, d not a power of two in magnitude is not required)
// following Hacker's Delight, 2nd ed., Figure 10-1, extended to 64 bits:
// q = (mulhi(n, M) [+n if d>0, M<0] [-n if d<0, M>0]) >>s s, then add 1 when
// that is negative.
func signedMagic(d int64) (m int64, s uint64) {
	const two63 = uint64(1) << 63
	ad := uint64(d)
	if d < 0 {
		ad = -ad
	}
	t := two63 + uint64(d)>>63
	anc := t - 1 - t%ad
	p := 63
	q1, r1 := two63/anc, two63-(two63/anc)*anc
	q2, r2 := two63/ad, two63-(two63/ad)*ad
	for {
		p++
		q1, r1 = 2*q1, 2*r1
		if r1 >= anc {
			q1++
			r1 -= anc
		}
		q2, r2 = 2*q2, 2*r2
		if r2 >= ad {
			q2++
			r2 -= ad
		}
		delta := ad - r2
		if !(q1 < delta || (q1 == delta && r1 == 0)) {
			break
		}
	}
	m = int64(q2 + 1)
	if d < 0 {
		m = -m
	}
	return m, uint64(p - 64)
}
