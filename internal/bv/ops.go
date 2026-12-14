package bv

import (
	"math"
	"math/bits"
)

// EvalOp evaluates the pure MIR operation named op ("add", "sub", "mul",
// the checked "addck", "subck", "mulck", "mulhi", "umulhi", "div", "mod", "and",
// "or", "xor", "shl", "sar", "andn", "seteq".."setge", "popcnt", "clz",
// "ctz", "mov", and the binary64 operations "fadd".."ftoi") on a, b; ok is
// false when it traps (signed overflow of a checked operation, div/mod by
// zero or MinInt / -1), a float result is NaN (NaN payloads differ between
// targets) or op is unknown.
func EvalOp(op string, a, b uint64) (uint64, bool) {
	boolean := func(c bool) (uint64, bool) {
		if c {
			return 1, true
		}
		return 0, true
	}
	switch op {
	case "mov":
		return a, true
	case "add":
		return a + b, true
	case "sub":
		return a - b, true
	case "mul":
		return a * b, true
	case "mulhi":
		return mulHiSigned(a, b), true
	case "umulhi":
		hi, _ := bits.Mul64(a, b)
		return hi, true
	case "and":
		return a & b, true
	case "or":
		return a | b, true
	case "xor":
		return a ^ b, true
	case "shl":
		return a << (b & 63), true
	case "sar":
		return uint64(int64(a) >> (b & 63)), true
	case "popcnt":
		return uint64(bits.OnesCount64(a)), true
	case "clz":
		return uint64(bits.LeadingZeros64(a)), true
	case "ctz":
		return uint64(bits.TrailingZeros64(a)), true
	case "andn":
		return a &^ b, true
	case "addck":
		r := a + b
		return r, (a^r)&(b^r)>>63 == 0
	case "subck":
		r := a - b
		return r, (a^b)&(a^r)>>63 == 0
	case "mulck":
		r := a * b
		return r, mulHiSigned(a, b) == uint64(int64(r)>>63)
	case "div", "mod":
		if b == 0 || (a == 1<<63 && b == ^uint64(0)) {
			return 0, false
		}
		if op == "div" {
			return uint64(int64(a) / int64(b)), true
		}
		return uint64(int64(a) % int64(b)), true
	case "seteq":
		return boolean(a == b)
	case "setne":
		return boolean(a != b)
	case "setlt":
		return boolean(int64(a) < int64(b))
	case "setle":
		return boolean(int64(a) <= int64(b))
	case "setgt":
		return boolean(int64(a) > int64(b))
	case "setge":
		return boolean(int64(a) >= int64(b))
	}
	return evalFloat(op, a, b)
}

func evalFloat(op string, a, b uint64) (uint64, bool) {
	x, y := math.Float64frombits(a), math.Float64frombits(b)
	boolean := func(c bool) (uint64, bool) {
		if c {
			return 1, true
		}
		return 0, true
	}
	var r float64
	switch op {
	case "fadd":
		r = x + y
	case "fsub":
		r = x - y
	case "fmul":
		r = x * y
	case "fdiv":
		r = x / y
	case "fsqrt":
		r = math.Sqrt(x)
	case "feq":
		return boolean(x == y)
	case "fne":
		return boolean(x != y)
	case "flt":
		return boolean(x < y)
	case "fle":
		return boolean(x <= y)
	case "itof":
		r = float64(int64(a))
	case "ftoi":
		return FloatToInt(x), true
	default:
		return 0, false
	}
	if r != r {
		return 0, false
	}
	return math.Float64bits(r), true
}

// FloatToInt is truncation toward zero, saturating, NaN → 0.
func FloatToInt(f float64) uint64 {
	switch {
	case f != f:
		return 0
	case f >= 0x1p63:
		return math.MaxInt64
	case f < -0x1p63:
		return 1 << 63
	}
	return uint64(int64(f))
}

// mulHiSigned returns the high word of the signed 128-bit product.
func mulHiSigned(a, b uint64) uint64 {
	hi, _ := bits.Mul64(a, b)
	// Convert the unsigned high word to the signed one (Hacker's Delight 8-3).
	if int64(a) < 0 {
		hi -= b
	}
	if int64(b) < 0 {
		hi -= a
	}
	return hi
}
