package verify

import (
	"math"
	"math/bits"
)

// The verifier's knowledge of a scalar, and of a pointer's offset
// (kernel/bpf/verifier.c: a register's signed and unsigned bounds, kept
// consistent by reg_bounds_sync, and the low bits its tnum knows are
// zero). The model runs one path and keeps, for every value on it, what
// the verifier knows of it there; the concrete value always lies within.
// It never knows more than the verifier: interval arithmetic over add,
// sub, mul, shifts by constants, and, or, xor, unsigned division and
// remainder by constants, byte swaps and loads of a width; a comparison
// with a constant bounds its register on the edge taken; a full 8-byte
// spill of a scalar keeps its bounds. Everything else is unknown. A
// stack pointer whose offset varies reaches memory only inside the 512
// bytes, aligned, and only where every byte of its range is initialized
// (the verifier without allow_uninit_stack).

// known reports whether the verifier knows v exactly (its value v.v).
func (v bpfVal) known() bool { return !v.vary }

// sRange is v's signed bounds.
func (v bpfVal) sRange() (int64, int64) {
	if !v.vary {
		return int64(v.v), int64(v.v)
	}
	return v.smin, v.smax
}

// uRange is v's unsigned bounds.
func (v bpfVal) uRange() (uint64, uint64) {
	if !v.vary {
		return v.v, v.v
	}
	return v.umin, v.umax
}

// lowZeros is the number of v's low bits known to be zero.
func (v bpfVal) lowZeros() int {
	if !v.vary {
		return bits.TrailingZeros64(v.v)
	}
	return int(v.tz)
}

// consistent reports whether v's value lies within its bounds.
func (v bpfVal) consistent() bool {
	smin, smax := v.sRange()
	umin, umax := v.uRange()
	tz := v.lowZeros()
	return smin <= int64(v.v) && int64(v.v) <= smax && umin <= v.v && v.v <= umax &&
		(tz >= 64 || v.v&(1<<tz-1) == 0)
}

// bpfVary is v bounded by smin..smax, umin..umax with tz low zero bits,
// each bound tightened by the other kind; bounds that admit one value
// make v that constant.
func bpfVary(v bpfVal, smin, smax int64, umin, umax uint64, tz int) bpfVal {
	tz = min(max(tz, 0), 64)
	for range 2 {
		if umax <= math.MaxInt64 || umin > math.MaxInt64 {
			// One sign throughout: the signed order is the unsigned.
			smin, smax = max(smin, int64(umin)), min(smax, int64(umax))
		}
		if smin >= 0 || smax < 0 {
			umin, umax = max(umin, uint64(smin)), min(umax, uint64(smax))
		}
	}
	if smin == smax || umin == umax {
		v.vary = false
		return v
	}
	v.vary, v.smin, v.smax, v.umin, v.umax, v.tz = true, smin, smax, umin, umax, uint8(tz)
	return v
}

// bpfUnknown is the scalar v of which the verifier knows nothing.
func bpfUnknown(v uint64) bpfVal {
	return bpfVary(bpfScalarVal(v), math.MinInt64, math.MaxInt64, 0, math.MaxUint64, 0)
}

// bpfWidth is the scalar v of which the verifier knows only that it fits
// in n bits: a zero-extended load of n/8 bytes.
func bpfWidth(v uint64, n int) bpfVal {
	if n >= 64 {
		return bpfUnknown(v)
	}
	return bpfVary(bpfScalarVal(v), 0, 1<<n-1, 0, 1<<n-1, 0)
}

func bpfAddSigned(a, b int64) (int64, bool) {
	s := a + b
	return s, (s > a) == (b > 0)
}

func bpfSubSigned(a, b int64) (int64, bool) {
	s := a - b
	return s, (s < a) == (b > 0)
}

// bpfOffset is pointer p moved by scalar s (sub: back): the offset's
// bounds are the sum's, unknown where it may overflow.
func bpfOffset(p, s bpfVal, sub bool) bpfVal {
	pmin, pmax := p.sRange()
	smin, smax := s.sRange()
	lo, ok1 := bpfAddSigned(pmin, smin)
	hi, ok2 := bpfAddSigned(pmax, smax)
	if sub {
		lo, ok1 = bpfSubSigned(pmin, smax)
		hi, ok2 = bpfSubSigned(pmax, smin)
	}
	if sub {
		p.v -= s.v
	} else {
		p.v += s.v
	}
	if !ok1 || !ok2 {
		lo, hi = math.MinInt64, math.MaxInt64
	}
	return bpfVary(p, lo, hi, 0, math.MaxUint64, min(p.lowZeros(), s.lowZeros()))
}

// bpfALUBounds is what the verifier knows of r, the scalar result of
// ALU operation op (offset off) on dst and src.
func bpfALUBounds(op byte, off int16, is64 bool, dst, src bpfVal, r uint64) bpfVal {
	out := bpfScalarVal(r)
	if dst.known() && src.known() {
		return out
	}
	if !is64 {
		return bpfVary(out, 0, math.MaxUint32, 0, math.MaxUint32, 0)
	}
	smin, smax := dst.sRange()
	umin, umax := dst.uRange()
	tsmin, tsmax := src.sRange()
	tumin, tumax := src.uRange()
	z, tz := dst.lowZeros(), src.lowZeros()
	full := func(tz int) bpfVal { return bpfVary(out, math.MinInt64, math.MaxInt64, 0, math.MaxUint64, tz) }
	ones := func(m uint64) uint64 { return 1<<bits.Len64(m) - 1 }
	switch op {
	case bpfOpADD:
		lo, ok1 := bpfAddSigned(smin, tsmin)
		hi, ok2 := bpfAddSigned(smax, tsmax)
		if !ok1 || !ok2 {
			lo, hi = math.MinInt64, math.MaxInt64
		}
		ulo, c1 := bits.Add64(umin, tumin, 0)
		uhi, c2 := bits.Add64(umax, tumax, 0)
		if c1 != 0 || c2 != 0 {
			ulo, uhi = 0, math.MaxUint64
		}
		return bpfVary(out, lo, hi, ulo, uhi, min(z, tz))
	case bpfOpSUB:
		lo, ok1 := bpfSubSigned(smin, tsmax)
		hi, ok2 := bpfSubSigned(smax, tsmin)
		if !ok1 || !ok2 {
			lo, hi = math.MinInt64, math.MaxInt64
		}
		ulo, uhi := uint64(0), uint64(math.MaxUint64)
		if umin >= tumax {
			ulo, uhi = umin-tumax, umax-tumin
		}
		return bpfVary(out, lo, hi, ulo, uhi, min(z, tz))
	case bpfOpMUL:
		if umax > math.MaxUint32 || tumax > math.MaxUint32 {
			return full(min(64, z+tz))
		}
		return bpfVary(out, math.MinInt64, math.MaxInt64, umin*tumin, umax*tumax, min(64, z+tz))
	case bpfOpLSH, bpfOpRSH, bpfOpARSH:
		if !src.known() {
			return full(0)
		}
		k := int(src.v & 63)
		switch op {
		case bpfOpLSH:
			if umax > math.MaxUint64>>k {
				return full(min(64, z+k))
			}
			return bpfVary(out, math.MinInt64, math.MaxInt64, umin<<k, umax<<k, min(64, z+k))
		case bpfOpRSH:
			return bpfVary(out, math.MinInt64, math.MaxInt64, umin>>k, umax>>k, max(z-k, 0))
		}
		return bpfVary(out, smin>>k, smax>>k, 0, math.MaxUint64, max(z-k, 0))
	case bpfOpAND:
		return bpfVary(out, math.MinInt64, math.MaxInt64, 0, min(umax, tumax), max(z, tz))
	case bpfOpOR:
		hi := uint64(math.MaxUint64)
		if m := max(umax, tumax); m != math.MaxUint64 {
			hi = ones(m)
		}
		return bpfVary(out, math.MinInt64, math.MaxInt64, max(umin, tumin), hi, min(z, tz))
	case bpfOpXOR:
		hi := uint64(math.MaxUint64)
		if m := max(umax, tumax); m != math.MaxUint64 {
			hi = ones(m)
		}
		return bpfVary(out, math.MinInt64, math.MaxInt64, 0, hi, min(z, tz))
	case bpfOpDIV:
		if off == 0 && src.known() && src.v != 0 {
			return bpfVary(out, math.MinInt64, math.MaxInt64, umin/src.v, umax/src.v, 0)
		}
	case bpfOpMOD:
		if off == 0 && src.known() && src.v != 0 {
			return bpfVary(out, math.MinInt64, math.MaxInt64, 0, min(umax, src.v-1), 0)
		}
	}
	return full(0)
}

// bpfRefine is dst once the 64-bit comparison op of it with the constant
// c went the way taken says: on that edge the verifier bounds dst by c.
func bpfRefine(dst bpfVal, op byte, c uint64, taken bool) bpfVal {
	if dst.known() {
		return dst
	}
	if !taken {
		op = map[byte]byte{bpfJmpJEQ: bpfJmpJNE, bpfJmpJNE: bpfJmpJEQ, bpfJmpJGT: bpfJmpJLE, bpfJmpJLE: bpfJmpJGT,
			bpfJmpJGE: bpfJmpJLT, bpfJmpJLT: bpfJmpJGE, bpfJmpJSGT: bpfJmpJSLE, bpfJmpJSLE: bpfJmpJSGT,
			bpfJmpJSGE: bpfJmpJSLT, bpfJmpJSLT: bpfJmpJSGE}[op]
	}
	smin, smax := dst.sRange()
	umin, umax := dst.uRange()
	switch op {
	case bpfJmpJEQ:
		return bpfScalarVal(c)
	case bpfJmpJGT:
		umin = max(umin, c+1)
	case bpfJmpJGE:
		umin = max(umin, c)
	case bpfJmpJLT:
		umax = min(umax, c-1)
	case bpfJmpJLE:
		umax = min(umax, c)
	case bpfJmpJSGT:
		smin = max(smin, int64(c)+1)
	case bpfJmpJSGE:
		smin = max(smin, int64(c))
	case bpfJmpJSLT:
		smax = min(smax, int64(c)-1)
	case bpfJmpJSLE:
		smax = min(smax, int64(c))
	default:
		return dst
	}
	return bpfVary(dst, smin, smax, umin, umax, dst.lowZeros())
}
