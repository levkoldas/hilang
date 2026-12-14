package backend

import "math/bits"

// AArch64 immediate forms (Arm ARM C6.2): constants that fit an
// instruction's immediate field are encoded there instead of being built
// in a scratch register first.

// armBitmask encodes v as a logical (bitmask) immediate: a rotated run of
// ones replicated across 2, 4, …, 64-bit elements. It returns the N:immr:imms
// fields as N<<12 | immr<<6 | imms (LLVM's processLogicalImmediate).
func armBitmask(v uint64) (uint32, bool) {
	if v == 0 || v == ^uint64(0) {
		return 0, false
	}
	size := 64
	for size > 2 {
		half := size / 2
		mask := uint64(1)<<half - 1
		if v&mask != v>>half&mask {
			break
		}
		size = half
	}
	mask := ^uint64(0) >> (64 - size)
	v &= mask
	var rot, ones int
	if isShiftedMask(v) {
		rot = bits.TrailingZeros64(v)
		ones = bits.TrailingZeros64(^(v >> rot))
	} else {
		v |= ^mask
		if !isShiftedMask(^v) {
			return 0, false
		}
		lead := bits.LeadingZeros64(^v)
		rot = 64 - lead
		ones = lead + bits.TrailingZeros64(^v) - (64 - size)
	}
	immr := uint32(size-rot) & uint32(size-1)
	nimms := ^uint32(size-1)<<1 | uint32(ones-1)
	n := (nimms>>6)&1 ^ 1
	return n<<12 | immr<<6 | nimms&0x3f, true
}

func isShiftedMask(v uint64) bool {
	if v == 0 {
		return false
	}
	m := (v - 1) | v
	return (m+1)&m == 0
}

// armDecodeBitmask is the value of the N:immr:imms fields of a 64-bit
// logical immediate (the Arm ARM's DecodeBitMasks), ok false when the
// fields are reserved.
func armDecodeBitmask(n, immr, imms uint32) (uint64, bool) {
	combined := n<<6 | ^imms&0x3f
	if combined == 0 {
		return 0, false
	}
	length := 31 - bits.LeadingZeros32(combined)
	if length < 1 {
		return 0, false
	}
	size := uint32(1) << length
	levels := size - 1
	s, r := imms&levels, immr&levels
	if s == levels {
		return 0, false
	}
	mask := ^uint64(0) >> (64 - size)
	elem := uint64(1)<<(s+1) - 1
	if r != 0 {
		elem = (elem>>r | elem<<(size-r)) & mask
	}
	out := uint64(0)
	for i := uint32(0); i < 64; i += size {
		out |= elem << i
	}
	return out, true
}

// armAddSubImm returns the imm12/shift fields (sh<<22 | imm12<<10) of an
// add/sub immediate holding v, if one does.
func armAddSubImm(v uint64) (uint32, bool) {
	switch {
	case v < 1<<12:
		return uint32(v) << 10, true
	case v < 1<<24 && v&0xfff == 0:
		return 1<<22 | uint32(v>>12)<<10, true
	}
	return 0, false
}

// emitMovImm materialises a 64-bit constant in the fewest instructions:
// one movz or movn when a single half-word differs from all-zeros or
// all-ones, one orr from xzr for a bitmask immediate, otherwise movz (or
// movn, whichever starts from more matching half-words) and movk for the
// remaining half-words.
func (e *armEncoder) emitMovImm(rd int, value uint64) {
	zeros, ones := 0, 0
	for hw := range 4 {
		switch uint16(value >> (16 * hw)) {
		case 0:
			zeros++
		case 0xffff:
			ones++
		}
	}
	if zeros < 3 && ones < 3 {
		if f, ok := armBitmask(value); ok {
			e.emitWord(0xb2000000 | f<<10 | armXZR<<5 | uint32(rd)) // orr xd, xzr, #value
			return
		}
	}
	inverted := ones > zeros
	fill := uint16(0)
	if inverted {
		fill = 0xffff
	}
	if uint64(fill)*0x0001000100010001 == value {
		// All zeros or all ones: one movz or movn.
		if inverted {
			e.emitWord(0x92800000 | uint32(rd)) // movn xd, #0
		} else {
			e.emitWord(0xd2800000 | uint32(rd)) // movz xd, #0
		}
		return
	}
	first := true
	for hw := range 4 {
		chunk := uint16(value >> (16 * hw))
		if chunk == fill {
			continue
		}
		switch {
		case first && inverted:
			e.emitWord(0x92800000 | uint32(hw)<<21 | uint32(^chunk)<<5 | uint32(rd)) // movn
		case first:
			e.emitWord(0xd2800000 | uint32(hw)<<21 | uint32(chunk)<<5 | uint32(rd)) // movz
		default:
			e.emitWord(0xf2800000 | uint32(hw)<<21 | uint32(chunk)<<5 | uint32(rd)) // movk
		}
		first = false
	}
}
