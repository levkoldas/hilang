// Package codec implements the compressed-data passes of §34.3. The
// columns are the program's own std::codec columns (`store xs` of a
// constant list) and the codecs the instances of the class
// std::codec::Codec; the Go models below (plain, run-length, delta,
// frame-of-reference bit packing and dictionary encoding) give each
// encoding's size and page layout and cross-check the HILANG codecs.
package codec

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"sort"
)

// Encoded is a compressed column.
type Encoded struct {
	Codec string
	N     int
	// rle: Values/Runs; delta: First + Values (deltas); for: Ref, Width,
	// Packed; dict: Dict + Width + Packed codes.
	Values []int64
	Runs   []int
	First  int64
	Ref    int64
	Width  uint
	Packed []uint64
	Dict   []int64
}

// Codecs lists the modelled codecs; Stored those std::codec implements,
// among which codec-select chooses.
var (
	Codecs = []string{"plain", "rle", "delta", "for", "dict"}
	Stored = []string{"plain", "delta", "rle"}
)

func pack(xs []uint64, width uint) []uint64 {
	if width == 0 {
		return nil
	}
	out := make([]uint64, (uint(len(xs))*width+63)/64)
	for i, x := range xs {
		bit := uint(i) * width
		out[bit/64] |= x << (bit % 64)
		if bit%64+width > 64 {
			out[bit/64+1] |= x >> (64 - bit%64)
		}
	}
	return out
}

func unpack(words []uint64, width uint, n int) []uint64 {
	out := make([]uint64, n)
	if width == 0 {
		return out
	}
	mask := uint64(1)<<width - 1
	if width == 64 {
		mask = ^uint64(0)
	}
	for i := range out {
		bit := uint(i) * width
		x := words[bit/64] >> (bit % 64)
		if bit%64+width > 64 {
			x |= words[bit/64+1] << (64 - bit%64)
		}
		out[i] = x & mask
	}
	return out
}

func widthOf(x uint64) uint { return uint(bits.Len64(x)) }

// Encode compresses values with a codec.
func Encode(codec string, vs []int64) (Encoded, error) {
	e := Encoded{Codec: codec, N: len(vs)}
	switch codec {
	case "plain":
		e.Values = append([]int64(nil), vs...)
	case "rle":
		for _, v := range vs {
			if k := len(e.Values); k > 0 && e.Values[k-1] == v {
				e.Runs[k-1]++
			} else {
				e.Values = append(e.Values, v)
				e.Runs = append(e.Runs, 1)
			}
		}
	case "delta":
		if len(vs) > 0 {
			e.First = vs[0]
			for i := 1; i < len(vs); i++ {
				e.Values = append(e.Values, vs[i]-vs[i-1])
			}
		}
	case "for":
		if len(vs) == 0 {
			return e, nil
		}
		lo, hi := vs[0], vs[0]
		for _, v := range vs {
			lo, hi = min(lo, v), max(hi, v)
		}
		e.Ref = lo
		e.Width = widthOf(uint64(hi - lo))
		xs := make([]uint64, len(vs))
		for i, v := range vs {
			xs[i] = uint64(v - lo)
		}
		e.Packed = pack(xs, e.Width)
	case "dict":
		seen := map[int64]bool{}
		for _, v := range vs {
			if !seen[v] {
				seen[v] = true
				e.Dict = append(e.Dict, v)
			}
		}
		sort.Slice(e.Dict, func(i, j int) bool { return e.Dict[i] < e.Dict[j] })
		code := make(map[int64]uint64, len(e.Dict))
		for i, v := range e.Dict {
			code[v] = uint64(i)
		}
		if len(e.Dict) > 1 {
			e.Width = widthOf(uint64(len(e.Dict) - 1))
		}
		xs := make([]uint64, len(vs))
		for i, v := range vs {
			xs[i] = code[v]
		}
		e.Packed = pack(xs, e.Width)
	default:
		return e, fmt.Errorf("codec: unknown codec %q", codec)
	}
	return e, nil
}

// Decode restores the values.
func (e Encoded) Decode() []int64 {
	out := make([]int64, 0, e.N)
	switch e.Codec {
	case "plain":
		out = append(out, e.Values...)
	case "rle":
		for i, v := range e.Values {
			for range e.Runs[i] {
				out = append(out, v)
			}
		}
	case "delta":
		if e.N > 0 {
			x := e.First
			out = append(out, x)
			for _, d := range e.Values {
				x += d
				out = append(out, x)
			}
		}
	case "for":
		for _, x := range unpack(e.Packed, e.Width, e.N) {
			out = append(out, e.Ref+int64(x))
		}
	case "dict":
		for _, x := range unpack(e.Packed, e.Width, e.N) {
			out = append(out, e.Dict[x])
		}
	}
	return out
}

// Size is the encoded size in bytes (8-byte values, 4-byte run lengths,
// packed words, plus a 16-byte header).
func (e Encoded) Size() int {
	return 16 + 8*len(e.Values) + 4*len(e.Runs) + 8*len(e.Packed) + 8*len(e.Dict)
}

func equal(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Sum aggregates directly on the encoding (no decompression): Σ v·run for
// RLE, telescoping prefix sums for delta, n·ref + Σ offsets for FOR,
// Σ dict[code] for dictionaries.
func (e Encoded) Sum() int64 {
	var s int64
	switch e.Codec {
	case "plain":
		for _, v := range e.Values {
			s += v
		}
	case "rle":
		for i, v := range e.Values {
			s += v * int64(e.Runs[i])
		}
	case "delta":
		if e.N > 0 {
			x := e.First
			s = x
			for _, d := range e.Values {
				x += d
				s += x
			}
		}
	case "for":
		s = int64(e.N) * e.Ref
		for _, x := range unpack(e.Packed, e.Width, e.N) {
			s += int64(x)
		}
	case "dict":
		for _, x := range unpack(e.Packed, e.Width, e.N) {
			s += e.Dict[x]
		}
	}
	return s
}

// Filter evaluates v < bound on the encoding and returns the selection
// bitmap: per run for RLE, on packed offsets against bound − ref for FOR,
// on codes against the first code ≥ bound for sorted dictionaries.
func (e Encoded) Filter(bound int64) []bool {
	out := make([]bool, 0, e.N)
	switch e.Codec {
	case "plain":
		for _, v := range e.Values {
			out = append(out, v < bound)
		}
	case "rle":
		for i, v := range e.Values {
			for range e.Runs[i] {
				out = append(out, v < bound)
			}
		}
	case "delta":
		for _, v := range e.Decode() {
			out = append(out, v < bound)
		}
	case "for":
		for _, x := range unpack(e.Packed, e.Width, e.N) {
			out = append(out, bound > e.Ref && x < uint64(bound-e.Ref))
		}
	case "dict":
		cut := uint64(sort.Search(len(e.Dict), func(i int) bool { return e.Dict[i] >= bound }))
		for _, x := range unpack(e.Packed, e.Width, e.N) {
			out = append(out, x < cut)
		}
	}
	return out
}

// CheckLaws proves the codec laws on a column ("codec-law-check"):
// round-trip, canonicity (re-encoding the decoded data reproduces the
// encoding), operator (encoded sum = sum), predicate (encoded filter =
// filter) and composition (delta then FOR on the deltas round-trips).
func CheckLaws(codec string, vs []int64) error {
	e, err := Encode(codec, vs)
	if err != nil {
		return err
	}
	d := e.Decode()
	if !equal(d, vs) {
		return fmt.Errorf("codec: %s does not round-trip", codec)
	}
	e2, _ := Encode(codec, d)
	if fmt.Sprint(e2) != fmt.Sprint(e) {
		return fmt.Errorf("codec: %s encoding is not canonical", codec)
	}
	var want int64
	for _, v := range vs {
		want += v
	}
	if e.Sum() != want {
		return fmt.Errorf("codec: %s encoded sum %d ≠ %d", codec, e.Sum(), want)
	}
	for _, bound := range probeBounds(vs) {
		got := e.Filter(bound)
		for i, v := range vs {
			if got[i] != (v < bound) {
				return fmt.Errorf("codec: %s encoded predicate < %d wrong at %d", codec, bound, i)
			}
		}
	}
	if codec == "delta" && len(vs) > 1 {
		inner, _ := Encode("for", e.Values)
		re := Encoded{Codec: "delta", N: e.N, First: e.First, Values: inner.Decode()}
		if !equal(re.Decode(), vs) {
			return fmt.Errorf("codec: delta∘for does not round-trip")
		}
	}
	return nil
}

func probeBounds(vs []int64) []int64 {
	set := map[int64]bool{}
	for _, v := range vs {
		set[v], set[v+1] = true, true
	}
	if len(vs) > 0 {
		set[vs[0]-1000] = true
	}
	var out []int64
	for b := range set {
		out = append(out, b)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// Select chooses the smallest encoding among the stored codecs whose laws
// hold on the values ("codec-select"), with every candidate's size.
func Select(vs []int64) (string, map[string]int, error) {
	best, sizes := "", map[string]int{}
	for _, name := range Stored {
		if err := CheckLaws(name, vs); err != nil {
			return "", nil, err
		}
		e, _ := Encode(name, vs)
		sizes[name] = e.Size()
		if best == "" || e.Size() < sizes[best] {
			best = name
		}
	}
	return best, sizes, nil
}

// Lane is one step of a SIMD unpack schedule: value i comes from word
// Word shifted right by Shift, with Spill bits from the next word.
type Lane struct {
	Word, Shift, Spill int
}

// UnpackSchedule computes the shift/mask schedule unpacking 64 values of
// width w into 8-lane vectors ("simd-unpack-schedule") and checks it
// against scalar unpacking on a pattern.
func UnpackSchedule(width uint) ([]Lane, error) {
	var out []Lane
	for i := range 64 {
		bit := i * int(width)
		spill := max(0, bit%64+int(width)-64)
		out = append(out, Lane{bit / 64, bit % 64, spill})
	}
	if width == 0 {
		return out, nil
	}
	xs := make([]uint64, 64)
	for i := range xs {
		xs[i] = uint64(i*2654435761) & (uint64(1)<<width - 1)
	}
	words := pack(xs, width)
	mask := uint64(1)<<width - 1
	for i, l := range out {
		x := words[l.Word] >> l.Shift
		if l.Spill > 0 {
			x |= words[l.Word+1] << (64 - l.Shift)
		}
		if x&mask != xs[i] {
			return nil, fmt.Errorf("codec: unpack schedule wrong at lane %d", i)
		}
	}
	return out, nil
}

// Fuzz re-checks round-trips on generated columns ("roundtrip-verify"):
// xorshift columns of varied length, range and run structure.
func Fuzz(codec string, cases int) error {
	s := uint64(88172645463325252)
	next := func() uint64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
	for c := range cases {
		n := int(next() % 200)
		span := int64(1) << (next() % 40)
		vs := make([]int64, n)
		for i := range vs {
			if i > 0 && next()%3 == 0 {
				vs[i] = vs[i-1]
			} else {
				vs[i] = int64(next()%uint64(span)) - span/2
			}
		}
		if err := CheckLaws(codec, vs); err != nil {
			return fmt.Errorf("case %d: %w", c, err)
		}
	}
	return nil
}

// Page serializes an encoding into a storage page ("compressed-store-
// lower"): header (codec id, count, ref/first, width, payload lengths)
// followed by the payload, little-endian; Load parses it back.
func Page(e Encoded) []byte {
	id := map[string]byte{"rle": 1, "delta": 2, "for": 3, "dict": 4, "plain": 5}[e.Codec]
	b := []byte{id}
	b = binary.LittleEndian.AppendUint32(b, uint32(e.N))
	b = binary.LittleEndian.AppendUint64(b, uint64(e.First))
	b = binary.LittleEndian.AppendUint64(b, uint64(e.Ref))
	b = append(b, byte(e.Width))
	for _, xs := range [][]int64{e.Values, e.Dict} {
		b = binary.LittleEndian.AppendUint32(b, uint32(len(xs)))
		for _, x := range xs {
			b = binary.LittleEndian.AppendUint64(b, uint64(x))
		}
	}
	b = binary.LittleEndian.AppendUint32(b, uint32(len(e.Runs)))
	for _, r := range e.Runs {
		b = binary.LittleEndian.AppendUint32(b, uint32(r))
	}
	b = binary.LittleEndian.AppendUint32(b, uint32(len(e.Packed)))
	for _, w := range e.Packed {
		b = binary.LittleEndian.AppendUint64(b, w)
	}
	return b
}

// Load parses a page.
func Load(b []byte) (Encoded, error) {
	var e Encoded
	bad := fmt.Errorf("codec: truncated page")
	need := func(n int) bool { return len(b) >= n }
	if !need(22) {
		return e, bad
	}
	e.Codec = map[byte]string{1: "rle", 2: "delta", 3: "for", 4: "dict", 5: "plain"}[b[0]]
	e.N = int(binary.LittleEndian.Uint32(b[1:]))
	e.First = int64(binary.LittleEndian.Uint64(b[5:]))
	e.Ref = int64(binary.LittleEndian.Uint64(b[13:]))
	e.Width = uint(b[21])
	b = b[22:]
	readI64s := func() ([]int64, bool) {
		if !need(4) {
			return nil, false
		}
		n := int(binary.LittleEndian.Uint32(b))
		b = b[4:]
		if !need(8 * n) {
			return nil, false
		}
		var xs []int64
		for i := range n {
			xs = append(xs, int64(binary.LittleEndian.Uint64(b[8*i:])))
		}
		b = b[8*n:]
		return xs, true
	}
	var ok bool
	if e.Values, ok = readI64s(); !ok {
		return e, bad
	}
	if e.Dict, ok = readI64s(); !ok {
		return e, bad
	}
	if !need(4) {
		return e, bad
	}
	n := int(binary.LittleEndian.Uint32(b))
	b = b[4:]
	if !need(4 * n) {
		return e, bad
	}
	for i := range n {
		e.Runs = append(e.Runs, int(binary.LittleEndian.Uint32(b[4*i:])))
	}
	b = b[4*n:]
	if !need(4) {
		return e, bad
	}
	n = int(binary.LittleEndian.Uint32(b))
	b = b[4:]
	if !need(8 * n) {
		return e, bad
	}
	for i := range n {
		e.Packed = append(e.Packed, binary.LittleEndian.Uint64(b[8*i:]))
	}
	return e, nil
}
