package syntax

import (
	"sort"
	"unicode/utf8"

	"hilang/internal/hash"
)

// Normalize validates UTF-8 and returns the source in Unicode Normalization
// Form C. Spans in tokens and CST nodes always refer to the normalized bytes.
func Normalize(src []byte) ([]byte, error) {
	// ASCII is already NFC. Keep the returned bytes independent of src.
	for _, c := range src {
		if c >= utf8.RuneSelf {
			return normalizeUnicode(src)
		}
	}
	return append([]byte(nil), src...), nil
}

func normalizeUnicode(src []byte) ([]byte, error) {
	decomposed := make([]rune, 0, len(src))
	for i := 0; i < len(src); {
		r, size := utf8.DecodeRune(src[i:])
		if r == utf8.RuneError && size == 1 {
			line, col := lineColumn(src, i)
			return nil, newSpanError("invalid UTF-8 sequence", line, col, i, i+size, hash.Hash{}, nil)
		}
		decomposeRune(r, &decomposed, 0)
		i += size
	}
	reorderMarks(decomposed)
	composed := composeRunes(decomposed)
	out := make([]byte, 0, len(src))
	for _, r := range composed {
		out = utf8.AppendRune(out, r)
	}
	return out, nil
}

const (
	sBase  = 0xAC00
	lBase  = 0x1100
	vBase  = 0x1161
	tBase  = 0x11A7
	lCount = 19
	vCount = 21
	tCount = 28
	nCount = vCount * tCount
	sCount = lCount * nCount
)

func decomposeRune(r rune, out *[]rune, depth int) {
	if r < utf8.RuneSelf || depth > 8 {
		*out = append(*out, r)
		return
	}
	if r >= sBase && r < sBase+sCount {
		idx := int(r - sBase)
		*out = append(*out, lBase+rune(idx/nCount), vBase+rune((idx%nCount)/tCount))
		if t := tBase + rune(idx%tCount); t != tBase {
			*out = append(*out, t)
		}
		return
	}
	i := sort.Search(len(nfcDecomp), func(i int) bool { return nfcDecomp[i].r >= r })
	if i == len(nfcDecomp) || nfcDecomp[i].r != r {
		*out = append(*out, r)
		return
	}
	e := nfcDecomp[i]
	decomposeRune(e.a, out, depth+1)
	if e.b != 0 {
		decomposeRune(e.b, out, depth+1)
	}
	if e.c != 0 {
		decomposeRune(e.c, out, depth+1)
	}
}

func cccOf(r rune) uint8 {
	if r < utf8.RuneSelf {
		return 0
	}
	i := sort.Search(len(nfcCCC), func(i int) bool { return nfcCCC[i].r >= r })
	if i == len(nfcCCC) || nfcCCC[i].r != r {
		return 0
	}
	return nfcCCC[i].c
}

// reorderMarks performs a stable canonical ordering of combining marks.
func reorderMarks(rs []rune) {
	for i := 1; i < len(rs); i++ {
		c := cccOf(rs[i])
		if c == 0 {
			continue
		}
		j := i
		for j > 0 {
			prev := cccOf(rs[j-1])
			if prev == 0 || prev <= c {
				break
			}
			rs[j] = rs[j-1]
			j--
		}
		rs[j] = rs[i]
	}
}

func composeRunes(rs []rune) []rune {
	// Composition can only keep or shorten the processed prefix.
	out := rs[:0]
	starter := -1
	lastClass := uint8(0)
	for _, r := range rs {
		class := cccOf(r)
		if starter >= 0 && (lastClass == 0 || lastClass < class) {
			if composed, ok := composePair(out[starter], r); ok {
				out[starter] = composed
				continue
			}
		}
		if class == 0 {
			starter = len(out)
			lastClass = 0
		} else {
			lastClass = class
		}
		out = append(out, r)
	}
	return out
}

func composePair(a, b rune) (rune, bool) {
	// No canonical composition (including Hangul) has an ASCII second rune.
	if b < utf8.RuneSelf {
		return 0, false
	}
	if a >= lBase && a < lBase+lCount && b >= vBase && b < vBase+vCount {
		return sBase + (a-lBase)*nCount + (b-vBase)*tCount, true
	}
	if a >= sBase && a < sBase+sCount && (a-sBase)%tCount == 0 && b > tBase && b < tBase+tCount {
		return a + (b - tBase), true
	}
	i := sort.Search(len(nfcComp), func(i int) bool {
		e := nfcComp[i]
		return e.a > a || (e.a == a && e.b >= b)
	})
	if i == len(nfcComp) {
		return 0, false
	}
	e := nfcComp[i]
	if e.a != a || e.b != b {
		return 0, false
	}
	return e.out, true
}
