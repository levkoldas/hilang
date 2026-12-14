package hash

import (
	"strings"
	"testing"
)

func TestParseRequiresExactDigestLength(t *testing.T) {
	h := Bytes([]byte("hilang"))
	if got, err := Parse(h.String()); err != nil || got != h {
		t.Fatalf("Parse(%s) = %s, %v", h, got, err)
	}
	for _, s := range []string{"", "ab", h.String()[:62], h.String() + "00", strings.Repeat("g", 64)} {
		if _, err := Parse(s); err == nil {
			t.Errorf("Parse(%q) accepted a malformed digest", s)
		}
	}
}
