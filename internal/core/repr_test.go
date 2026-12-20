package core

import (
	"strings"
	"testing"
)

func TestReprHints(t *testing.T) {
	const opt = "  data Opt where\n    None : Opt\n    Some : {v : Int | v ≥ 1} -> Opt\n"
	for hint, want := range map[string]string{
		"@[repr(sentinel, 0)]": "",
		"@[repr(sentinel, 5)]": "does not exclude the sentinel 5",
		"@[repr(packed, 8)]":   "does not bound",
		"@[repr(unboxed)]":     "exactly one constructor",
		"@[repr(bitfield, 3)]": `representation is one of sentinel, packed, unboxed, not "bitfield"`,
	} {
		err := checkSource("module t::r where\n  " + hint + "\n" + opt)
		if want == "" && err != nil {
			t.Fatalf("%s: %v", hint, err)
		}
		if want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Fatalf("%s: expected %q, got %v", hint, want, err)
		}
	}
	packed := "module t::r where\n  @[repr(packed, 16)]\n  data Pair where\n    P : {a : Int | 0 ≤ a ∧ a < 100} -> {b : Int | 0 ≤ b ∧ b < 200} -> Pair\n"
	if err := checkSource(packed); err != nil {
		t.Fatalf("packed pair: %v", err)
	}
}
