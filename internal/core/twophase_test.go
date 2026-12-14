package core

import (
	"strings"
	"testing"
)

// A linear array may be read (an element or its length) and then
// consumed: in one expression (the reads are arguments evaluated before
// the consuming call) or in sequence.
func TestLinearArrayReadThenUpdate(t *testing.T) {
	for _, body := range []string{
		"array_set a i (array_get a j + 1)",
		"array_set a (array_len a - 1) (array_get a i + array_get a j)",
		"let x = array_get a j in array_set a i x",
		"if array_get a i > 0 then array_set a i 0 else a",
	} {
		src := "module t::tp where\n  total fn step (1 a : Array Int) (i : Int) (j : Int) : Array Int\n    = " + body + "\n"
		if _, err := elaborateAndCheck(src); err != nil {
			t.Errorf("%s: %v", body, err)
		}
	}
}

// Reads stay sound: never after the array is consumed (it may have been
// updated in place), never from a closure (it may run later), and a
// borrowed view still may not escape.
func TestLinearArrayReadsRejected(t *testing.T) {
	for body, want := range map[string]string{
		"let b = array_set a i 0 in array_get a j":                                                "read after it was consumed",
		"let f = (fn (k : Int) => array_get a k) in let b = array_set a i 0 in array_get b (f j)": "more than once",
		"array_set (array_set a i 0) j (array_get a i)":                                           "read after it was consumed",
	} {
		src := "module t::tp where\n  total fn step (1 a : Array Int) (i : Int) (j : Int) : Int\n    = " + body + "\n"
		if strings.HasPrefix(body, "array_set") {
			src = strings.Replace(src, ": Int\n    =", ": Array Int\n    =", 1)
		}
		_, err := elaborateAndCheck(src)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: error %v, want %q", body, err, want)
		}
	}
	escape := "module t::tp where\n  total fn keep (v : View (Array Int)) : View (Array Int) = v\n  total fn f (1 a : Array Int) : Array Int\n    = let w = (borrow a in keep a) in a\n"
	if _, err := elaborateAndCheck(escape); err == nil {
		t.Error("an escaping view was accepted")
	}
}

// A read the array outlives is not its last use: lifetime-place leaves it
// a plain read, so the later update does not touch released storage.
func TestLifetimePlaceKeepsBorrowedReads(t *testing.T) {
	md, err := elaborateText(t, "module t::tp where\n  total fn step (1 a : Array Int) (i : Int) : Array Int\n    = array_set a i (array_get a 0 + 1)\n  total fn last (1 a : Array Int) : Int = array_get a 0\n")
	if err != nil {
		t.Fatal(err)
	}
	input := NewPassInput(&md)
	out, _, _, err := input.Run("lifetime-place")
	if err != nil {
		t.Fatal(err)
	}
	if s := declNamed(out, "step").Body.String(); strings.Contains(s, ArrayGetLast) {
		t.Fatalf("borrowed read released: %s", s)
	}
	if s := declNamed(out, "last").Body.String(); !strings.Contains(s, ArrayGetLast) {
		t.Fatalf("last read not released: %s", s)
	}
}
