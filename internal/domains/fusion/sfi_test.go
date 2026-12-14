package fusion

import "testing"

const sandbox = `module example::sandbox where
  total fn fill (1 a : Array Int) (i : Int) (n : Int) : Array Int
    decreases n - i
    = if n ≤ i then a else fill (array_set a i (i * 10)) (i + 1) n

  // Untrusted code: it reads and writes at indices it computes.
  @[sfi]
  total fn plugin (1 a : Array Int) (k : Int) : Int
    = let b = array_set a (k * 3) 7 in array_get b (k + 100) + array_get b (k * 3)

  total fn main (k : Int) : Int = plugin (fill (array_new 10 0) 0 10) k
`

// sfi-lower guards plugin's accesses: an index past the array no longer
// ends the program with the bounds trap (exit 70) but lands inside the
// array, modulo its length.
func TestSFILowerRunsNatively(t *testing.T) {
	v := view(t, sandbox)
	out, ss, err := Sandbox(v)
	if err != nil {
		t.Fatal(err)
	}
	if len(ss) != 1 || ss[0].Guarded != 3 {
		t.Fatalf("sandboxed %v", ss)
	}
	// k = 2: index 6 is in bounds both ways; 102 is out of bounds.
	if _, code := native(t, checked(t, *v.Data), "2"); code != 70 {
		t.Fatalf("unguarded plugin exited %d, want the bounds trap 70", code)
	}
	// Guarded: 102 mod 10 = 2 reads 20, and 6 reads 7.
	if _, code := native(t, readmit(t, out), "2"); code != 27 {
		t.Fatalf("guarded plugin exited %d, want 27", code)
	}
	// k = 5: the write at 15 lands at 5, read back through 105 mod 10.
	if _, code := native(t, readmit(t, out), "5"); code != 14 {
		t.Fatalf("guarded plugin exited %d, want 14", code)
	}
}
