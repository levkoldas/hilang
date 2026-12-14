package core

import "testing"

// A capability authorizing SBI builtins, passed to callees and back to
// its own recursion, has no runtime value: cap-strip removes it
// everywhere.
func TestCapStripSBIRecursion(t *testing.T) {
	md, err := elaborateText(t, `module t::sbi where
  fn put (s : cap<SBI>) (c : Int) : Int ! {sbi} = sbi_call 1 2 c 0 0

  fn each (s : cap<SBI>) (n : Int) : Int ! {sbi}
    decreases n
    = if n ≤ 0 then 0 else let e = put s n in each s (n - 1)

  fn main (s : cap<SBI>) : Int ! {sbi} = each s 3
`)
	if err != nil {
		t.Fatal(err)
	}
	out, _, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range out.Decls {
		for _, p := range d.Params {
			if p.Type != nil && p.Type.Kind == KCap {
				t.Errorf("%s keeps capability parameter %s", d.Name, p.Name)
			}
		}
	}
}
