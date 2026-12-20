package backend

import "testing"

// A map over a unique list builds each new cons in the cell it matched:
// mapping a list of 1000 cells 50 times allocates no cons cell (only each
// round's Nil), so the arena holds one list, not 50.
func TestCellReuseMapRunsInPlace(t *testing.T) {
	src := `module m where
  data L where
    Nil : L
    Cons : Int -> (1 tail : L) -> L
  total fn build (n : Int) (1 acc : L) : L = if n ≤ 0 then acc else build (n - 1) (Cons n acc)
  total fn inc (1 xs : L) : L
    = match xs with
      | Nil => Nil
      | Cons h t => Cons (h + 1) (inc t)
  total fn sum (1 xs : L) : Int
    = match xs with
      | Nil => 0
      | Cons h t => h + sum t
  total fn iter (k : Int) (1 xs : L) : L = if k ≤ 0 then xs else iter (k - 1) (inc xs)
  total fn main (n : Int) : Int = sum (iter n (build 1000 Nil))
`
	m, _ := evacModule(t, src)
	inc := hFunction(m, "inc$body")
	if inc == nil {
		t.Fatal("no inc$body")
	}
	for _, blk := range inc.Blocks {
		for _, inst := range blk.Insts {
			if inst.Op == OpAlloc && inst.A != immediate(1) {
				t.Fatalf("inc allocates a cell: %s", inc)
			}
		}
	}
	const rounds = 50
	want := uint64(500500+1000*rounds) & 0xff
	got, pages := runEvac(t, m, rounds)
	if got&0xff != want {
		t.Fatalf("exit %d, want %d", got&0xff, want)
	}
	// One list: 1000 three-word cells (24 KiB, 6 pages) and a word per
	// round; 50 copies would be 1.2 MiB.
	if pages > 12 {
		t.Fatalf("the run touched %d arena pages: the cells were not reused", pages)
	}
	if code, ok := nativeEvac(t, m, rounds); ok && uint64(code) != want {
		t.Fatalf("native exit %d, want %d", code, want)
	}
}
