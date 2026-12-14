package storage

import "testing"

func TestCodesDecodeEveryTolerablePattern(t *testing.T) {
	for _, c := range []Code{{Kind: "rs", N: 9, K: 6}, {Kind: "lrc", K: 6, Groups: 2, Globals: 2, N: 10}} {
		g := Program{Decl: c.Kind, Code: c, Data: []byte{3, 1, 4, 1, 5, 9}}
		n, err := g.InjectFaults()
		if err != nil {
			t.Fatal(c.Kind, err)
		}
		if n < 2 {
			t.Fatal(n)
		}
		g.Plans = []Plan{{Lost: 0}, {Lost: c.N - 1}}
		h, err := g.Repair()
		if err != nil {
			t.Fatal(err)
		}
		if c.Kind == "lrc" && h[0] != 3 {
			t.Fatalf("LRC local repair used %d helpers", h[0])
		}
	}
}
