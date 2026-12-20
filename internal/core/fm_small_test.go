package core

import (
	"fmt"
	"math/big"
	"math/rand/v2"
	"strings"
	"testing"
)

// treeText renders a refutation tree by its rows' contents.
func treeText(t *ptree, b *strings.Builder) {
	fmt.Fprintf(b, "(%d", t.kind)
	for _, p := range t.pairs {
		fmt.Fprintf(b, " %s*%d", p.row.key(), p.w)
	}
	if t.row != nil {
		fmt.Fprintf(b, " row %s", t.row.key())
	}
	for _, k := range t.kids {
		treeText(k, b)
	}
	b.WriteString(")")
}

func refutationText(base []*irow, contra *irow) string {
	if contra == nil {
		return "none"
	}
	var b strings.Builder
	treeText(emitTree(base, contra), &b)
	return b.String()
}

// The int64 elimination (fmSmall) must derive exactly what fmProject
// derives — the same contradiction with the same cut tree, the same
// bounds — on random cases, including duplicate rows, rows that need
// cuts, constants beyond int64 and numbers beyond its widths (where it
// gives up).
func TestFMSmallMatchesFMProject(t *testing.T) {
	names := []string{"a", "b", "c", "d", "e", "x", "y"}
	wide := 0 // cases beyond int64 the fixed-width elimination decided
	for seed := range 6000 {
		r := rand.New(rand.NewPCG(uint64(seed), 7))
		mag := int64(1 + r.IntN(6))
		if seed%5 == 0 {
			mag = 1 << 40
		}
		var base []*irow
		for range 2 + r.IntN(10) {
			row := &irow{coef: map[string]*big.Int{}, c: big.NewInt(r.Int64N(4*mag+1) - 2*mag)}
			if seed%3 == 0 {
				// Constants beyond int64, as the Int range bounds give.
				row.c.Lsh(row.c, uint(40+r.IntN(90)))
			}
			for _, n := range names[:2+r.IntN(5)] {
				if v := r.Int64N(2*mag+1) - mag; v != 0 && r.IntN(3) != 0 {
					row.coef[n] = big.NewInt(v)
				}
			}
			base = append(base, row)
			if r.IntN(6) == 0 {
				base = append(base, base[r.IntN(len(base))])
			}
		}
		rows, _ := fmProject(base, "")
		var want *irow
		for _, row := range rows {
			if row.contradiction() {
				want = row
				break
			}
		}
		if got, want := refutationText(base, fmTightened(base, "")), refutationText(base, want); got != want {
			t.Fatalf("seed %d: refutation\n%s\nwant\n%s", seed, got, want)
		}
		f, _, ok := loadFMSmall(base)
		if !ok || f == nil {
			continue
		}
		for _, x := range names {
			lo, hi, c := projectBounds(base, x)
			slo, shi, sc, ok := f.projectBounds(x)
			if !ok {
				continue
			}
			if seed%3 == 0 {
				wide++
			}
			if fmt.Sprint(slo, shi) != fmt.Sprint(lo, hi) || refutationText(base, sc) != refutationText(base, c) {
				t.Fatalf("seed %d: bounds of %s [%v, %v] %s, want [%v, %v] %s", seed, x,
					slo, shi, refutationText(base, sc), lo, hi, refutationText(base, c))
			}
		}
		f.release()
	}
	if wide == 0 {
		t.Fatal("no case with constants beyond int64 ran the fixed-width elimination")
	}
}
