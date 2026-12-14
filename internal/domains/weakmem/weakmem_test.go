package weakmem

import "testing"

func TestStoreBuffering(t *testing.T) {
	t0 := []Instr{{Op: "st", Loc: "x", Val: 1}, {Op: "ld", Reg: "r1", Loc: "y"}}
	t1 := []Instr{{Op: "st", Loc: "y", Val: 1}, {Op: "ld", Reg: "r2", Loc: "x"}}
	for model, want := range map[string]bool{"sc": false, "tso": true} {
		g := Program{Decl: "sb", Model: model, Threads: [][]Instr{t0, t1}, Names: []string{"T0", "T1"}}
		out, _ := g.Outcomes(g.Threads)
		if out["T0.r1=0 T1.r2=0"] != want {
			t.Fatalf("%s: relaxed outcome present = %v", model, !want)
		}
		execs, _, _, err := g.ModelCheck()
		if err != nil {
			t.Fatal(err)
		}
		if model == "sc" && execs >= 6 {
			t.Fatalf("sleep sets explored %d of 6 interleavings", execs)
		}
	}
	// Plain stores (no fence) compiled from SC atomics: TSO adds the
	// relaxed outcome, so the code does not refine the source; with the
	// fence after each store it does.
	src := Program{Decl: "sb", Threads: [][]Instr{t0, t1}, Names: []string{"T0", "T1"}}
	if _, err := src.Refines([][]Instr{t0, t1}); err == nil {
		t.Fatal("TSO code without fences refines SC store buffering")
	}
	fence := Instr{Op: "fence"}
	fenced := [][]Instr{{t0[0], fence, t0[1]}, {t1[0], fence, t1[1]}}
	if _, err := src.Refines(fenced); err != nil {
		t.Fatal(err)
	}
}

func TestAxiomaticMatchesOperational(t *testing.T) {
	for _, model := range []string{"sc", "tso"} {
		g := Program{Decl: "gen", Model: model, Names: []string{"T0", "T1"}}
		if n, err := g.CheckModel(); err != nil || n != 256 {
			t.Fatalf("%s: %d tests, %v", model, n, err)
		}
	}
}
