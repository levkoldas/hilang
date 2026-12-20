package backend

import (
	"os"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func emitSource(t *testing.T, src string) Report {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	_, rep, err := Emit(md, hash.Hash{}, Options{Target: X86_64, Opt: 2}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	return rep
}

func TestSourceLawsRewriteInTheEgraph(t *testing.T) {
	// A law of ℤ holds in wrapping arithmetic (ℤ → ℤ/2⁶⁴ is a ring
	// homomorphism), not for checked operations, whose traps differ.
	const fn = "  total fn main (n : Int) : Int\n    = (n *% 7) -% (n *% 5)\n"
	without := emitSource(t, "module t::l where\n"+fn)
	with := emitSource(t, "module t::l where\n  @[law] theorem shrink (x : Int) : (x * 7) - (x * 5) = x + x := by { omega }\n"+fn)
	if with.InstructionsOut >= without.InstructionsOut {
		t.Fatalf("law did not shorten the code: %d vs %d instructions", with.InstructionsOut, without.InstructionsOut)
	}
}

func TestDataRepresentationChoices(t *testing.T) {
	src, err := os.ReadFile("../../testdata/datatypes.hi")
	if err != nil {
		t.Fatal(err)
	}
	rep := emitSource(t, string(src))
	if rep.DataBoxed != 1 || rep.DataEnum != 1 || rep.DataUnboxed != 1 || rep.DataSentinel != 1 || rep.DataPacked != 1 {
		t.Fatalf("representations: boxed %d enum %d unboxed %d sentinel %d packed %d",
			rep.DataBoxed, rep.DataEnum, rep.DataUnboxed, rep.DataSentinel, rep.DataPacked)
	}
}
