package online

import "testing"

func TestRandomMarkingAccepts2HkForLargeK(t *testing.T) {
	// For k = 5: 2*H_5 ≈ 4.567 < 5 = k.
	// RandomMarking claiming alpha = 4.6 should pass CheckCompetitive,
	// ExpectedMarkingBound, and LowerBound!
	p := Problem{
		Decl:      "rand5",
		Algorithm: "marking",
		K:         5,
		Lookahead: 0,
		Alpha:     4.6,
		Additive:  10,
		Requests:  []string{"0", "1", "2", "3", "4", "5", "0", "1"},
	}
	if _, _, err := p.CheckCompetitive(); err != nil {
		t.Fatalf("CheckCompetitive rejected valid 2H_5 randomized marking: %v", err)
	}
	if _, _, err := p.ExpectedMarkingBound(); err != nil {
		t.Fatalf("ExpectedMarkingBound rejected valid 2H_5 randomized marking: %v", err)
	}
	if _, err := p.LowerBound(); err != nil {
		t.Fatalf("LowerBound rejected valid randomized marking: %v", err)
	}
}

func TestLookaheadRejectsInvalidNegative(t *testing.T) {
	p := Problem{Decl: "neg", Algorithm: "lru", K: 2, Lookahead: -5}
	if _, err := p.CheckLookahead(); err == nil {
		t.Fatal("expected lookahead < -1 to be rejected")
	}
}
