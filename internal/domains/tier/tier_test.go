package tier

import "testing"

func TestPlanPinsBorrowedObjectsInsideSearch(t *testing.T) {
	// Two objects of size 10, two tiers: fast (cap 10, lat 1) and slow (cap 20, lat 10).
	// Phase 1: a is hot (100), b is cold (1) -> a on fast, b on slow.
	// Phase 2: b is hot (100), a is cold (1), and a is borrowed in phase 2.
	// Without pre-pinning, place() would put b on fast and then post-hoc pin a on fast
	// causing a spurious overflow error on fast! With pre-pinning, a stays on fast and
	// b stays on slow feasibly.
	g := Program{
		Decl: "pinned",
		Tiers: []Tier{
			{Name: "fast", Capacity: 10, Latency: 1, MB: 1},
			{Name: "slow", Capacity: 20, Latency: 10, MB: 1},
		},
		Objects: []string{"a", "b"},
		Sizes:   map[string]int64{"a": 10, "b": 10},
		Phases:  []string{"p1", "p2"},
		Access: map[string]map[string]int64{
			"p1": {"a": 100, "b": 1},
			"p2": {"a": 1, "b": 100},
		},
		Borrowed: map[[2]string]bool{{"a", "p2"}: true},
	}
	pls, steps, _, _, err := g.Plan()
	if err != nil {
		t.Fatalf("expected feasible placement when pinning borrowed object: %v", err)
	}
	if pls[1]["a"] != "fast" || pls[1]["b"] != "slow" {
		t.Fatalf("unexpected phase 2 placement: %+v", pls[1])
	}
	if len(steps) != 0 {
		t.Fatalf("expected no migrations when a is pinned, got %+v", steps)
	}
}
