package dataflow

import "testing"

func TestCheckProgressRejectsSelfLoopWithoutFeedback(t *testing.T) {
	g := Graph{
		Decl:     "selfloop",
		Inputs:   map[string][]string{"a": {"a"}},
		Feedback: map[string]bool{},
	}
	if _, err := g.CheckProgress(); err == nil {
		t.Fatal("expected feedback-free self-loop to be rejected")
	}
	g.Feedback["a"] = true
	if _, err := g.CheckProgress(); err != nil {
		t.Fatalf("self-loop with feedback should pass: %v", err)
	}
}

func TestCheckProgressRejectsPendingAtNotifiedOperator(t *testing.T) {
	g := Graph{
		Decl:     "pending_same",
		Inputs:   map[string][]string{"a": {}},
		Feedback: map[string]bool{},
		Events: []Event{
			{Kind: "message", S: []string{"src", "a"}, N: []int64{1}},
			{Kind: "notify", S: []string{"a"}, N: []int64{1}},
		},
	}
	if _, err := g.CheckProgress(); err == nil {
		t.Fatal("expected notify with pending message at same operator to be rejected")
	}
}

func TestCheckProgressHandlesMalformedEventsWithoutPanic(t *testing.T) {
	g := Graph{
		Decl:   "malformed",
		Inputs: map[string][]string{"a": {}},
		Events: []Event{{Kind: "message"}},
	}
	if _, err := g.CheckProgress(); err == nil {
		t.Fatal("expected error for malformed event")
	}
}
