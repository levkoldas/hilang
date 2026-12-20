package dist

import "testing"

func TestFaultArithmetic(t *testing.T) {
	for _, c := range []struct {
		m  Model
		ok bool
	}{
		{Model{Decl: "p", Replicas: 3, Quorum: 2, FaultKind: "crash", Faults: 1}, true},
		{Model{Decl: "p", Replicas: 4, Quorum: 2, FaultKind: "crash", Faults: 2}, false},
		{Model{Decl: "p", Replicas: 4, Quorum: 3, FaultKind: "byzantine", Faults: 1}, true},
		{Model{Decl: "p", Replicas: 3, Quorum: 2, FaultKind: "byzantine", Faults: 1}, false},
	} {
		if err := c.m.CheckFaultModel(); (err == nil) != c.ok {
			t.Errorf("%d replicas, %d %s faults: %v", c.m.Replicas, c.m.Faults, c.m.FaultKind, err)
		}
	}
}

func TestLinearizability(t *testing.T) {
	m := Model{Decl: "r", History: []Event{
		{Client: 1, Kind: "invoke-write", Value: 5}, {Client: 2, Kind: "invoke-read"}, {Client: 2, Kind: "respond", Value: 5}, {Client: 1, Kind: "respond"},
	}}
	if err := m.Linearizable(); err != nil {
		t.Fatal(err)
	}
	m.History = []Event{{Client: 1, Kind: "invoke-write", Value: 5}, {Client: 1, Kind: "respond"}, {Client: 2, Kind: "invoke-read"}, {Client: 2, Kind: "respond"}}
	if m.Linearizable() == nil {
		t.Fatal("stale read accepted")
	}
}
