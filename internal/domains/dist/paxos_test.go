package dist

import "testing"

func TestPaxosAgreementNeedsMajority(t *testing.T) {
	good := Model{Decl: "p", Replicas: 3, Quorum: 2, FaultKind: "crash", Faults: 1}
	if err := good.CheckFaultModel(); err != nil {
		t.Fatal(err)
	}
	if _, err := good.Explore(DefaultBounds); err != nil {
		t.Fatal(err)
	}
	inv, err := good.SynthesizeInvariants(DefaultBounds)
	if err != nil || len(inv) != 4 {
		t.Fatalf("invariants %v %v", inv, err)
	}
	if err := good.CheckLiveness(DefaultBounds); err != nil {
		t.Fatal(err)
	}
	bad := Model{Decl: "p", Replicas: 3, Quorum: 1}
	if _, err := bad.Explore(DefaultBounds); err == nil {
		t.Fatal("minority quorum accepted")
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
