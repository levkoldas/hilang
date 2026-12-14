package passes

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/cgra"
	"hilang/internal/hash"
	"hilang/internal/pass"
)

// The tap of a clipped dot product maps onto the 4×4 target: two loads,
// two exclusive multiplications sharing a unit, the compare, the adds and
// the select.
func TestCGRAPassesMapKernel(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/cgra.hi")
	arts := runDomainPasses(t, m, "dfg-extract", "mrrg-build", "ii-select", "modulo-schedule",
		"pe-place", "route-lower", "graph-minor-verify", "branch-dim-lower")
	ops := arts.get("dfg-extract").items[0].get("result").get("ops")
	classes := map[string]int{}
	for _, op := range ops.items {
		classes[op.get("class").text]++
	}
	if classes["mem"] != 2 || classes["mul"] != 2 || classes["alu"] != 4 {
		t.Fatalf("kernel classes %v", classes)
	}
	res := arts.get("ii-select").items[0].get("result")
	if v, ok := res.get("ii").uintValue(); !ok || v != 1 {
		t.Fatalf("II = %v %v, want 1", v, ok)
	}
	if v := arts.get("graph-minor-verify").items[0].get("result").get("embedded"); v == nil || !v.b {
		t.Fatal("missing embedding proof")
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := EmitDomain("cgra", domains.Load(&md))
	if err != nil || !json.Valid(out) {
		t.Fatalf("--emit cgra: %v", err)
	}
}

// The view is rebuilt for each module a shared context sees: a kernel
// rewritten between two compilations is extracted afresh.
func TestDomainPassRebuildsViewAfterCoreRewrite(t *testing.T) {
	src, err := os.ReadFile("../../testdata/cgra.hi")
	if err != nil {
		t.Fatal(err)
	}
	registry, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	var ctx pass.Context
	source := hash.Bytes(src)
	for _, tc := range []struct {
		source string
		ops    int
	}{
		{string(src), 8},
		{strings.Replace(string(src), "acc + x * 3", "acc + x", 1), 7},
	} {
		m, err := core.Elaborate([]byte(tc.source), source)
		if err != nil {
			t.Fatal(err)
		}
		m.Hash = pass.Address(m.Data)
		p, _ := registry.Get("dfg-extract")
		res, err := pass.Execute(&ctx, p, m)
		if err != nil {
			t.Fatal(err)
		}
		graph := decodeArtifact(t, res.Artifact)
		if ops := graph.items[0].get("result").get("ops"); len(ops.items) != tc.ops {
			t.Fatalf("expected %d operations in the current graph, got %+v", tc.ops, ops)
		}
	}
}

func TestCGRARejectsUnsupportedOperation(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/cgra_nomem.hi", "graph-minor-verify", cgra.DiagCode, "array_get a i")
}
