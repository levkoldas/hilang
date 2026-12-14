package backend

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// The build stage proves every function of increment.hi equal to its
// reference lowering, and the claim's checker re-proves the payload from
// its CORE: a payload whose function text no longer computes n + 1 fails.
func TestReferenceLoweringClaimRejectsAlteredFunction(t *testing.T) {
	md := loadTestdata(t, "increment.hi")
	in := buildInputs{core: core.Encode(md), target: X86_64}
	m, err := Build(md, X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	proved, unproved := proveBuild(m, in)
	if len(unproved) != 0 || len(proved) != len(m.Functions) {
		t.Fatalf("proved %d of %d functions: %v", len(proved), len(m.Functions), unproved)
	}
	if err := checkBuildPayload(hash.Bytes(in.core), hash.Hash{}, encodeBuildPayload(in, proved)); err != nil {
		t.Fatal(err)
	}
	if err := checkBuildPayload(hash.Bytes([]byte("wrong-core")), hash.Hash{}, encodeBuildPayload(in, proved)); err == nil {
		t.Fatal("checkBuildPayload accepted a forged before digest")
	}
	altered := false
	for i, fn := range proved {
		if fn.Name != "inc$body" {
			continue
		}
		c := cloneFunction(fn)
		for bi := range c.Blocks {
			for ii := range c.Blocks[bi].Insts {
				if inst := &c.Blocks[bi].Insts[ii]; inst.Op == OpAddChecked && inst.B == immValue(1) {
					inst.B, altered = immValue(2), true
				}
			}
		}
		proved[i] = c
	}
	if !altered {
		t.Fatal("inc$body has no addck of 1")
	}
	if err := checkBuildPayload(hash.Bytes(in.core), hash.Hash{}, encodeBuildPayload(in, proved)); err == nil {
		t.Fatal("a payload computing n + 2 passed the reference-lowering check")
	}
}
