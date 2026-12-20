package verify

import (
	"testing"
)

// The bootstrap chain of the tree verifies end to end: pinned inputs,
// hic rebuilt byte-identically, every BootBuilds output identical from
// both rebuilds, and the stage hi1 they built matching the Go front end
// on every source of the tree.
func TestBootstrapChainBuildsAndChecksStageHi1(t *testing.T) {
	if testing.Short() {
		t.Skip("rebuilds hic twice and compiles every bootstrap build with both")
	}
	chain, err := Bootstrap("../..")
	for _, s := range chain.Steps {
		t.Logf("%s: %s", s.Name, s.Detail)
	}
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range BootBuilds {
		if chain.Artifacts[b.Source] == "" {
			t.Errorf("no digest for %s", b.Source)
		}
	}
	if chain.FrontEnd == nil || chain.FrontEnd.Files == 0 {
		t.Fatalf("the chain ran no front-end differential: %+v", chain.FrontEnd)
	}
	t.Logf("hi1: %s", chain.FrontEnd)
}
