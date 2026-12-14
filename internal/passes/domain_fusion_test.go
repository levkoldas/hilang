package passes

import (
	"testing"

	"hilang/internal/domains/fusion"
	"hilang/internal/domains/weakmem"
)

func TestFusionContractsMemoryModelPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/kernels2.hi")
	arts := runDomainPasses(t, m, "stream-fuse", "vector-fuse", "incr-name", "ad-lower", "crdt-law-check", "sfi-lower",
		"tensor-lower", "litmus-gen", "memory-model-check", "contract-boundary-insert", "blame-track")
	for pass, decl := range map[string]string{"stream-fuse": "pipeline", "vector-fuse": "dot", "incr-name": "fib", "ad-lower": "f",
		"sfi-lower": "plugin", "tensor-lower": "corner"} {
		if got := arts.get(pass).items[0].get("decl").text; got != decl {
			t.Errorf("%s rewrote %q, want %q", pass, got, decl)
		}
	}
	if n, _ := arts.get("ad-lower").items[0].get("finite_difference_checks").uintValue(); n == 0 {
		t.Fatal("the derivative of f was not compared with finite differences")
	}
	if n, _ := arts.get("sfi-lower").items[0].get("guarded").uintValue(); n != 2 {
		t.Fatalf("%d accesses guarded, want 2", n)
	}
}

func TestFusionRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/crdt_merge.hi", "crdt-law-check", fusion.DiagCode, "perform merge(lastWriter, Cons 1 (Cons 2 Nil))")
	rejectedAt(t, "../../testdata/reject/litmus_forbid.hi", "memory-model-check", weakmem.DiagCode, "@[litmus]…")
}
