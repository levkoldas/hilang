package passes

import (
	"testing"

	"hilang/internal/domains/boot"
	"hilang/internal/domains/feature"
	"hilang/internal/domains/weakmem"
)

func TestUnikernelFeatureWeakMemoryPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/appliance.hi")
	arts := runDomainPasses(t, m, "unikernel-lower", "sealed-world-verify", "system-call-erase", "image-emit",
		"bootstrap-ladder", "boot-provenance", "feature-typecheck", "feature-variant-check", "feature-specialize",
		"concurrent-opt-verify", "weak-mem-refine", "stateless-model-check")
	if p := arts.get("bootstrap-ladder").items[0].get("result").get("path").items; len(p) != 2 {
		t.Fatalf("ladder took the unverified shortcut: %d rungs", len(p))
	}
}

func TestUnikernelFeatureWeakMemoryRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/boot_unsealed.hi", "sealed-world-verify", boot.DiagCode, "total fn image …")
	rejectedAt(t, "../../testdata/reject/boot_unsealed.hi", "boot-provenance", boot.DiagCode, "total fn image …")
	rejectedAt(t, "../../testdata/reject/feature_variant.hi", "feature-typecheck", feature.DiagCode, "store")
	rejectedAt(t, "../../testdata/reject/feature_variant.hi", "feature-variant-check", feature.DiagCode, "perform select(Cons Net Nil)")
	rejectedAt(t, "../../testdata/reject/litmus_forbid.hi", "stateless-model-check", weakmem.DiagCode, "@[litmus]…")
}
