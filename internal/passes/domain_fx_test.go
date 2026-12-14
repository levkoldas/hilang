package passes

import (
	"testing"

	"hilang/internal/domains/fx"
)

func TestEffectHandlerLoweringPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/coroutines.hi")
	arts := runDomainPasses(t, m, "cont-type-check", "resume-linearity", "multishot-grade-check", "stack-switch-verify",
		"handler-repr-select", "wasmfx-runtime-select", "wasmfx-lower", "asmfx-explore")
	reprs := arts.get("handler-repr-select")
	for clause, want := range map[string]string{"reader/Ask.ask": "in-place", "gen/Yield.yield": "yield", "stop/Fail.fail": "abort", "amb/Flip.flip": "yield"} {
		if got := reprs.get(clause).get("repr").text; got != want {
			t.Errorf("%s: representation %q, want %q", clause, got, want)
		}
	}
	// The generator and amb yield; the reader runs in place, so it has no tag.
	tags := arts.get("wasmfx-runtime-select").get("tags").items
	if len(tags) != 3 {
		t.Fatalf("WasmFX tags %v", tags)
	}
}

func TestEffectHandlerRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/fx_unhandled.hi", "cont-type-check", fx.DiagCode, "perform log(n)")
	rejectedAt(t, "../../testdata/reject/fx_capture.hi", "multishot-grade-check", fx.DiagCode, "perform flip(0)")
}
