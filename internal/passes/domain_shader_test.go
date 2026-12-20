package passes

import (
	"os/exec"
	"testing"

	"hilang/internal/domains/shader"
	"hilang/internal/pass"
)

func TestShaderPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/shader.hi")
	arts := runDomainPasses(t, m, "uniformity-check", "geometry-type-check", "shader-ad-type-check", "barrier-sync-verify",
		"warp-divergence-check", "shader-numeric-check", "shader-fusion-metamorphic", "shader-backend-fuzz")
	// 8-bit pixels: the interval analysis bounds both arms (255 and
	// p + p/4 ≤ 318) without the branch condition.
	r := arts.get("shader-numeric-check").items[0].get("result").get("result_range")
	if hi := r.items[1]; hi.u != 318 && hi.i != 318 {
		t.Fatalf("range %+v", r)
	}
	if g, _ := arts.get("warp-divergence-check").items[0].get("result").get("grade").uintValue(); g != 1 {
		t.Fatalf("grade %d", g)
	}
	// spirv-val ran and accepted the module, or is recorded as skipped:
	// never a silent pass.
	ext := arts.get("shader-backend-fuzz").items[0].get("result").get("external")
	want := "skipped"
	if _, err := exec.LookPath("spirv-val"); err == nil {
		want = "passed"
	}
	if ext.get("tool").text != "spirv-val" || ext.get("status").text != want {
		t.Fatalf("external validation %+v, want spirv-val %s", ext, want)
	}
}

// --emit spirv: the kernel's SPIR-V passes the validator and computes the
// kernel on every 8-bit pixel.
func TestShaderSPIRV(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/shader.hi")
	v, err := (&pass.Context{}).DomainView(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	module, err := EmitDomain("spirv", v)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := exec.LookPath("spirv-val"); err != nil {
		t.Log("spirv-val not installed: structural validation only")
	}
	for p := range int32(256) {
		got, err := shader.Run(module, []int32{p}, 0)
		want := p + p/4
		if p > 200 {
			want = 255
		}
		if err != nil || got != want {
			t.Fatalf("brighten(%d) = %d (%v), want %d", p, got, err, want)
		}
	}
}

func TestShaderChecksRejectAtSource(t *testing.T) {
	const f = "shader_reject.hi"
	domainCheckRejects(t, f, "shader-numeric-check", shader.DiagCode, "1000 / p")
	domainCheckRejects(t, f, "shader-backend-fuzz", shader.DiagCode, "1000 / p")
	domainCheckRejects(t, f, "shader-ad-type-check", shader.DiagCode, "x % 7")
	domainCheckRejects(t, f, "geometry-type-check", shader.DiagCode, "Pt x y z")
	domainCheckRejects(t, f, "uniformity-check", shader.DiagCode, "perform barrier(())")
	domainCheckRejects(t, f, "barrier-sync-verify", shader.DiagCode, "perform load(i + 1)")
}
