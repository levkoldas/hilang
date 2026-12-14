package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/parallel"
	"hilang/internal/domains/quant"
	"hilang/internal/pass"
)

func TestQuantizationAndParallelPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/quantized.hi")
	arts := runDomainPasses(t, m, "bitwidth-alloc", "overflow-freedom-verify", "quant-error-bound", "qnn-verifier-lower",
		"hw-quant-select", "classification-preserve-check", "certified-robust-quant", "precision-cps-check",
		"stage-partition", "device-place", "microbatch-schedule", "comm-overlap", "reshard-lower", "recompute-place",
		"bubble-bound", "parallel-plan-verify")
	// At 8 bits every weight (±1000, 2000) is a code times a power of two,
	// so the quantized network is exact; 4 bits cannot meet the tolerance.
	alloc := arts.get("bitwidth-alloc").items[0]
	b := alloc.get("bits").items
	if len(b) != 2 {
		t.Fatalf("bits %+v", b)
	}
	if b0, _ := b[0].uintValue(); b0 != 8 {
		t.Fatalf("first layer at %d bits", b0)
	}
	if b1, _ := b[1].uintValue(); b1 != 8 {
		t.Fatalf("second layer at %d bits", b1)
	}
	// The second layer's exponent 4 (for 2000) rounds 1000 to 63·16 =
	// 1008: an error of 8·1000/1000 + 1 = 9.
	if e, _ := alloc.get("error").uintValue(); e != 9 {
		t.Fatalf("error bound %d", e)
	}
	if b, _ := arts.get("bubble-bound").get("training").get("lower_bound_ppm").uintValue(); b != 200000 {
		t.Fatalf("bubble lower bound %d", b)
	}
}

// bitwidth-alloc replaces `infer target x` by the generated quantized
// network, which the kernel re-admits.
func TestBitwidthAllocRewritesInfer(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/quantized.hi")
	res := runPass(t, &pass.Context{}, "bitwidth-alloc", m)
	if res.Status != pass.Transformed {
		t.Fatalf("bitwidth-alloc: %s (%s)", res.Status, res.Reason)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	calls := map[string]bool{}
	for _, d := range md.Decls {
		if d.Name == "main" {
			walkTerm(d.Body, func(t *core.Term) {
				if t.Kind == core.KVar {
					calls[t.Name] = true
				}
			})
		}
	}
	if !calls["std::nn::qforward"] || !calls["goal_quantized"] || calls["std::nn::infer"] {
		t.Fatalf("main calls %v", calls)
	}
	lp, err := EmitDomain("qnn-milp", domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	if err := quant.ValidateLP(string(lp)); err != nil {
		t.Fatal(err)
	}
}

func TestQuantizationChecksReject(t *testing.T) {
	for _, c := range []struct{ file, pass, code, at string }{
		{"quant_tolerance", "quant-error-bound", quant.DiagCode, "total fn goal …"},
		{"quant_overflow", "overflow-freedom-verify", quant.DiagCode, "total fn goal …"},
		{"quant_class", "classification-preserve-check", quant.DiagCode, "total fn goal …"},
		{"quant_class", "certified-robust-quant", quant.DiagCode, "total fn goal …"},
		{"quant_control", "precision-cps-check", quant.DiagCode, "total fn loop …"},
		{"parallel_bubble", "bubble-bound", parallel.DiagCode, "total fn training …"},
		{"parallel_reshard", "parallel-plan-verify", parallel.DiagCode, "total fn training …"},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, c.code, c.at)
	}
}
