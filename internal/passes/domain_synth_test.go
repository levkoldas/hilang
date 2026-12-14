package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains/synth"
	"hilang/internal/pass"
)

func TestSynthesisPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/synth.hi")
	arts := runDomainPasses(t, m, "example-refine-elab", "sygu-grammar-check", "hole-constraint-solve", "type-example-verify",
		"live-bidir-synth", "interactive-intent-refine", "inductive-deductive-verify", "component-sketch-synth", "synthesis-soundness-check")
	for _, c := range []struct{ pass, task, body string }{
		{"hole-constraint-solve", "affineTask", "((x0 * 2) + 1)"},
		{"live-bidir-synth", "maxTask", "(if x0 < x1 then x1 else x0)"},
		{"component-sketch-synth", "distTask", "(std::int::abs (x0 - x1))"},
	} {
		if got := arts.get(c.pass).get(c.task).get("body").text; got != c.body {
			t.Fatalf("%s synthesized %s as %q, want %q", c.pass, c.task, got, c.body)
		}
	}
	if got := arts.get("interactive-intent-refine").get("affineTask").items[0].text; got != "affine 0 0 = 1" {
		t.Fatalf("feedback refinement %q", got)
	}
}

// The synthesized function enters the module with its examples as
// kernel-proved theorems, and type-example-verify then checks the
// definition itself.
func TestSynthesisSplicesProvedCode(t *testing.T) {
	res := runPass(t, &pass.Context{}, "hole-constraint-solve", coreModuleFrom(t, "../../testdata/synth.hi"))
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	proved := 0
	defined := false
	for _, d := range md.Decls {
		if d.Name == "affine" && d.Kind == "fn" {
			defined = true
		}
		if d.Kind == "theorem" && d.Proof != nil && len(d.Name) > len("affine_example") && d.Name[:14] == "affine_example" {
			proved++
		}
	}
	if !defined || proved != 3 {
		t.Fatalf("spliced affine=%v with %d proved examples", defined, proved)
	}
	verified := runPass(t, &pass.Context{}, "type-example-verify", res.Module)
	if verified.Status != pass.Checked {
		t.Fatalf("type-example-verify on the synthesized module: %s %s", verified.Status, verified.Reason)
	}
}

func TestSynthesisRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/synth_grammar.hi", "sygu-grammar-check", synth.DiagCode, "Mul (X 0) (X 1)")
	rejectedAt(t, "../../testdata/reject/synth_example.hi", "type-example-verify", synth.DiagCode, "total fn task : Problem…")
}
