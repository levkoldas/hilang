package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/pass"
)

func TestFormatSolverRewritingPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/systems_format.hi")
	arts := runDomainPasses(t, m, "parser-gen", "parser-inverse-verify", "format-zero-copy", "solve-lower", "search-grade",
		"rewrite-termination-check", "rewrite-confluence-check")
	// 2x + 3y = 12 with x, y, z distinct and x < z: minimal z is 1 (x = 0, y = 4).
	sol := arts.get("solve-lower").items[0].get("solution").items
	if len(sol) != 3 || sol[0].u != 0 || sol[1].u != 4 || sol[2].u != 1 {
		t.Fatalf("solution %+v", sol)
	}
	if n := len(arts.get("parser-gen").get("packet").items); n != 3 {
		t.Fatalf("generated %d declarations for packet", n)
	}
}

// parser-gen adds the packet's parser, printer and proved round trip, and
// main parses with the generated parser instead of the interpreter.
func TestParserGenRewritesParse(t *testing.T) {
	res := runPass(t, &pass.Context{}, "parser-gen", coreModuleFrom(t, "../../testdata/systems_format.hi"))
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	var roundtrip *core.Decl
	calls := map[string]bool{}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Name == "packet_roundtrip" {
			roundtrip = d
		}
		if d.Name == "main" {
			walkTerm(d.Body, func(t *core.Term) {
				if t.Kind == core.KVar {
					calls[t.Name] = true
				}
			})
		}
	}
	if roundtrip == nil || roundtrip.Proof == nil {
		t.Fatal("no proved packet_roundtrip")
	}
	if !calls["packet_parse"] || calls["std::grammar::parseFormat"] {
		t.Fatalf("main calls %v", calls)
	}
}

func TestFormatSolverRewritingRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/format_rest.hi", "parser-inverse-verify", "domain-format", "total fn broken : Format…")
	rejectedAt(t, "../../testdata/reject/format_example.hi", "parser-inverse-verify", "domain-format", "total fn sample : Example…")
	rejectedAt(t, "../../testdata/reject/clp_unsat.hi", "solve-lower", "domain-clp", "perform solve(impossible)")
	rejectedAt(t, "../../testdata/reject/trs_commute.hi", "rewrite-termination-check", "domain-trs", "@[law] theorem plus_swap…")
	rejectedAt(t, "../../testdata/reject/trs_diverge.hi", "rewrite-confluence-check", "domain-trs", "@[law] theorem plus_shift…")
}
