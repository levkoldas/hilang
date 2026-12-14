package passes

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/pass"
)

func TestGrammarPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/expr_grammar.hi")
	arts := runDomainPasses(t, m, "grammar-typecheck", "parse-total-check", "intrinsic-parser-verify", "grammar-equiv-check",
		"parser-sound-complete", "parse-trace-cert", "lr1-validate", "printer-roundtrip-verify", "derivative-parser-lower")
	if !arts.get("grammar-equiv-check").get("same").get("decided").b {
		t.Fatalf("equivalence %+v", arts.get("grammar-equiv-check"))
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := EmitDomain("parse-trace", domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), "expr\tn + ( n + n )\tE/0 E/1 T/0 T/1") {
		t.Fatalf("parse traces:\n%s", out)
	}
}

// derivative-parser-lower: main runs the generated automaton.
func TestDerivativeParserLowerRewritesRecognize(t *testing.T) {
	res := runPass(t, &pass.Context{}, "derivative-parser-lower", coreModuleFrom(t, "../../testdata/expr_grammar.hi"))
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
	if !calls["runs_accepts"] || calls["std::grammar::recognize"] {
		t.Fatalf("main calls %v", calls)
	}
}

func TestGrammarRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/grammar_differ.hi", "grammar-equiv-check", "domain-grammar", "total fn claim : Equivalence…")
	rejectedAt(t, "../../testdata/reject/grammar_sentence.hi", "intrinsic-parser-verify", "domain-grammar", "total fn wrong : Sentence…")
	rejectedAt(t, "../../testdata/reject/grammar_recognize.hi", "parse-total-check", "domain-grammar", "recognize parens ts")
	rejectedAt(t, "../../testdata/reject/grammar_unproductive.hi", "grammar-typecheck", "domain-grammar", "total fn loops : Grammar…")
}
