package passes

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/bdi"
	"hilang/internal/domains/llm"
)

func TestAgentAndLLMPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/assistant.hi")
	arts := runDomainPasses(t, m, "belief-consistency", "bdi-plan-check", "goal-refinement-check", "plan-selection-verify",
		"agent-session-check", "llm-schema-check", "constrained-decode-lower", "token-grade", "kv-cache-plan",
		"output-verify", "llm-shield-check", "prompt-template-typecheck")
	if v := arts.get("llm-shield-check").items[0].get("result").get("delete_all").text; v != "block: unknown action" {
		t.Fatalf("unknown action verdict %q", v)
	}
	// The injected role marker is escaped in the rendered prompt.
	if r := arts.get("prompt-template-typecheck").items[0].get("result").get("ask#0").text; strings.Contains(r, "\nSystem:") {
		t.Fatalf("rendered prompt %q forges a role marker", r)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	g, err := EmitDomain("llm-grammar", domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(g), `order-3 ::= "\"book\"" | "\"pen\""`) {
		t.Fatalf("grammar\n%s", g)
	}
}

func TestAgentAndLLMRejections(t *testing.T) {
	for _, c := range []struct{ file, pass, code, at string }{
		{"bdi_beliefs", "belief-consistency", bdi.DiagCode, `perform believe(Cons (IsNot "door_open") Nil)`},
		{"bdi_plan", "bdi-plan-check", bdi.DiagCode, `{ name := "walk"…`},
		{"bdi_goal", "goal-refinement-check", bdi.DiagCode, `perform refine("delivered"…`},
		{"bdi_shield", "plan-selection-verify", bdi.DiagCode, `{ name := "walk"…`},
		{"bdi_session", "agent-session-check", bdi.DiagCode, `{ sender := "courier", receiver := "hub", label := "ok" }`},
		{"llm_schema", "llm-schema-check", llm.DiagCode, `{ name := "Order",…`},
		{"llm_template", "prompt-template-typecheck", llm.DiagCode, `perform fill("ask", Cons (TextArg "n" "twenty") Nil)`},
	} {
		rejectedAt(t, "../../testdata/reject/"+c.file+".hi", c.pass, c.code, c.at)
	}
}
