package passes

import (
	"testing"

	"hilang/internal/domains/protocol"
)

func TestProtocolPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/dh.hi")
	arts := runDomainPasses(t, m, "protocol-model-typecheck", "dy-adversary-check", "ifc-secret-proof", "equiv-by-typing",
		"tamarin-proverif-bridge", "computational-soundness", "protocol-impl-verify", "fs-pcs-verify")
	if pv := arts.get("tamarin-proverif-bridge").items[0].get("result").get("proverif"); pv == nil || pv.kind != cText {
		t.Fatal("missing ProVerif model")
	}
	if n, _ := arts.get("protocol-impl-verify").items[0].get("result").get("implementations").uintValue(); n != 1 {
		t.Fatalf("implementations %d", n)
	}
	if n, _ := arts.get("equiv-by-typing").items[0].get("result").get("branches").uintValue(); n != 1 {
		t.Fatalf("branches %d", n)
	}
}

func TestProtocolChecksRejectAtSource(t *testing.T) {
	const f = "protocol_reject.hi"
	domainCheckRejects(t, f, "protocol-model-typecheck", protocol.DiagCode, `"n"`)
	domainCheckRejects(t, f, "dy-adversary-check", protocol.DiagCode, `End "ok" (Name "pub") Stop`)
	domainCheckRejects(t, f, "ifc-secret-proof", protocol.DiagCode, `"n"`)
	domainCheckRejects(t, f, "equiv-by-typing", protocol.DiagCode, `Branch (Send (Name "yes") Stop) (Send (Name "no") Stop) Stop`)
	domainCheckRejects(t, f, "computational-soundness", protocol.DiagCode, `"a"`)
	domainCheckRejects(t, f, "fs-pcs-verify", protocol.DiagCode, `Name "m"`)
	domainCheckRejects(t, f, "protocol-impl-verify", protocol.DiagCode, `perform transmit(Name "bye")`)
}
