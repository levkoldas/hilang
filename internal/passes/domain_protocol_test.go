package passes

import (
	"os/exec"
	"strings"
	"testing"

	"hilang/internal/domains/protocol"
)

func TestProtocolPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/dh.hi")
	arts := runDomainPasses(t, m, "protocol-model-typecheck", "dy-adversary-check", "ifc-secret-proof", "equiv-by-typing",
		"tamarin-proverif-bridge", "computational-soundness", "protocol-impl-verify", "fs-pcs-verify")
	bridge := arts.get("tamarin-proverif-bridge").items[0].get("result")
	if pv := bridge.get("proverif"); pv == nil || !strings.Contains(pv.text, "inj-event(end_run(x)) ==> inj-event(begin_run(x))") {
		t.Fatalf("ProVerif model without the agreement query: %+v", pv)
	}
	// ProVerif either ran and agreed or is recorded as skipped, never as
	// silently passed.
	if st := bridge.get("external").get("status").text; st != "passed" && st != "skipped" {
		t.Fatalf("external validation status %q", st)
	} else if _, err := exec.LookPath("proverif"); (err == nil) != (st == "passed") {
		t.Fatalf("external validation status %q with proverif lookup %v", st, err)
	}
	dy := arts.get("dy-adversary-check").items[0].get("result")
	if n, _ := dy.get("sessions").uintValue(); n != 2*protocol.Sessions {
		t.Fatalf("dy-adversary-check interleaved %d sessions", n)
	}
	if n, _ := dy.get("states").uintValue(); n < 10 {
		t.Fatalf("dy-adversary-check explored %d states", n)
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
	// The man in the middle on plain Diffie–Hellman.
	rejectedAt(t, "../../testdata/dh_mitm.hi", "dy-adversary-check", protocol.DiagCode, `End "run" (Exp (Exp (Name "g") (Name "x")) (Name "y")) Stop`)
}
