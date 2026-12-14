package toolkit

import (
	"os"
	"strings"
	"testing"

	"hilang/internal/hash"
)

func sourceOf(t *testing.T, path string) Source {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return Source{Path: path, Data: data, Hash: hash.Bytes(data)}
}

func findingCodes(r domainReport) []string {
	var out []string
	for _, f := range r.Findings {
		out = append(out, f.Code)
	}
	return out
}

// hisync reads services.hi's task tree and crypto_ledger.hi's
// deterministic spawns; a recursive task that never polls its token is a
// finding at its source.
func TestSyncToolReadsTaskTrees(t *testing.T) {
	r, code := checkSync(domainInput{Sources: []Source{sourceOf(t, "../../testdata/services.hi"), sourceOf(t, "../../testdata/crypto_ledger.hi")}})
	if code != ExitOK || r.Metrics["taskTrees"] != 1 || r.Metrics["scopes"] != 2 || r.Metrics["parallelSites"] != 1 {
		t.Fatalf("exit %d, metrics %v, findings %v", code, r.Metrics, r.Findings)
	}
	r, _ = checkSync(domainInput{Sources: []Source{sourceOf(t, "../../testdata/reject/structured_nocancel.hi")}})
	if strings.Join(findingCodes(r), ",") != "E.SYNC.CANCEL" || r.Findings[0].Span.Line == 0 {
		t.Fatalf("findings %v", r.Findings)
	}
}

// hiwasmfx reports the four handlers of coroutines.hi and rejects a
// multishot continuation capturing a linear value.
func TestWasmFXToolReadsHandlers(t *testing.T) {
	r, code := checkWasmFX(domainInput{Sources: []Source{sourceOf(t, "../../testdata/coroutines.hi")}})
	if code != ExitOK || r.Metrics["handlers"] != 4 || r.Metrics["yielding"] != 3 || len(r.Evidence) != 4 {
		t.Fatalf("exit %d, metrics %v, evidence %v, findings %v", code, r.Metrics, r.Evidence, r.Findings)
	}
	r, _ = checkWasmFX(domainInput{Sources: []Source{sourceOf(t, "../../testdata/reject/fx_capture.hi")}})
	if strings.Join(findingCodes(r), ",") != "E.WASMFX.MULTISHOT" {
		t.Fatalf("findings %v", r.Findings)
	}
}

// hitx proves bank.hi's history serializable and rejects write skew.
func TestTxToolChecksHistories(t *testing.T) {
	r, code := checkTx(domainInput{Sources: []Source{sourceOf(t, "../../testdata/bank.hi")}})
	if code != ExitOK || r.Metrics["histories"] != 1 || r.Metrics["transactions"] != 2 || r.Metrics["isolated"] != 1 {
		t.Fatalf("exit %d, metrics %v, findings %v", code, r.Metrics, r.Findings)
	}
	r, _ = checkTx(domainInput{Sources: []Source{sourceOf(t, "../../testdata/reject/txn_skew.hi")}})
	if strings.Join(findingCodes(r), ",") != "E.TX.ISOLATION" {
		t.Fatalf("findings %v", r.Findings)
	}
}

// himodel explores services.hi's counter specification and reports a
// violated invariant.
func TestModelToolChecksSpecs(t *testing.T) {
	r, code := checkModel(domainInput{Sources: []Source{sourceOf(t, "../../testdata/services.hi")}})
	if code != ExitOK || r.Metrics["specs"] != 1 || r.Metrics["states"] != 5 {
		t.Fatalf("exit %d, metrics %v, findings %v", code, r.Metrics, r.Findings)
	}
	r, _ = checkModel(domainInput{Sources: []Source{sourceOf(t, "../../testdata/reject/tla_invariant.hi")}})
	if strings.Join(findingCodes(r), ",") != "E.MODEL.INVARIANT" {
		t.Fatalf("findings %v", r.Findings)
	}
}
