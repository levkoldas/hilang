package passes

import (
	"errors"
	"os"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dist"
	"hilang/internal/domains/ledger"
	"hilang/internal/hash"
)

func TestLedgerConcurrencyPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/crypto_ledger.hi")
	arts := runDomainPasses(t, m, "ledger-check", "asset-linear-check", "mpst-check", "deterministic-parallel-check", "stm-lower")
	// The first path (big transfer): Alice keeps 10 of her 100.
	if b, _ := arts.get("ledger-check").items[0].get("result").get("balances").get("Alice").uintValue(); b != 10 {
		t.Fatalf("Alice holds %d", b)
	}
	var strategies []string
	for _, r := range arts.get("stm-lower").items {
		strategies = append(strategies, r.get("result").get("strategy").text)
	}
	if strings.Join(strategies, ",") != "lock 0,single-load,lock 0" {
		t.Fatalf("stm strategies %v", strategies)
	}
}

// stm-lower brackets every locked transaction with the generated lock
// functions; the kernel re-admits the module.
func TestSTMLowerInsertsLocks(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/crypto_ledger.hi")
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	txs := ledger.ExtractTransactions(v)
	ledger.AssignLocks(txs)
	out, err := ledger.LowerSTM(v, txs)
	if err != nil {
		t.Fatal(err)
	}
	if err := checkCoreModule(*out); err != nil {
		t.Fatalf("kernel: %v", err)
	}
	for _, d := range out.Decls {
		if d.Name != "worker" {
			continue
		}
		body := d.Body.String()
		if strings.Count(body, "stm_lock") != 1 || strings.Count(body, "stm_unlock") != 1 {
			t.Fatalf("worker: %s", body)
		}
	}
}

func TestLedgerRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/ledger_overdraw.hi", "ledger-check", ledger.DiagCode, "perform transfer(Alice, Bob, 80)")
	rejectedAt(t, "../../testdata/reject/asset_shared.hi", "asset-linear-check", ledger.DiagCode, "(a : Asset")
	rejectedAt(t, "../../testdata/reject/mpst_deviate.hi", "mpst-check", ledger.DiagCode, "perform sent(Server, Client, Resp)")
	rejectedAt(t, "../../testdata/reject/deterministic_race.hi", "deterministic-parallel-check", ledger.DiagCode, "spawn (fn (k : Int) => put s k) 2")
	rejectedAt(t, "../../testdata/reject/consensus_small.hi", "fault-model-typecheck", dist.DiagCode, "Cluster 2 1")
}

// A double spend of a linear asset is a type error the elaborator reports
// at the second use.
func TestAssetDoubleSpendIsTypeError(t *testing.T) {
	const path = "../../testdata/reject/asset_double_spend.hi"
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	_, err = core.Elaborate(src, hash.Bytes(src))
	var d core.Diagnostic
	if !errors.As(err, &d) || d.Code != "core-type" || !strings.Contains(d.Message, "linear variable a used more than once") {
		t.Fatalf("double spend: %v", err)
	}
	if got := string(src[d.Span.Lo:d.Span.Hi]); got != "a" {
		t.Fatalf("rejected at %q", got)
	}
}
