package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/txn"
	"hilang/internal/pass"
)

func TestTransactionPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/bank.hi")
	arts := runDomainPasses(t, m, "transaction-effect-check", "isolation-level-verify", "serializability-proof",
		"separation-iso-verify", "tla-iso-check", "blackbox-serial-check", "iso-hierarchy-reduce", "conflict-policy-check")
	// Transfer 2 reads transfer 1's deposit: the client-centric execution
	// and the polygraph's witness both put 1 first, the polygraph through
	// the write-read edge 1 → 2.
	cc := arts.get("tla-iso-check").items[0].get("result")
	if o := cc.get("execution"); o == nil || len(o.items) != 2 || o.items[0].u != 1 || o.items[1].u != 2 {
		t.Fatalf("tla-iso-check execution %+v", o)
	}
	bb := arts.get("blackbox-serial-check").items[0].get("result")
	if e := bb.get("edges"); e == nil || len(e.items) != 1 || e.items[0].items[0].u != 1 || e.items[0].items[1].u != 2 {
		t.Fatalf("blackbox-serial-check edges %+v", e)
	}
	levels := arts.get("iso-hierarchy-reduce").items[0].get("result").get("levels")
	if levels == nil || len(levels.items) != 3 {
		t.Fatalf("iso-hierarchy-reduce levels %+v", levels)
	}
	for _, l := range levels.items {
		if !l.get("holds").b || l.get("witness").text != "serializable" {
			t.Fatalf("level %s: holds %v, witness %s; the serializable execution proves every level", l.get("level").text, l.get("holds").b, l.get("witness").text)
		}
	}
}

// TestWeakIsoTransform promotes the pivot reads of a snapshot write skew:
// the transformed module performs an identity write after each, and its
// history now has concurrent writers of both accounts, which
// first-committer-wins forbids.
func TestWeakIsoTransform(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/txn_snapshot.hi")
	runDomainPasses(t, m, "isolation-level-verify", "separation-iso-verify", "tla-iso-check", "serializability-proof", "blackbox-serial-check")
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	p, _ := r.Get("weak-iso-transform")
	res, err := pass.Execute(&pass.Context{}, p, m)
	if err != nil || res.Status != pass.Transformed {
		t.Fatalf("weak-iso-transform: %v (%s)", err, res.Status)
	}
	if err := pass.Check("weak-iso-transform", res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
		t.Fatal(err)
	}
	promoted := decodeArtifact(t, res.Artifact).items[0].get("result").get("promoted")
	if promoted == nil || len(promoted.items) != 2 || promoted.items[0].get("key").text != "Bob" || promoted.items[1].get("key").text != "Alice" {
		t.Fatalf("promoted %+v, want Bob by 1 and Alice by 2", promoted)
	}
	md, err := core.Decode(res.Module)
	if err != nil {
		t.Fatal(err)
	}
	hs, err := txn.Extract(domains.Load(&md).Select("Txn"))
	if err != nil {
		t.Fatal(err)
	}
	var identity int
	for i, op := range hs[0].Ops {
		if op.Kind == "write" && i > 0 && hs[0].Ops[i-1].Kind == "read" && hs[0].Ops[i-1].Key == op.Key && op.Value == 0 {
			identity++
		}
	}
	if identity != 2 {
		t.Fatalf("transformed history %+v has %d identity writes, want 2", hs[0].Ops, identity)
	}
	if err := hs[0].CheckLevel(); err == nil {
		t.Fatal("the transformed skew still commits both transactions under first-committer-wins")
	}
}

func TestTransactionRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/txn_unended.hi", "transaction-effect-check", txn.DiagCode, "total fn dangling …")
	for _, name := range []string{"isolation-level-verify", "serializability-proof", "separation-iso-verify", "tla-iso-check", "blackbox-serial-check"} {
		rejectedAt(t, "../../testdata/reject/txn_skew.hi", name, txn.DiagCode, "total fn skew …")
	}
	rejectedAt(t, "../../testdata/reject/txn_merge.hi", "conflict-policy-check", txn.DiagCode, "perform write(1, Acct, 7)")
}
