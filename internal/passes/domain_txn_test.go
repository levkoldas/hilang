package passes

import (
	"testing"

	"hilang/internal/domains/txn"
)

func TestTransactionPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/bank.hi")
	runDomainPasses(t, m, "transaction-effect-check", "isolation-level-verify", "serializability-proof", "weak-iso-transform",
		"separation-iso-verify", "tla-iso-check", "blackbox-serial-check", "iso-hierarchy-reduce", "conflict-policy-check")
}

func TestTransactionRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/txn_unended.hi", "transaction-effect-check", txn.DiagCode, "total fn dangling …")
	for _, name := range []string{"isolation-level-verify", "serializability-proof", "separation-iso-verify", "tla-iso-check", "blackbox-serial-check"} {
		rejectedAt(t, "../../testdata/reject/txn_skew.hi", name, txn.DiagCode, "total fn skew …")
	}
	rejectedAt(t, "../../testdata/reject/txn_merge.hi", "conflict-policy-check", txn.DiagCode, "perform write(1, Acct, 7)")
}
