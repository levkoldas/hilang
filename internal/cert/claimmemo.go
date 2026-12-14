package cert

import (
	"fmt"
	"sync/atomic"

	"hilang/internal/query"
)

// Re-checked claims persist across compilations in the per-user
// query.ToolStore: whether a proof payload re-checks under a relation is a
// deterministic function of the payload's bytes, the relation and the
// checkers, so it is keyed by the compiler's build (query.ToolKey, which
// covers every checker built into it) with the relation and the payload's
// content address. Only claims that re-checked are recorded; a failing
// claim is re-checked and reported every time. The store is used once
// PersistChecks was called (by the compiler, whose external checkers are
// the backend's), so tests that pass other checkers neither read nor grow
// it.

var persistChecks atomic.Bool

// PersistChecks makes claim re-checks read and record their outcomes in
// the per-user store, for the rest of the process.
func PersistChecks() { persistChecks.Store(true) }

// checkedBefore reports whether an earlier compilation by this build
// re-checked the payload of k.
func checkedBefore(k proofKey) (bool, error) {
	if !persistChecks.Load() {
		return false, nil
	}
	store, err := query.ToolStore()
	if err != nil || store == nil {
		return false, err
	}
	ref, err := query.ToolKey("cert-claim", []byte(k.relation), k.before[:], k.after[:], k.digest[:])
	if err != nil {
		return false, err
	}
	h, ok := store.Ref(ref)
	return ok && h == k.digest, nil
}

// noteChecked records that the payload of k re-checked.
func noteChecked(k proofKey) error {
	checkedPayloads.Store(k, struct{}{})
	if !persistChecks.Load() {
		return nil
	}
	store, err := query.ToolStore()
	if err != nil || store == nil {
		return err
	}
	ref, err := query.ToolKey("cert-claim", []byte(k.relation), k.before[:], k.after[:], k.digest[:])
	if err != nil {
		return err
	}
	if err := store.SetRef(ref, k.digest); err != nil {
		return fmt.Errorf("cert: the claim cache: %w", err)
	}
	return nil
}
