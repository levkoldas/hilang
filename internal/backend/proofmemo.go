package backend

import (
	"encoding/binary"
	"errors"
	"sync"
	"sync/atomic"

	"hilang/internal/hash"
	"hilang/internal/query"
)

// The proof memo (proveChange) persists across compilations in the
// per-user query.ToolStore: a change's proof outcome — its claims, or none
// with the counterexample found — is a deterministic function of the two
// function texts and of the provers, so it is keyed by the compiler's
// build (query.ToolKey) and the two text hashes. A build with other
// provers never reads another's outcomes, "not proved" included. New
// outcomes are written by SaveProofs, which the compiler calls once per
// compilation. The store is used only once PersistProofs was called, so
// the backend's own tests neither read nor grow it.

var persistProofs atomic.Bool

// PersistProofs makes proveChange read change-proof outcomes from the
// per-user store and queue new ones for SaveProofs, for the rest of the
// process.
func PersistProofs() { persistProofs.Store(true) }

// unsavedProofs are the outcomes this process computed and has not yet
// written to the store.
var unsavedProofs struct {
	sync.Mutex
	keys   [][2]hash.Hash
	proofs []changeProof
}

// storedProofKey is the store ref key of the outcome for key.
func storedProofKey(key [2]hash.Hash) (hash.Hash, error) {
	return query.ToolKey("backend-change-proof", key[0][:], key[1][:])
}

// loadProof returns the outcome a previous compilation by this build
// stored for key.
func loadProof(key [2]hash.Hash) (changeProof, bool) {
	if !persistProofs.Load() {
		return changeProof{}, false
	}
	store, err := query.ToolStore()
	if err != nil || store == nil {
		return changeProof{}, false
	}
	ref, err := storedProofKey(key)
	if err != nil {
		return changeProof{}, false
	}
	h, ok := store.Ref(ref)
	if !ok {
		return changeProof{}, false
	}
	data, ok := store.Get(h)
	if !ok {
		return changeProof{}, false
	}
	r, err := decodeChangeProof(data)
	return r, err == nil
}

// noteProof queues the outcome for key for SaveProofs.
func noteProof(key [2]hash.Hash, r changeProof) {
	if !persistProofs.Load() {
		return
	}
	unsavedProofs.Lock()
	unsavedProofs.keys = append(unsavedProofs.keys, key)
	unsavedProofs.proofs = append(unsavedProofs.proofs, r)
	unsavedProofs.Unlock()
}

// SaveProofs writes the change-proof outcomes computed since the last call
// to the per-user store, so later compilations by this build reuse them.
func SaveProofs() error {
	unsavedProofs.Lock()
	keys, proofs := unsavedProofs.keys, unsavedProofs.proofs
	unsavedProofs.keys, unsavedProofs.proofs = nil, nil
	unsavedProofs.Unlock()
	if len(keys) == 0 {
		return nil
	}
	store, err := query.ToolStore()
	if err != nil {
		return err
	}
	if store == nil {
		return nil
	}
	for i, key := range keys {
		ref, err := storedProofKey(key)
		if err != nil {
			return err
		}
		h, err := store.Put(encodeChangeProof(proofs[i]))
		if err != nil {
			return err
		}
		if err := store.SetRef(ref, h); err != nil {
			return err
		}
	}
	return nil
}

// encodeChangeProof writes the claims (rule, relation, both sides, magic
// triple) and the counterexample, every length and number a varint.
func encodeChangeProof(r changeProof) []byte {
	var b []byte
	bytes := func(p []byte) {
		b = binary.AppendUvarint(b, uint64(len(p)))
		b = append(b, p...)
	}
	b = binary.AppendUvarint(b, uint64(len(r.claims)))
	for _, c := range r.claims {
		b = binary.AppendUvarint(b, uint64(c.rule))
		bytes([]byte(c.relation))
		bytes(c.lhs)
		bytes(c.rhs)
		for _, v := range c.magic {
			b = binary.AppendVarint(b, v)
		}
	}
	b = binary.AppendUvarint(b, uint64(len(r.counter)))
	for _, v := range r.counter {
		b = binary.AppendUvarint(b, v)
	}
	return b
}

var errProofEncoding = errors.New("backend: malformed stored change proof")

// decodeChangeProof inverts encodeChangeProof.
func decodeChangeProof(b []byte) (changeProof, error) {
	var r changeProof
	bad := false
	uvarint := func() uint64 {
		v, n := binary.Uvarint(b)
		if n <= 0 {
			bad = true
			return 0
		}
		b = b[n:]
		return v
	}
	bytes := func() []byte {
		n := uvarint()
		if bad || n > uint64(len(b)) {
			bad = true
			return nil
		}
		p := b[:n:n]
		b = b[n:]
		return p
	}
	claims := uvarint()
	if claims > uint64(len(b)) {
		return changeProof{}, errProofEncoding
	}
	for range claims {
		var c ruleClaim
		c.rule = ruleID(uvarint())
		c.relation = string(bytes())
		c.lhs, c.rhs = bytes(), bytes()
		for k := range c.magic {
			v, n := binary.Varint(b)
			if n <= 0 {
				return changeProof{}, errProofEncoding
			}
			c.magic[k], b = v, b[n:]
		}
		if bad {
			return changeProof{}, errProofEncoding
		}
		r.claims = append(r.claims, c)
	}
	counter := uvarint()
	if counter > uint64(len(b)) {
		return changeProof{}, errProofEncoding
	}
	for range counter {
		r.counter = append(r.counter, uvarint())
	}
	if bad || len(b) != 0 {
		return changeProof{}, errProofEncoding
	}
	return r, nil
}
