package core

import (
	"encoding/binary"
	"fmt"
	"sync"

	"hilang/internal/hash"
	"hilang/internal/query"
)

// Vacuity answers (Prover.Vacuous) are remembered by the content address
// of the context they decide. They are diagnostics, never admissions: the
// kernel re-checks every theorem's proof whenever it checks the theorem
// (proofcheck.go), and nothing it admits depends on these answers.

// contradictions remembers, by the content address of a context
// (contextKey), whether its hypotheses contradict each other.
var contradictions sync.Map // contextKey → bool

// contextKey is the content address of a context's hypotheses and integer
// variables.
func contextKey(hyps, ints []string) hash.Hash {
	key := []byte("hilang-contradiction-v2\x00")
	for _, part := range [][]string{hyps, ints} {
		key = binary.AppendUvarint(key, uint64(len(part)))
		for _, x := range part {
			key = binary.AppendUvarint(key, uint64(len(x)))
			key = append(key, x...)
		}
	}
	return hash.Bytes(key)
}

// contradicts reports whether the in-process prover certifies false from
// hyps (with the Int range facts of ints). The answer is a function of the
// context alone, so it is remembered per process and in the per-user
// store under the compiler's build.
func contradicts(hyps, ints []string) (bool, error) {
	key := contextKey(hyps, ints)
	if v, ok := contradictions.Load(key); ok {
		return v.(bool), nil
	}
	store, err := query.ToolStore()
	if err != nil {
		return false, err
	}
	var ref, yes, no hash.Hash
	if store != nil {
		if ref, err = query.ToolKey("core-contradiction", key[:]); err != nil {
			return false, err
		}
		yes, no = hash.BytesParts(key[:], []byte("contradicts")), hash.BytesParts(key[:], []byte("consistent"))
		if h, ok := store.Ref(ref); ok && (h == yes || h == no) {
			contradictions.Store(key, h == yes)
			return h == yes, nil
		}
	}
	_, _, err = certify((&Formula{Kind: FormFalse}).String(), hyps, ints, hash.Hash{})
	v := err == nil
	contradictions.Store(key, v)
	if store != nil {
		answer := no
		if v {
			answer = yes
		}
		if err := store.SetRef(ref, answer); err != nil {
			return false, fmt.Errorf("core: the proof cache: %w", err)
		}
	}
	return v, nil
}
