package core

import (
	"encoding/binary"
	"fmt"
	"slices"
	"sync"

	"hilang/internal/hash"
	"hilang/internal/query"
)

// Proved theorems are remembered by the content address of everything
// their check reads (theoremKey), so a theorem the kernel admitted is not
// re-proved when the same declarations meet again: in the re-admission of
// a module after each rewriting pass, in the proof passes that replay its
// theorems, and in every later program that links the same library
// theorems. The proof checker reads a theorem's environment only by name
// (the laws and functions its steps cite and unfold, the constructors of
// the types it inducts on, the signatures of the functions its statement
// applies), so the key covers the theorem's own encoding and, transitively
// through every name each covered declaration mentions (declNames, an
// over-approximation), the encoding of the declaration of that name, or
// its absence, and whether it precedes the theorem (only earlier laws are
// usable). Only admissions are remembered: a failing proof is re-checked
// and reported every time. Admissions persist in the per-user
// query.ToolStore under the compiler's build (query.ToolKey), like the
// library cache (stdcache.go); without a user cache directory they are
// remembered per process.

var provedTheorems sync.Map // theoremKey → struct{}

// theoremKey is the content address of what checking d reads in env when
// declarations before limit are usable. It is computed from the
// declarations as they are at the check (the kernel annotates the trees it
// checks), so nothing of an earlier key is reused.
func (env *proofEnv) theoremKey(d *Decl, limit int) hash.Hash {
	owner := map[string]string{} // constructor → its data type
	for data, ctors := range env.data {
		for _, c := range ctors {
			owner[c] = data
		}
	}
	seen := map[string]bool{}
	var work []string
	visit := func(x *Decl) {
		set := map[string]bool{}
		declNames(x, set)
		for n := range set {
			if !seen[n] {
				seen[n] = true
				work = append(work, n)
			}
		}
	}
	visit(d)
	for len(work) > 0 {
		n := work[len(work)-1]
		work = work[:len(work)-1]
		if x := env.decls[n]; x != nil {
			visit(x)
		}
		if data, ok := owner[n]; ok && !seen[data] {
			seen[data] = true
			work = append(work, data)
		}
	}
	names := make([]string, 0, len(seen))
	for n := range seen {
		names = append(names, n)
	}
	slices.Sort(names)
	e := wireScratch.Get().(*wireEncoder)
	defer e.release()
	digest := func(x *Decl) hash.Hash {
		e.Encoder = e.Encoder[:0]
		e.decl(x)
		return hash.Bytes(e.Encoder)
	}
	own := digest(d)
	key := append([]byte("hilang-theorem-cone-v1\x00"), own[:]...)
	for _, n := range names {
		key = binary.AppendUvarint(key, uint64(len(n)))
		key = append(key, n...)
		x := env.decls[n]
		switch {
		case x == nil:
			key = append(key, 0)
			continue
		case x == d:
			key = append(key, 1)
			continue
		case env.order[n] < limit:
			key = append(key, 2)
		default:
			key = append(key, 3)
		}
		h := digest(x)
		key = append(key, h[:]...)
	}
	return hash.Bytes(key)
}

// theoremProved reports whether a theorem with key was admitted before, in
// this process or by an earlier compilation of this compiler build.
func theoremProved(key hash.Hash) (bool, error) {
	if _, ok := provedTheorems.Load(key); ok {
		return true, nil
	}
	store, err := query.ToolStore()
	if err != nil || store == nil {
		return false, err
	}
	ref, err := query.ToolKey("core-theorem", key[:])
	if err != nil {
		return false, err
	}
	if h, ok := store.Ref(ref); ok && h == key {
		provedTheorems.Store(key, struct{}{})
		return true, nil
	}
	return false, nil
}

// noteProved remembers that the theorem with key was admitted.
func noteProved(key hash.Hash) error {
	provedTheorems.Store(key, struct{}{})
	store, err := query.ToolStore()
	if err != nil || store == nil {
		return err
	}
	ref, err := query.ToolKey("core-theorem", key[:])
	if err != nil {
		return err
	}
	if err := store.SetRef(ref, key); err != nil {
		return fmt.Errorf("core: the proof cache: %w", err)
	}
	return nil
}

// contradictions remembers, by the content address of a context
// (contextKey), whether its hypotheses contradict each other.
var contradictions sync.Map // contextKey → bool

// contextKey is the content address of a context's hypotheses and integer
// variables.
func contextKey(hyps, ints []string) hash.Hash {
	key := []byte("hilang-contradiction-v1\x00")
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
