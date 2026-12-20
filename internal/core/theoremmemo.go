package core

import (
	"encoding/binary"
	"slices"
	"strings"
	"sync"

	"hilang/internal/hash"
)

// Within one process the kernel checks a theorem once per content: the
// pass pipeline re-admits the module after every rewriting pass, and a
// theorem whose proof and environment did not change is admitted again
// from the memo. The key covers everything the check reads (theoremKey);
// the memo lives in this process only, filled by this process's kernel,
// so no stored or transmitted answer ever stands in for a check.

var checkedTheorems sync.Map // theoremKey → struct{}

// theoremKey is the content address of what checking d reads in env when
// declarations before limit are usable. It is computed from the
// declarations as they are at the check (the kernel annotates the trees it
// checks), so nothing of an earlier key is reused.
func (env *proofEnv) theoremKey(d *Decl, limit int) hash.Hash {
	owner := map[string]string{} // constructor → its data type
	for data, ctors := range env.data.All() {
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
		if x := env.decls.At(n); x != nil {
			visit(x)
		}
		if data, ok := owner[n]; ok && !seen[data] {
			seen[data] = true
			work = append(work, data)
		}
		// A class projection C.m reads the structure C (methodCall).
		if i := strings.LastIndexByte(n, '.'); i > 0 && !seen[n[:i]] {
			seen[n[:i]] = true
			work = append(work, n[:i])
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
		x := env.decls.At(n)
		switch {
		case x == nil:
			key = append(key, 0)
			continue
		case x == d:
			key = append(key, 1)
			continue
		case env.order.At(n) < limit:
			key = append(key, 2)
		default:
			key = append(key, 3)
		}
		h := digest(x)
		key = append(key, h[:]...)
	}
	return hash.Bytes(key)
}
