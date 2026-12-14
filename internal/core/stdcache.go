package core

import (
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/query"
)

// The checked library modules persist across compilations in the per-user
// query.ToolStore. An entry is the CORE payload of one module, addressed by
// its BLAKE2b hash; its ref key names the compiler's build (query.ToolKey,
// which covers the embedded library sources and the elaborator and kernel
// that produced the payload), the module path and the hash of its source.
// The ref is written only after Check admitted the module, and the store
// verifies a payload's address when it reads it, so a hit is exactly the
// module this compiler elaborated and checked. The declarations a program
// keeps are re-checked with the importing module in any case. Without a
// user cache directory the library is elaborated once per process.

// stdCacheKey is the ref key of library module path with source hash src.
func stdCacheKey(path string, src hash.Hash) (hash.Hash, error) {
	return query.ToolKey("std-module", []byte(path), src[:])
}

// cachedStd returns the checked module a previous compilation by this
// compiler stored under key, if any.
func cachedStd(store *query.Store, key hash.Hash) (ir.Module, bool) {
	h, ok := store.Ref(key)
	if !ok {
		return ir.Module{}, false
	}
	data, ok := store.Get(h)
	if !ok {
		return ir.Module{}, false
	}
	return ir.Module{IR: ir.CORE, Data: data, Hash: h}, true
}

// storeStd records the checked module m under key.
func storeStd(store *query.Store, key hash.Hash, m ir.Module) error {
	h, err := store.Put(m.Data)
	if err != nil {
		return err
	}
	return store.SetRef(key, h)
}
