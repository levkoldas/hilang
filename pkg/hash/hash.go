// Package hash exposes HILANG content addresses to external Go tools.
package hash

import "hilang/internal/hash"

// Hash is a fixed-width content address.
type Hash = hash.Hash

// Bytes returns the content address of data.
func Bytes(data []byte) Hash { return hash.Bytes(data) }

// From returns the content address of a canonical CBOR value.
func From(v any) Hash { return hash.From(v) }
