// Package hash implements the content addresses used throughout HILANG.
package hash

import (
	"encoding/hex"
	"fmt"

	"hilang/internal/cbor"
)

// Hash is a fixed 32-byte HILANG content address used by cache keys and manifests.
type Hash [32]byte

// Bytes returns the digest of data.
func Bytes(data []byte) Hash { return Hash(Sum256(data)) }

// String returns the lowercase hexadecimal digest.
func (h Hash) String() string { return hex.EncodeToString(h[:]) }

// Parse decodes a digest written as exactly 64 hexadecimal digits.
func Parse(s string) (Hash, error) {
	var h Hash
	if len(s) != 2*len(h) {
		return h, fmt.Errorf("hash: %d hex digits, want %d", len(s), 2*len(h))
	}
	if _, err := hex.Decode(h[:], []byte(s)); err != nil {
		return Hash{}, err
	}
	return h, nil
}

// From returns the digest of a canonical CBOR encoding of v.
func From(v any) Hash {
	if data, ok := v.([]byte); ok {
		return ByteString(data)
	}
	wire := cbor.BorrowEncoder(64)
	*wire = cbor.Append(*wire, v)
	h := Bytes(*wire)
	cbor.ReleaseEncoder(wire)
	return h
}

// ByteString hashes the canonical CBOR byte string for data without copying
// the payload into an encoding buffer.
func ByteString(data []byte) Hash {
	var header [9]byte
	return Hash(sum256Prefixed(cbor.AppendByteStringHeader(header[:0], len(data)), data))
}

// MarshalText encodes the digest as lowercase hexadecimal.
func (h Hash) MarshalText() ([]byte, error) { return []byte(h.String()), nil }

// UnmarshalText decodes a digest written by MarshalText.
func (h *Hash) UnmarshalText(b []byte) error {
	parsed, err := Parse(string(b))
	if err != nil {
		return err
	}
	*h = parsed
	return nil
}
