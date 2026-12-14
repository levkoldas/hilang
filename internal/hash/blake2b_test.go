package hash

import (
	"math/rand/v2"
	"testing"

	"hilang/internal/cbor"
)

func TestBLAKE2b256Vector(t *testing.T) {
	got := Bytes([]byte("abc")).String()
	const want = "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319"
	if got != want {
		t.Fatalf("BLAKE2b-256(abc) = %s, want %s", got, want)
	}
}

func TestLongContentAddress(t *testing.T) {
	// Pin the existing multi-block wire digests, which differ from the
	// standard BLAKE2b vectors because of HILANG's non-final block counter.
	data := make([]byte, 257)
	for i := range data {
		data[i] = byte(i*29 + 7)
	}
	const raw = "ccda19c34d5a7b122a826c4e648b7f1d253dff3cab09526bb871ed64c9051e6b"
	const wrapped = "d3a98a4bd1808815566bb48226eec3316c1d0018e82da3dcb0443e3d9415ffd1"
	if got := Bytes(data).String(); got != raw {
		t.Errorf("raw digest = %s, want %s", got, raw)
	}
	if got := From(data).String(); got != wrapped {
		t.Errorf("wrapped digest = %s, want %s", got, wrapped)
	}
}

func TestByteStringHashMatchesCanonicalEncoding(t *testing.T) {
	data := make([]byte, 65536)
	for i := range data {
		data[i] = byte(i*29 + 7)
	}
	// Straddle CBOR header sizes and exact hash block boundaries.
	for _, n := range []int{0, 1, 23, 24, 125, 126, 127, 128, 253, 254, 255, 256, 65535, 65536} {
		if got, want := From(data[:n]), Bytes(cbor.Encode(data[:n])); got != want {
			t.Errorf("wrapped digest for %d bytes = %s, want %s", n, got, want)
		}
	}
}

func TestPrefixCacheMatchesFreshDigestAcrossEdits(t *testing.T) {
	n := 4 * prefixCheckpointBytes
	original := make([]byte, n+257)
	for i := range original {
		original[i] = byte(i*29 + i*i*3 + 7)
	}
	edited := append([]byte(nil), original...)
	edited[2*prefixCheckpointBytes+9] ^= 1
	editedAgain := append([]byte(nil), edited...)
	editedAgain[9] ^= 1

	var c PrefixCache
	for i, data := range [][]byte{
		original, edited, edited[:n], edited[:prefixCheckpointBytes],
		edited[:prefixCheckpointBytes+1], editedAgain, edited,
		edited[:n+128], edited[:n+129], nil, original,
	} {
		if got, want := c.Sum(data), Bytes(data); got != want {
			t.Fatalf("input %d (%d bytes): cached %s, fresh %s", i, len(data), got, want)
		}
	}
}

func TestBytesPartsPreservesBlockBoundaries(t *testing.T) {
	data := make([]byte, 7*blake2bBlockSize+2)
	for i := range data {
		data[i] = byte(i*17 + (i/251)*3)
	}
	for _, n := range []int{0, 1, 127, 128, 129, 255, 256, 257, len(data)} {
		want := Bytes(data[:n])
		for _, a := range []int{0, 1, 24, 127, 128, 129, n} {
			if a > n {
				continue
			}
			for _, b := range []int{a, min(a+128, n), n} {
				if got := BytesParts(data[:a], nil, data[a:b], data[b:n], nil); got != want {
					t.Fatalf("split %d/%d/%d: got %s, want %s", a, b, n, got, want)
				}
			}
		}
	}
}

func TestDigestCheckpointsAtBlockBoundaries(t *testing.T) {
	data := make([]byte, 6*blake2bBlockSize)
	for i := range data {
		data[i] = byte(i*17 + (i/251)*3)
	}
	for _, n := range []int{0, 1, 127, 128, 129, 255, 256, 513} {
		var prefix Digest
		prefix.Append(data[:n])
		wantPrefix := Bytes(data[:n])
		if got := prefix.Sum(); got != wantPrefix {
			t.Fatalf("prefix %d: got %s, want %s", n, got, wantPrefix)
		}
		left, right := prefix, prefix
		left.Append(data[n:])
		right.Append([]byte("different suffix"))
		if got := left.Sum(); got != Bytes(data) {
			t.Fatalf("left branch after prefix %d: got %s", n, got)
		}
		want := Bytes(append(append([]byte(nil), data[:n]...), "different suffix"...))
		if got := right.Sum(); got != want || prefix.Sum() != wantPrefix {
			t.Fatalf("right branch after prefix %d: got %s, want %s", n, got, want)
		}
	}
}

func TestBlockCompressionMatchesPortable(t *testing.T) {
	r := rand.New(rand.NewPCG(128, 256))
	data := make([]byte, 1+514*blake2bBlockSize)
	for i := range data {
		data[i] = byte(r.Uint32())
	}
	for _, n := range []int{1, 2, 3, 16, 17, 514} {
		var got [8]uint64
		for i := range got {
			got[i] = r.Uint64()
		}
		want := got
		// Exercise unaligned blocks, a chain of non-final blocks, and
		// full-width counters with the final flag set.
		end := 1 + (n-1)*blake2bBlockSize
		if n > 1 {
			blake2bBlocks(&got, data[1:end], blake2bBlockSize, false)
			blake2bBlocksGeneric(&want, data[1:end], blake2bBlockSize, false)
			if got != want {
				t.Fatalf("%d non-final blocks: chaining state differs", n-1)
			}
		}
		total := 1<<40 + uint64(n*blake2bBlockSize)
		blake2bBlocks(&got, data[end:end+blake2bBlockSize], total, true)
		blake2bBlocksGeneric(&want, data[end:end+blake2bBlockSize], total, true)
		if got != want {
			t.Fatalf("%d blocks: final chaining state differs", n)
		}
	}
}
