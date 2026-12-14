package hash

//go:generate go run ./gen

import (
	"encoding/binary"
	"math/bits"
)

const blake2bBlockSize = 128

var blake2bIV = [8]uint64{
	0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
	0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
}

func blake2bMix(a, b, c, d, x, y uint64) (uint64, uint64, uint64, uint64) {
	a += b + x
	d = bits.RotateLeft64(d^a, -32)
	c += d
	b = bits.RotateLeft64(b^c, -24)
	a += b + y
	d = bits.RotateLeft64(d^a, -16)
	c += d
	b = bits.RotateLeft64(b^c, -63)
	return a, b, c, d
}

// Sum256 computes HILANG's BLAKE2b-256-derived content digest.
func Sum256(data []byte) [32]byte {
	return sum256Prefixed(nil, data)
}

// BytesParts returns the digest of the concatenated parts. Only blocks
// crossing a part boundary and the last block are copied.
func BytesParts(parts ...[]byte) Hash {
	var d Digest
	for _, p := range parts {
		d.Append(p)
	}
	return d.Sum()
}

// Digest incrementally hashes a sequence of bytes without retaining input.
// Its zero value is ready to use, and copying it creates a checkpoint.
type Digest struct {
	state [8]uint64
	block [blake2bBlockSize]byte
	total uint64
	used  int
}

// Append adds p to the digest.
func (d *Digest) Append(p []byte) {
	if len(p) == 0 {
		return
	}
	d.total += uint64(len(p))
	if d.used == 0 {
		d.state = blake2bInit()
	} else {
		n := copy(d.block[d.used:], p)
		d.used += n
		p = p[n:]
		if len(p) == 0 {
			return
		}
		blake2bBlocks(&d.state, d.block[:], blake2bBlockSize, false)
	}
	// Keep one block pending, even if it is full: it may be the final block.
	if n := nonFinalBytes(len(p)); n != 0 {
		blake2bBlocks(&d.state, p[:n], blake2bBlockSize, false)
		p = p[n:]
	}
	d.used = copy(d.block[:], p)
}

// Sum returns the content address of the bytes appended so far without
// consuming the digest.
func (d *Digest) Sum() Hash {
	if d.used == 0 {
		return Bytes(nil)
	}
	h := d.state
	return Hash(sum256Tail(&h, nil, d.block[:d.used], d.total))
}

// sum256Prefixed hashes a short prefix (less than one block) followed by data.
// Only blocks that straddle the prefix or need final padding are copied.
func sum256Prefixed(prefix, data []byte) [32]byte {
	h := blake2bInit()
	return sum256Tail(&h, prefix, data, uint64(len(prefix))+uint64(len(data)))
}

func blake2bInit() [8]uint64 {
	h := blake2bIV
	h[0] ^= 0x01010000 ^ 32 // digest length 32, unkeyed, fanout 1, depth 1
	return h
}

// nonFinalBytes counts complete blocks before the last byte, treating
// the final full block as final rather than adding an empty block.
func nonFinalBytes(n int) int {
	return max(n-1, 0) &^ (blake2bBlockSize - 1)
}

func blake2bBlocksGeneric(h *[8]uint64, blocks []byte, t uint64, last bool) {
	for len(blocks) != 0 {
		blake2bCompress(h, (*[blake2bBlockSize]byte)(blocks), t, last)
		blocks = blocks[blake2bBlockSize:]
	}
}

func sum256Tail(h *[8]uint64, prefix, data []byte, total uint64) [32]byte {
	// Existing HILANG addresses use 128 for every non-final block instead of
	// RFC 7693's running offset. The final block uses the total byte count.
	if len(prefix) != 0 && total > blake2bBlockSize {
		var first [blake2bBlockSize]byte
		n := copy(first[:], prefix)
		data = data[copy(first[n:], data):]
		prefix = nil
		blake2bBlocks(h, first[:], blake2bBlockSize, false)
	}
	if n := nonFinalBytes(len(data)); n != 0 {
		blake2bBlocks(h, data[:n], blake2bBlockSize, false)
		data = data[n:]
	}
	if len(data) == blake2bBlockSize {
		blake2bBlocks(h, data, total, true)
	} else {
		var last [blake2bBlockSize]byte
		n := copy(last[:], prefix)
		copy(last[n:], data)
		blake2bBlocks(h, last[:], total, true)
	}
	return digestBytes(h)
}

func digestBytes(h *[8]uint64) [32]byte {
	var out [32]byte
	for i := range 4 {
		binary.LittleEndian.PutUint64(out[i*8:], h[i])
	}
	return out
}
