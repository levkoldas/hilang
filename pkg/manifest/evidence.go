package manifest

import (
	"bytes"
	"fmt"

	"github.com/klauspost/compress/zstd"

	"hilang/internal/cert"
	"hilang/internal/hash"
)

// The proof material of a compilation is mostly repetition: every
// transformed CORE module is the elaborated module with a few declarations
// changed, and the backend's reference-lowering payloads embed the CORE
// module again. A manifest therefore stores it as evidence chunks: every
// item (the CORE module, each transformed module, each proof payload) is
// cut into content-defined chunks, each distinct chunk is kept once (its
// content address decides sameness), and the distinct chunks are
// compressed together in one zstd frame. An item is the list of its
// chunks' indices. Unpacking restores every item byte for byte, so the
// verifier recomputes and checks every content address as before.

// PackedValidation is the wire form of Validation in a manifest.
type PackedValidation struct {
	Start   hash.Hash
	Entries []Entry
	Backend []cert.ReflCert
	// Evidence is the zstd frame of the distinct chunks, concatenated in
	// order of first use; Chunks are their lengths.
	Evidence []byte
	Chunks   []uint64
	// Core, Modules and Payloads are the items as chunk indices.
	Core     []uint64
	Modules  [][]uint64
	Payloads [][]uint64
}

// Content-defined chunking (a gear rolling hash, as FastCDC): a chunk ends
// after a byte where the hash's low chunkBits bits are zero, at least
// chunkMin and at most chunkMax bytes from its start. The boundaries
// depend only on nearby bytes, so an edit inside an item moves only the
// chunks around it and the rest are shared with the unedited item.
const (
	chunkMin  = 256
	chunkBits = 10
	chunkMax  = 16 << 10
	// evidenceMax bounds the unpacked evidence a manifest may claim.
	evidenceMax = 1 << 32
)

// gear is the rolling hash's byte table: a fixed xorshift64 sequence.
var gear = func() (g [256]uint64) {
	x := uint64(0x9E3779B97F4A7C15)
	for i := range g {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		g[i] = x
	}
	return g
}()

// nextChunk is the length of the chunk starting b.
func nextChunk(b []byte) int {
	n := min(len(b), chunkMax)
	var h uint64
	for i := range n {
		h = h<<1 + gear[b[i]]
		if i >= chunkMin && h&(1<<chunkBits-1) == 0 {
			return i + 1
		}
	}
	return n
}

// PackValidation is v's wire form.
func PackValidation(v Validation) (PackedValidation, error) {
	p := PackedValidation{Start: v.Start, Entries: v.Entries, Backend: v.Backend}
	index := map[hash.Hash]uint64{}
	var store []byte
	pack := func(item []byte) []uint64 {
		refs := make([]uint64, 0, len(item)/(1<<chunkBits)+1)
		for len(item) > 0 {
			n := nextChunk(item)
			c := item[:n]
			item = item[n:]
			h := hash.Bytes(c)
			i, ok := index[h]
			if !ok {
				i = uint64(len(p.Chunks))
				index[h] = i
				p.Chunks = append(p.Chunks, uint64(n))
				store = append(store, c...)
			}
			refs = append(refs, i)
		}
		return refs
	}
	p.Core = pack(v.Core)
	p.Modules = make([][]uint64, len(v.Modules))
	for i, m := range v.Modules {
		p.Modules[i] = pack(m)
	}
	p.Payloads = make([][]uint64, len(v.Payloads))
	for i, pl := range v.Payloads {
		p.Payloads[i] = pack(pl)
	}
	enc, err := zstd.NewWriter(nil, zstd.WithEncoderLevel(zstd.SpeedBetterCompression), zstd.WithEncoderConcurrency(1))
	if err != nil {
		return p, err
	}
	p.Evidence = enc.EncodeAll(store, nil)
	return p, enc.Close()
}

// unpack restores the items of p.
func (p *PackedValidation) unpack() (Validation, error) {
	v := Validation{Start: p.Start, Entries: p.Entries, Backend: p.Backend}
	var total uint64
	for _, n := range p.Chunks {
		if n == 0 || n > chunkMax {
			return v, fmt.Errorf("manifest: an evidence chunk of %d bytes", n)
		}
		total += n
	}
	if total > evidenceMax {
		return v, fmt.Errorf("manifest: %d bytes of evidence", total)
	}
	dec, err := zstd.NewReader(nil, zstd.WithDecoderConcurrency(1), zstd.WithDecoderMaxMemory(total+1))
	if err != nil {
		return v, err
	}
	defer dec.Close()
	store, err := dec.DecodeAll(p.Evidence, make([]byte, 0, total))
	if err != nil {
		return v, fmt.Errorf("manifest: evidence: %w", err)
	}
	if uint64(len(store)) != total {
		return v, fmt.Errorf("manifest: evidence holds %d bytes, its chunks %d", len(store), total)
	}
	chunks := make([][]byte, len(p.Chunks))
	for i, n := range p.Chunks {
		chunks[i], store = store[:n:n], store[n:]
	}
	item := func(refs []uint64) ([]byte, error) {
		var size uint64
		for _, i := range refs {
			if i >= uint64(len(chunks)) {
				return nil, fmt.Errorf("manifest: evidence chunk %d of %d", i, len(chunks))
			}
			size += uint64(len(chunks[i]))
		}
		var b bytes.Buffer
		b.Grow(int(size))
		for _, i := range refs {
			b.Write(chunks[i])
		}
		return b.Bytes(), nil
	}
	if v.Core, err = item(p.Core); err != nil {
		return v, err
	}
	v.Modules = make([][]byte, len(p.Modules))
	for i, refs := range p.Modules {
		if v.Modules[i], err = item(refs); err != nil {
			return v, err
		}
	}
	v.Payloads = make([][]byte, len(p.Payloads))
	for i, refs := range p.Payloads {
		if v.Payloads[i], err = item(refs); err != nil {
			return v, err
		}
	}
	return v, nil
}
