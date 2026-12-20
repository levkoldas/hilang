package manifest

import (
	"bytes"
	"math/rand/v2"
	"testing"

	"hilang/internal/cbor"
)

// Packed proof material decodes to the same items byte for byte, and a
// module version that differs from another in one region costs only the
// chunks around that region.
func TestEvidenceRoundTripSharesChunks(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	core := make([]byte, 1<<20)
	for i := range core {
		core[i] = byte(r.IntN(256))
	}
	edited := bytes.Clone(core)
	copy(edited[500000:], "a declaration the pass rewrote")
	payload := append([]byte("payload header"), core...)
	v := Validation{Core: core, Modules: [][]byte{edited, bytes.Clone(edited)}, Payloads: [][]byte{payload, {}}}
	p, err := PackValidation(v)
	if err != nil {
		t.Fatal(err)
	}
	var distinct uint64
	for _, n := range p.Chunks {
		distinct += n
	}
	if distinct > uint64(len(core))+4*chunkMax {
		t.Fatalf("%d distinct bytes for items sharing one %d-byte module", distinct, len(core))
	}
	// Through the manifest's wire form.
	raw := cbor.EncodeMaps(map[string]any{KeyValidation: p})
	decoded, err := cbor.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	rd := reader{path: "manifest"}
	got := rd.validation(rd.object(decoded)[KeyValidation])
	if rd.err != nil {
		t.Fatal(rd.err)
	}
	if !bytes.Equal(got.Core, core) || len(got.Modules) != 2 || !bytes.Equal(got.Modules[0], edited) || !bytes.Equal(got.Modules[1], edited) ||
		len(got.Payloads) != 2 || !bytes.Equal(got.Payloads[0], payload) || len(got.Payloads[1]) != 0 {
		t.Fatal("unpacked items differ from the packed ones")
	}
}

// A packed item naming a chunk the evidence does not hold, or evidence
// shorter than its chunks, is rejected rather than read past.
func TestEvidenceRejectsMalformedPacking(t *testing.T) {
	p, err := PackValidation(Validation{Core: []byte("module"), Modules: [][]byte{[]byte("module")}})
	if err != nil {
		t.Fatal(err)
	}
	bad := p
	bad.Modules = [][]uint64{{uint64(len(p.Chunks))}}
	if _, err := bad.unpack(); err == nil {
		t.Fatal("an out-of-range chunk index unpacked")
	}
	bad = p
	bad.Chunks = append(append([]uint64{}, p.Chunks...), 7)
	if _, err := bad.unpack(); err == nil {
		t.Fatal("evidence shorter than its chunks unpacked")
	}
}
