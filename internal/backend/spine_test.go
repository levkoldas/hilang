package backend

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"hilang/internal/hash"
)

func TestSaturationWireMatchesLengthPrefixedGraph(t *testing.T) {
	for _, extra := range []int{0, 16 << 10} {
		fn := prFunction()
		fn.Name += strings.Repeat("x", extra)
		e := &elaborator{fn: fn, g: newEgraph(X86_64, nil)}
		e.g.leaf(0)
		blob := e.encode(0)
		want := binary.AppendUvarint(nil, uint64(len(blob)))
		want = append(want, blob...)
		for _, v := range []uint64{24, 1, 7, 1, 1} {
			want = binary.AppendUvarint(want, v)
		}
		s := saturation{iters: 24, saturated: true, refused: 7, nodes: 1, base: true}
		got := s.encode(e)
		if !bytes.Equal(got, want) {
			t.Fatalf("payload length %d: framed graph differs from the legacy format", len(blob))
		}
		d, err := decodeSaturation(got)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(d.blob, blob) || d.iters != s.iters || d.refused != s.refused || d.nodes != s.nodes || !d.saturated || !d.base {
			t.Fatalf("payload length %d: decoding changed the graph or its counters", len(blob))
		}
	}
}

func TestEgraphBlobVarintsMatchWireFormat(t *testing.T) {
	values := []int64{-1 << 63, -8193, -8192, -65, -64, -1, 0, 63, 64, 127, 128, 8191, 8192, 16383, 16384, 1<<63 - 1}
	var got blobWriter
	var want []byte
	for _, v := range values {
		got.i(v)
		got.u(uint64(v))
		want = binary.AppendVarint(want, v)
		want = binary.AppendUvarint(want, uint64(v))
	}
	if !bytes.Equal(got.b, want) {
		t.Fatal("e-graph varints differ from the wire format")
	}
	r := blobReader{b: want}
	for _, v := range values {
		if s, u := r.i(), r.u(); s != v || u != uint64(v) {
			t.Fatalf("read %d, %d; want %d, %d", s, u, v, uint64(v))
		}
	}
	if r.err != nil || len(r.b) != 0 {
		t.Fatalf("decoding the varints left %d bytes: %v", len(r.b), r.err)
	}
}

func TestStageWirePreservesProofPresenceAndOwnership(t *testing.T) {
	payload := []byte{0, 255, 128}
	v := PassValidation{Pass: stageCFG, Function: "f"}
	v.claim(relChecked, nil)
	v.claim(relRing, []byte{})
	v.claim(relValueGraph, payload)
	wire := encodeStageResult(prFunction(), &Report{Validation: []PassValidation{v}})
	_, rep, err := decodeStageResult(wire)
	if err != nil {
		t.Fatal(err)
	}
	clear(wire)
	proofs := rep.Validation[0].Proofs
	if proofs[0] != nil || proofs[1] == nil || len(proofs[1]) != 0 || !bytes.Equal(proofs[2], payload) {
		t.Fatalf("decoded proof payloads changed: %#v", proofs)
	}
}

func TestOptimizeContextDigestKeepsLegacyFormat(t *testing.T) {
	const callee = "z\t\"é"
	m := &Module{Target: X86_64, Functions: []Function{{Name: "dead"}, {Name: callee}, {
		Name: "main", Blocks: []Block{{Insts: []Inst{
			{Op: OpCall, Target: callee}, {Op: OpSpawn, Target: "missing"}, {Op: OpCall, Target: callee},
		}}},
	}}}
	env := &optimizeEnv{
		m: m, pure: map[string]bool{callee: true},
		classes: map[string]callClass{callee: callDeterministic},
		sums:    map[string]*modRef{callee: {modParams: map[int]bool{15: true, -3: true}, captures: map[int]bool{1: true}, reads: true}},
	}
	const opt = 3
	prefix := fmt.Sprintf("%s\nopt=%d\nlaws=%s\n", targetBlob(m.Target, m.CPU), opt, hash.Bytes(encodeLaws(m.Laws)))
	keys := newOptimizeKeys(m, map[string]int{"dead": 0, callee: 1, "main": 2}, opt)
	check := func() {
		t.Helper()
		last := len(m.Functions) - 1
		want := hash.Bytes(fmt.Appendf([]byte(prefix), "callee \"missing\" missing pure=false class=0 mod=none\n"+
			"callee %q %s pure=true class=1 mod=[-3 15] false [1] true false\n", callee, m.Functions[last-1].Hash()))
		if got := keys.contextDigest(&m.Functions[last], env); got != want {
			t.Fatalf("context digest %s, want %s", got, want)
		}
		if got := keys.contextDigest(&m.Functions[last-1], env); got != hash.Bytes([]byte(prefix)) {
			t.Fatalf("leaf context included a previous caller's callees: %s", got)
		}
	}
	check()
	m.Functions[1].Params = append(m.Functions[1].Params, ClassInt)
	m.Functions = append(m.Functions[:0], m.Functions[1:]...)
	keys.reindex(m)
	check()
}
