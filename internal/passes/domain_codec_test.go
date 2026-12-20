package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/pass"
)

func TestCodecAndPersistentPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/columns.hi")
	arts := runDomainPasses(t, m, "codec-law-check", "roundtrip-verify", "compressed-op-verify", "codec-select",
		"predicate-pushdown-lower", "compressed-store-lower", "simd-unpack-schedule", "compressed-layout-grade",
		"measure-index-check", "finger-tree-invariant-check", "structural-sharing-verify", "persistent-vector-lower",
		"ghost-ownership-check", "durable-linearizability-check", "path-copy-grade", "transient-batch-verify")
	// The module's own codec and the library's three have their round trip.
	laws := arts.get("codec-law-check")
	for _, inst := range []string{"negatedCodec", "std::codec::plainCodec", "std::codec::deltaCodec", "std::codec::rleCodec"} {
		if laws.get(inst).get("round-trip") == nil {
			t.Fatalf("no round-trip law recorded for %s: %+v", inst, laws.fields)
		}
	}
	// Prices are long runs, timestamps small steps.
	sel := arts.get("codec-select").items
	if len(sel) != 2 || sel[0].get("codec").text != "rle" || sel[1].get("codec").text != "delta" {
		t.Fatalf("codec choices %+v %+v", sel[0], sel[1])
	}
	if n, _ := arts.get("predicate-pushdown-lower").get("rewritten").uintValue(); n != 1 {
		t.Fatalf("pushdown rewrote %d calls", n)
	}
	measures := arts.get("measure-index-check")
	if measures.get("std::persistent::sizeMeasured").get("associativity") == nil {
		t.Fatalf("measure laws %+v", measures.fields)
	}
}

// codec-select, then the pushdowns: main's queries run on the encodings,
// and the kernel re-admits every step.
func TestCodecLoweringRewritesQueries(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/columns.hi")
	for _, name := range []string{"codec-select", "predicate-pushdown-lower", "compressed-store-lower"} {
		res := runPass(t, &pass.Context{}, name, m)
		if res.Status != pass.Transformed {
			t.Fatalf("%s: %s (%s)", name, res.Status, res.Reason)
		}
		m = res.Module
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	calls := map[string]bool{}
	for _, d := range md.Decls {
		if d.Name == "main" || d.Name == "prices" || d.Name == "stamps" {
			walkTerm(d.Body, func(t *core.Term) {
				if t.Kind == core.KVar {
					calls[t.Name] = true
				}
			})
		}
	}
	for _, want := range []string{"std::codec::storeRle", "std::codec::storeDelta", "std::codec::columnCountBelow", "std::codec::columnSum"} {
		if !calls[want] {
			t.Fatalf("rewritten module does not call %s: %v", want, calls)
		}
	}
	if calls["std::codec::values"] {
		t.Fatal("a query still decompresses its column")
	}
}

func walkTerm(t *core.Term, fn func(*core.Term)) {
	if t == nil {
		return
	}
	fn(t)
	for _, a := range t.Args {
		walkTerm(a, fn)
	}
	for _, c := range t.Cases {
		walkTerm(c.Body, fn)
	}
}

func TestCodecAndPersistentRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/codec_unlawful.hi", "codec-law-check", "domain-codec", "instance reversedCodec…")
	rejectedAt(t, "../../testdata/reject/codec_lossy.hi", "roundtrip-verify", "domain-codec", "instance clampedCodec…")
	rejectedAt(t, "../../testdata/reject/persist_rawnode.hi", "finger-tree-invariant-check", "domain-persist", "Bin 0 1 { size := 7 } (Leaf 0 10) (Leaf 1 20)")
	rejectedAt(t, "../../testdata/reject/persist_durable.hi", "durable-linearizability-check", "domain-persist", "perform complete(1)")
	rejectedAt(t, "../../testdata/reject/persist_snapshot.hi", "transient-batch-verify", "domain-persist", `perform snapshot("mid")`)
	rejectedAt(t, "../../testdata/reject/persist_ghost.hi", "ghost-ownership-check", "domain-persist", `perform mutate("counter", "t2")`)
}
