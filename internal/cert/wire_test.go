package cert

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"hilang/internal/cbor"
	"hilang/internal/hash"
	"hilang/internal/query"
)

func TestCertificateWireMatchesGenericEncoding(t *testing.T) {
	for _, n := range []int{0, 23, 24, 255, 256, 1 << 16} {
		c := Certificate{
			Version: uint64(n) << 32, Source: hash.Hash{1}, Goal: hash.Hash{2}, EnvDigest: hash.Hash{3},
			Solver: strings.Repeat("x", n), Checker: "check", Proof: bytes.Repeat([]byte{0x81}, n),
		}
		want := cbor.Encode(c)
		var wire cbor.Encoder
		c.AppendCBOR(&wire)
		if len(wire) != c.CBORSize() || !bytes.Equal(wire, want) || c.Hash() != hash.Bytes(want) {
			t.Fatalf("certificate encoding differs with %d-byte fields", n)
		}
	}
}

func TestReflCertHashMatchesGenericEncoding(t *testing.T) {
	r := ReflCert{
		Version: 1, Function: hash.Hash{1}, Pass: "pipeline", BeforeIR: hash.Hash{2}, AfterIR: hash.Hash{3},
		Precondition: hash.Hash{4},
	}
	for _, n := range []int{0, 1, 24} {
		r.Claims, r.SolverCertificates = nil, nil
		for i := range n {
			r.Claims = append(r.Claims, Claim{
				Relation: strings.Repeat("r", i+1), Before: hash.Hash{6}, After: hash.Hash{7},
				Solver: hash.Hash{8}, Proof: hash.Hash{9},
			})
			r.SolverCertificates = append(r.SolverCertificates, hash.Hash{byte(i)})
		}
		if got, want := r.Hash(), hash.From(r); got != want {
			t.Fatalf("ReflCert hash with %d claims = %s, want %s", n, got, want)
		}
	}
}

func TestReflCertSealValidatesClaims(t *testing.T) {
	payload := []byte("add 2 3 5")
	load := func(address hash.Hash) ([]byte, bool) {
		return payload, address == hash.Bytes(payload)
	}
	for _, n := range []int{1, 2, 24} {
		r := ReflCert{Version: 1, Pass: "pipeline"}
		for range n {
			r.Claims = append(r.Claims, Claim{Relation: "fold", Proof: hash.Bytes(payload)})
		}
		digest, err := r.Seal(load, nil)
		if err != nil {
			t.Fatal(err)
		}
		if digest != hash.From(r) {
			t.Fatalf("sealing %d claims: address %s is not the certificate's", n, digest)
		}
		if err := r.Verify(load, nil); err != nil {
			t.Fatalf("sealed certificate didn't independently verify: %v", err)
		}
		bad := []byte("add 2 3 6")
		r.Claims[0].Proof = hash.Bytes(bad)
		digest, err = r.Seal(func(hash.Hash) ([]byte, bool) { return bad, true }, nil)
		if err == nil || !strings.Contains(err.Error(), "does not evaluate") || digest != (hash.Hash{}) {
			t.Fatalf("sealed a false claim: %s, %v", digest, err)
		}
	}
}

// A relation that is not a proof is rejected, and a check may not change
// its function.
func TestReflCertRejectsClaimsThatAreNotProofs(t *testing.T) {
	none := func(hash.Hash) ([]byte, bool) { return nil, false }
	for _, relation := range []string{"lowered", "preserves", "made-up"} {
		r := ReflCert{Version: 1, Pass: "p", Claims: []Claim{{Relation: relation, Before: hash.Hash{1}, After: hash.Hash{2}}}}
		if err := r.Verify(none, nil); !errors.Is(err, ErrNotProof) {
			t.Fatalf("%s claim accepted: %v", relation, err)
		}
	}
	unchanged := ReflCert{Version: 1, Pass: "p", Claims: []Claim{{Relation: RelChecked, Before: hash.Hash{1}, After: hash.Hash{1}}}}
	if err := unchanged.Verify(none, nil); err != nil {
		t.Fatalf("a check that changed nothing was rejected: %v", err)
	}
	changed := ReflCert{Version: 1, Pass: "p", Claims: []Claim{{Relation: RelChecked, Before: hash.Hash{1}, After: hash.Hash{2}}}}
	if err := changed.Verify(none, nil); err == nil {
		t.Fatal("a check that changed its function was accepted")
	}
}

func TestReflCertSealStoredRequiresCachedProofInThisStore(t *testing.T) {
	open := func() *query.Store {
		t.Helper()
		s, err := query.NewStore("")
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	store := open()
	h, err := store.Put([]byte("add 31 11 42"))
	if err != nil {
		t.Fatal(err)
	}
	r := ReflCert{Version: 1, Pass: "pipeline", Claims: []Claim{{Relation: "fold", Proof: h}}}
	digest, err := r.SealStored(store, nil)
	if err != nil || digest != hash.From(r) {
		t.Fatalf("sealing stored proof: digest %s, error %v", digest, err)
	}
	if err := r.Verify(store.Get, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := r.SealStored(open(), nil); err == nil || !strings.Contains(err.Error(), "missing") {
		t.Fatalf("accepted cached proof from a different store: %v", err)
	}
	if err := r.Verify(func(hash.Hash) ([]byte, bool) { return []byte("add 31 11 41"), true }, nil); err == nil ||
		!strings.Contains(err.Error(), "missing") {
		t.Fatalf("cache hit bypassed digest validation for a loader: %v", err)
	}
}
