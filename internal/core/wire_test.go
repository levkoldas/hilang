package core

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"testing"

	"hilang/internal/cbor"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

func TestWireRoundTripPreservesTermIDs(t *testing.T) {
	md := ModuleData{
		Module: "wire_test",
		Decls: []Decl{{
			Kind: "fn",
			Name: "main",
			Body: &Term{
				ID: 1, Kind: KPrim, Name: "+",
				Args: []*Term{
					{ID: 7, Kind: KPerform, Name: "get"},
					{ID: 9, Kind: KPerform, Name: "get"},
				},
			},
		}},
	}
	decoded, err := DecodeData(Encode(md))
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded.Decls) != 1 || decoded.Decls[0].Body == nil {
		t.Fatal("declaration body was lost")
	}
	body := decoded.Decls[0].Body
	if body.ID != 1 || len(body.Args) != 2 {
		t.Fatalf("unexpected root term: %+v", body)
	}
	if body.Args[0].ID != 7 || body.Args[1].ID != 9 {
		t.Fatalf("perform IDs were not preserved: %d, %d", body.Args[0].ID, body.Args[1].ID)
	}
}

func TestEraseProofsPreservesNonErasedFields(t *testing.T) {
	span := ir.Span{Lo: 7, Hi: 11}
	md := ModuleData{Version: 1, ProofsErased: 2, Decls: []Decl{{
		Proof: &Proof{}, DecreaseProof: &Proof{},
		Body: &Term{
			Proof: &Proof{}, Type: &Term{Kind: KProof},
			Formula: &Formula{Text: "keep"},
			Args:    []*Term{{Kind: KProof, ID: 4, Span: span}},
			Binds:   []*Binding{{Name: "binder", Type: &Term{Kind: KAssume, ID: 5}}},
			Cases:   []*Case{{Pattern: &Pattern{Name: "pattern"}, Body: &Term{Kind: KProof, ID: 6}}},
		},
	}}}
	data := Encode(md)
	decoded, err := DecodeData(data)
	if err != nil {
		t.Fatal(err)
	}
	out, erased := EraseProofs(decoded)
	if !MatchesEncoding(decoded, data) {
		t.Fatal("erasure changed its decoded input")
	}
	d := &md.Decls[0]
	md.ProofsErased = 7
	d.Proof, d.DecreaseProof, d.Body.Proof = nil, nil, nil
	d.Body.Args[0] = &Term{Kind: KUnit, ID: 4, Span: span, Type: unitType()}
	d.Body.Binds[0].Type = &Term{Kind: KUnit, ID: 5, Type: unitType()}
	d.Body.Cases[0].Body = &Term{Kind: KUnit, ID: 6, Type: unitType()}
	if erased != 5 || string(Encode(out)) != string(Encode(md)) {
		t.Fatalf("unexpected erasure output: count=%d", erased)
	}
}

func TestDecoderHandlesUnknownFieldsAndProgramChanges(t *testing.T) {
	wire := func(name string) map[string]any {
		return map[string]any{"decls": []any{map[string]any{"kind": "fn", "name": name}}}
	}
	var d Decoder
	a := wire("first")
	a["artifacts"] = map[string]any{"coverage": []any{"checked", true}}
	b := wire("first")
	b["marker"] = map[string]any{"name": "another-pass"}
	for _, input := range []map[string]any{a, b, wire("second")} {
		data := cbor.Encode(input)
		want, err := DecodeData(data)
		if err != nil {
			t.Fatal(err)
		}
		got, err := d.Decode(data)
		if err != nil {
			t.Fatal(err)
		}
		if len(got.Decls) != 1 || got.Decls[0].Name != want.Decls[0].Name {
			t.Fatalf("decoded declarations %+v, want %s", got.Decls, want.Decls[0].Name)
		}
	}
	// Unknown fields are ignored semantically, but an invalid nested CBOR
	// key must still reject a module whose program fields hit the cache.
	bad := wire("second")
	bad["artifacts"] = map[uint64]string{1: "not a text key"}
	if _, err := d.Decode(cbor.Encode(bad)); err == nil {
		t.Fatal("accepted an invalid key in an ignored field")
	}
}

func TestDecoderValidatesUnknownFieldsAfterCachedProgram(t *testing.T) {
	first := cbor.Encode(map[string]any{
		"module":    "cached",
		"artifacts": map[string][]uint64{"coverage": {2, 3, 5, 8}},
		"marker":    "first",
	})
	var d Decoder
	if _, err := d.Decode(first); err != nil {
		t.Fatal(err)
	}
	// The second document begins with the same validated pairs, but the
	// duplicate artifact at the end contains a non-string map key.
	bad := cbor.Encoder(append([]byte{0xa4}, first[1:]...))
	bad.Text("artifacts")
	bad.Map(1)
	bad.Uint(0)
	bad.Null()
	if _, err := d.Decode(bad); err == nil || err.Error() != "core: non-string CBOR map key" {
		t.Fatalf("a changed unknown field escaped validation: %v", err)
	}
}

func TestCheckAndDecodeValidatesCachedPayload(t *testing.T) {
	src := []byte("module sample::admit where\n  total fn main : Int = 5\n")
	m, err := Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	var cache Decoder
	md, err := CheckAndDecode(m, &cache)
	if err != nil || string(Encode(md)) != string(m.Data) {
		t.Fatalf("admission changed the elaborated program: %v", err)
	}

	stale := m
	stale.Hash[0] ^= 1
	if _, err := CheckAndDecode(stale, &cache); err == nil || err.Error() != "core: module hash does not match its payload" {
		t.Fatalf("cached program admitted with a stale digest: %v", err)
	}

	md.Version++
	next := Encode(md)
	if _, err := cache.Decode(next); err != nil {
		t.Fatalf("unsupported version should still decode: %v", err)
	}
	if _, err := CheckAndDecode(ir.Module{IR: ir.CORE, Data: next, Hash: hash.Bytes(next)}, &cache); err == nil || err.Error() != "core: unsupported module version 2" {
		t.Fatalf("decoded but unchecked program bypassed the kernel: %v", err)
	}
}

func TestDecoderPreservesDuplicateAndUnknownFieldBehavior(t *testing.T) {
	md, err := DecodeData([]byte("\xa2\x67version\xf5\x78\x07version\x02"))
	if err != nil || md.Version != 2 {
		t.Fatalf("last version should win even with a different key encoding: %d, %v", md.Version, err)
	}
	// Unknown fields are ignored semantically, not skipped without validation.
	if _, err := DecodeData([]byte("\xa2\x67version\xf5\x61x\xa1\x00\xf6")); err == nil || err.Error() != "core: non-string CBOR map key" {
		t.Fatalf("expected nested wire error before version type error, got %v", err)
	}
}

func TestDecoderDistinguishesTruncatedMapKeyLengthAndBody(t *testing.T) {
	var d Decoder
	if _, err := d.Decode([]byte{0xa0}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ suffix, want string }{
		{"\x77short", "core: truncated CBOR item"},
		{"\x78", "core: truncated CBOR count"},
		{"\x78\x18short", "core: truncated CBOR item"},
	} {
		// A map containing only an unknown field has the same program as
		// the empty map, but its nested wire data must still be valid.
		e := cbor.Encoder{0xa1}
		e.Text("artifacts")
		data := append(e, 0xa1)
		data = append(data, tc.suffix...)
		if _, err := DecodeData(data); err == nil || err.Error() != tc.want {
			t.Errorf("DecodeData(%q): got %v, want %q", tc.suffix, err, tc.want)
		}
		if _, err := d.Decode(data); err == nil || err.Error() != tc.want {
			t.Errorf("cached Decode(%q): got %v, want %q", tc.suffix, err, tc.want)
		}
	}
}

func TestTermFieldsKeepDuplicateAndErrorPrecedence(t *testing.T) {
	const prefix = "\xa1\x65decls\x81\xa1\x64body"
	md, err := DecodeData([]byte(prefix + "\xa4\x64name\xf5\x62id\xf5\x78\x02id\x05\x64name\x61x"))
	if err != nil {
		t.Fatal(err)
	}
	if body := md.Decls[0].Body; body.ID != 5 || body.Name != "x" {
		t.Fatalf("last duplicate did not win: %+v", body)
	}
	if _, err := DecodeData([]byte(prefix + "\xa2\x64name\xf5\x62id\xf4")); err == nil || err.Error() != "core: id is not an unsigned integer" {
		t.Fatalf("expected id error before name despite wire order, got %v", err)
	}
}

func TestDecodeDataPreservesArrayPrefixOnError(t *testing.T) {
	data := cbor.Encode(map[string]any{"spans": []any{map[string]uint64{"lo": 3, "hi": 4}, true}})
	md, err := DecodeData(data)
	if err == nil || err.Error() != "core: span is not a map" {
		t.Fatalf("expected a span type error, got %v", err)
	}
	if len(md.Spans) != 1 || md.Spans[0].Lo != 3 || md.Spans[0].Hi != 4 {
		t.Fatalf("unexpected decoded prefix: %+v", md.Spans)
	}
}

func TestEncodedModulesOwnTheirBytes(t *testing.T) {
	for _, n := range []int{64, 1 << 20} {
		md := ModuleData{Version: 1, Certificates: []Certificate{{Proof: make([]byte, n)}}}
		first := Encode(md)
		want := bytes.Clone(first)
		md.Certificates[0].Proof[0] = 1
		for range 4 {
			changed, ok := EncodeChanged(md, first)
			if !ok || bytes.Equal(changed, want) {
				t.Fatal("encoding did not reflect a changed proof")
			}
			clear(changed)
		}
		if !bytes.Equal(first, want) {
			t.Fatalf("re-encoding overwrote a previous payload with a %d-byte proof", n)
		}
	}
}

func TestSpanDecodesWideAndNoncanonicalFields(t *testing.T) {
	file := hash.Bytes([]byte("source"))
	want := ir.Span{File: file, Lo: 1<<24 + 5, Hi: 1<<32 - 1}
	canonical := Encode(ModuleData{Spans: []ir.Span{want}})

	// Use a duplicate short key with a longer text header and an offset
	// that must be truncated to uint32, as in the general schema decoder.
	noncanonical := cbor.Encoder("\xa1\x65spans\x81\xa4\x62lo\xf5\x62hi")
	noncanonical.Uint(uint64(want.Hi))
	noncanonical = append(noncanonical, "\x78\x02lo"...)
	noncanonical.Uint(1<<32 + uint64(want.Lo))
	noncanonical.Text("file")
	noncanonical.ByteString(file[:])
	for _, data := range [][]byte{canonical, noncanonical} {
		md, err := DecodeData(data)
		if err != nil || len(md.Spans) != 1 || md.Spans[0] != want {
			t.Fatalf("span decode = %+v, %v; want %+v", md.Spans, err, want)
		}
	}
}

func TestDecoderOwnsDecodedTermsStringsAndProofBytes(t *testing.T) {
	body := &Term{Kind: KApp, Name: "first term"}
	for i := range 24 {
		body.Args = append(body.Args, &Term{Kind: KLit, ID: ir.NodeID(i + 1)})
	}
	data := Encode(ModuleData{Module: "owned", Decls: []Decl{{Body: body}}, Certificates: []Certificate{{Proof: []byte{1, 2, 3}}}})
	first, err := DecodeData(data)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := DecodeData(data[:len(data)-1]); err == nil {
		t.Fatal("accepted a truncated module between two successful decodes")
	}
	body.Name = "second term"
	other := Encode(ModuleData{Module: "second", Decls: []Decl{{Body: body}}, Certificates: []Certificate{{Proof: []byte{4, 5}}}})
	second, err := DecodeData(other)
	if err != nil {
		t.Fatal(err)
	}
	clear(data)
	clear(other)
	if first.Module != "owned" || string(first.Certificates[0].Proof) != "\x01\x02\x03" {
		t.Fatalf("the first decode changed after reuse: %+v", first)
	}
	firstBody, secondBody := first.Decls[0].Body, second.Decls[0].Body
	if firstBody.Name != "first term" || len(firstBody.Args) != 24 || firstBody.Args[23].ID != 24 {
		t.Fatalf("first decoded terms changed after reusing the reader: %+v", firstBody)
	}
	firstBody.Args[23].ID = 0
	if secondBody.Name != "second term" || len(secondBody.Args) != 24 || secondBody.Args[23].ID != 24 {
		t.Fatalf("decoded terms alias another decode: %+v", secondBody)
	}
	first.Certificates[0].Proof[0] = 9
	if second.Module != "second" || string(second.Certificates[0].Proof) != "\x04\x05" {
		t.Fatalf("decoded values alias the input or another decode: %+v", second)
	}
}

func TestCOREWireCompatibility(t *testing.T) {
	cert := Certificate{Version: 1, Solver: "omega", Proof: []byte{0, 1, 255}, Checker: "kernel"}
	form := &Formula{Kind: FormAnd, Args: []*Formula{nil, {
		Kind: FormAtom, Comp: CompGe,
		Left:  &LinExpr{Const: -1 << 32, Coeff: map[string]int64{"a": -2, "b": 1 << 40, "long": -30}},
		Right: &LinExpr{Const: 1 << 40},
	}}}
	md := ModuleData{
		Version: 1, Module: "wire::edge", ProofsErased: 256,
		Decls: []Decl{{
			Kind: "fn", Name: "entry",
			Params:    []*Binding{nil, {Name: "x", Implicit: true, Instance: true, Mult: ir.Linear}},
			Contracts: []*Contract{{Kind: "requires", Text: "x", Formula: form, Values: []string{"v"}}},
			Proof:     &Proof{Kind: PSMT, Goal: "claim", Cert: &cert},
		}},
		Certificates: []Certificate{cert},
		Obligations:  []Obligation{{ID: 1, Kind: "requires", Formula: form, Discharged: true, Assumptions: []string{"x"}, CertHash: cert.Hash()}},
		Diagnostics:  []Diagnostic{{Code: "WARN", Message: "wire"}},
	}
	// Captured from the original map encoder: includes nil binding and
	// formula entries, signed coefficients, and a nested proof byte string.
	const wireDigest = "a7a52a43647739216bf1ae4a22e4e2b2515454b46bc357fffc7ef86d147312c5"
	if got := fmt.Sprintf("%x", sha256.Sum256(Encode(md))); got != wireDigest {
		t.Fatalf("CORE payload digest %s, want %s", got, wireDigest)
	}
	const certAddress = "186bfe70fe82fe6e418812d064e0cf192907c93573aa8f16f6b08d84aaaec7fe"
	if got := cert.Hash().String(); got != certAddress {
		t.Fatalf("certificate address %s, want %s", got, certAddress)
	}
}
