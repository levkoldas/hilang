package core

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"math/rand/v2"
	"reflect"
	"strconv"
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
	}, {
		Kind: FormForall, Var: "%0", Left: &LinExpr{}, Right: &LinExpr{Const: -1, Coeff: map[string]int64{"n": 1}},
		Args: []*Formula{{Kind: FormAtom, Comp: CompLe, Left: &LinExpr{Coeff: map[string]int64{"%0": 1}}, Right: &LinExpr{Coeff: map[string]int64{"n": 1}}}},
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
	// Pins the canonical encoding. Revised for formula records carrying
	// their quantifier variable ("var", choices.md C8) and for a nil
	// binding encoded as null (it was an empty map, which decoded to a
	// non-nil binding and so did not round-trip). Includes nil binding and
	// formula entries, signed coefficients, a quantifier, and a nested
	// proof byte string.
	const wireDigest = "44a8bd3b67aed144ea2df5723a76f2736477d784caa23b6d35bef2d23663a572"
	if got := fmt.Sprintf("%x", sha256.Sum256(Encode(md))); got != wireDigest {
		t.Fatalf("CORE payload digest %s, want %s", got, wireDigest)
	}
	const certAddress = "186bfe70fe82fe6e418812d064e0cf192907c93573aa8f16f6b08d84aaaec7fe"
	if got := cert.Hash().String(); got != certAddress {
		t.Fatalf("certificate address %s, want %s", got, certAddress)
	}
}

// wireGen generates CORE trees in the decoder's canonical form: empty
// slices are nil, coefficient maps are non-nil.
type wireGen struct {
	r     *rand.Rand
	depth int
}

func (g *wireGen) text() string {
	return [...]string{"", "x", "Nat.succ", "∀ i < n", "%0", "a long name with spaces"}[g.r.IntN(6)]
}

func (g *wireGen) texts() []string {
	var out []string
	for range g.r.IntN(3) {
		out = append(out, g.text())
	}
	return out
}

func (g *wireGen) hash() hash.Hash {
	if g.r.IntN(2) == 0 {
		return hash.Hash{}
	}
	return hash.Bytes([]byte(g.text()))
}

func (g *wireGen) span() ir.Span {
	if g.r.IntN(3) != 0 {
		return ir.Span{}
	}
	return ir.Span{File: g.hash(), Lo: g.r.Uint32N(1 << 30), Hi: g.r.Uint32()}
}

func (g *wireGen) uint() uint64 {
	switch g.r.IntN(3) {
	case 0:
		return 0
	case 1:
		return g.r.Uint64N(30)
	}
	return g.r.Uint64()
}

func (g *wireGen) deeper() bool { return g.depth < 3 && g.r.IntN(3) == 0 }

func (g *wireGen) term() *Term {
	if !g.deeper() {
		return nil
	}
	return g.termOf(TermKind(g.r.IntN(int(KMult) + 1)))
}

func (g *wireGen) termOf(kind TermKind) *Term {
	g.depth++
	defer func() { g.depth-- }()
	t := &Term{
		ID: ir.NodeID(g.uint()), Span: g.span(), Kind: kind, Name: g.text(), Text: g.text(),
		Value: g.uint(), Mult: ir.Mult(g.r.IntN(3)), Universe: g.r.Uint32N(4),
		Type: g.term(), Effect: g.row(), Grade: *g.grade(), Formula: g.formula(),
		Pattern: g.pattern(), Proof: g.proof(),
	}
	for range g.r.IntN(3) {
		t.Args = append(t.Args, g.term())
	}
	t.Binds = g.bindings()
	for range g.r.IntN(2) {
		t.Cases = append(t.Cases, &Case{Pattern: g.pattern(), Body: g.term(), Span: g.span()})
	}
	return t
}

func (g *wireGen) bindings() []*Binding {
	var out []*Binding
	for range g.r.IntN(3) {
		if g.r.IntN(5) == 0 {
			out = append(out, nil)
			continue
		}
		out = append(out, &Binding{Name: g.text(), Mult: ir.Mult(g.r.IntN(3)), Type: g.term(),
			Implicit: g.r.IntN(2) == 0, Instance: g.r.IntN(2) == 0, Span: g.span()})
	}
	return out
}

func (g *wireGen) row() Row {
	return Row{Labels: g.texts(), Tail: g.text(), Closed: g.r.IntN(2) == 0}
}

func (g *wireGen) grade() *Grade {
	gr := &Grade{Op: ir.GradeOp(g.r.IntN(int(ir.GVar) + 1)), Value: g.uint(), Name: g.text(), Text: g.text()}
	if g.deeper() {
		g.depth++
		for range g.r.IntN(3) {
			gr.Args = append(gr.Args, g.grade())
		}
		g.depth--
	}
	return gr
}

func (g *wireGen) pattern() *Pattern {
	if !g.deeper() {
		return nil
	}
	g.depth++
	defer func() { g.depth-- }()
	p := &Pattern{Kind: PatternKind(g.r.IntN(int(PatInr) + 1)), Name: g.text(), Lit: g.text(), Implicit: g.r.IntN(3), Span: g.span()}
	for range g.r.IntN(3) {
		p.Args = append(p.Args, g.pattern())
	}
	return p
}

func (g *wireGen) linExpr() *LinExpr {
	if g.r.IntN(4) == 0 {
		return nil
	}
	l := &LinExpr{Const: int64(g.uint()), Coeff: map[string]int64{}}
	// More than eight keys exercises the encoder's spilled key sort.
	n := g.r.IntN(3)
	if g.r.IntN(8) == 0 {
		n = 12
	}
	for i := range n {
		l.Coeff[g.text()+strconv.Itoa(i)] = int64(g.uint())
	}
	if g.deeper() {
		g.depth++
		for range g.r.IntN(2) {
			l.Terms = append(l.Terms, g.term())
		}
		g.depth--
	}
	return l
}

func (g *wireGen) formula() *Formula {
	if !g.deeper() {
		return nil
	}
	return g.formulaOf(LogicOp(g.r.IntN(int(FormExists) + 1)))
}

func (g *wireGen) formulaOf(kind LogicOp) *Formula {
	g.depth++
	defer func() { g.depth-- }()
	f := &Formula{Kind: kind, Comp: CompOp(g.r.IntN(int(CompGt) + 1)), Left: g.linExpr(), Right: g.linExpr(),
		Var: g.text(), Text: g.text(), Span: g.span()}
	for range g.r.IntN(3) {
		f.Args = append(f.Args, g.formula())
	}
	return f
}

func (g *wireGen) certificate() *Certificate {
	if g.r.IntN(2) == 0 {
		return nil
	}
	c := &Certificate{Version: g.uint(), Source: g.hash(), Goal: g.hash(), Solver: g.text(), Checker: g.text(), EnvDigest: g.hash()}
	if n := g.r.IntN(4); n > 0 {
		c.Proof = make([]byte, n)
		for i := range c.Proof {
			c.Proof[i] = byte(g.r.IntN(256))
		}
	}
	return c
}

func (g *wireGen) proof() *Proof {
	if !g.deeper() {
		return nil
	}
	return g.proofOf(ProofKind(g.r.IntN(int(PDecrease) + 1)))
}

func (g *wireGen) proofOf(kind ProofKind) *Proof {
	g.depth++
	defer func() { g.depth-- }()
	p := &Proof{Kind: kind, Goal: g.text(), Formula: g.text(), Tactic: g.text(), Cert: g.certificate(), Span: g.span()}
	for range g.r.IntN(3) {
		p.Args = append(p.Args, g.proof())
	}
	return p
}

func (g *wireGen) decl(body *Term) Decl {
	d := Decl{
		Kind: g.text(), Name: g.text(), Modifiers: g.texts(), Params: g.bindings(), Result: g.term(),
		Effect: g.row(), Grade: *g.grade(), Body: body, Proof: g.proof(), Attributes: g.texts(),
		Metric: g.term(), DecreaseProof: g.proof(), ProofBudget: g.uint(), Solver: g.text(), Span: g.span(),
	}
	for range g.r.IntN(2) {
		d.Contracts = append(d.Contracts, &Contract{Kind: g.text(), Text: g.text(), Formula: g.formula(), Term: g.term(), Values: g.texts(), Span: g.span()})
		if g.r.IntN(2) == 0 {
			d.Contracts[len(d.Contracts)-1].Grade = g.grade()
		}
	}
	for range g.r.IntN(2) {
		d.Ops = append(d.Ops, &Op{Name: g.text(), Type: g.term(), Span: g.span()})
		d.Ctors = append(d.Ctors, &Ctor{Name: g.text(), Type: g.term(), Span: g.span()})
		d.Fields = append(d.Fields, &Field{Name: g.text(), Type: g.term(), Span: g.span()})
	}
	for range g.r.IntN(2) {
		c := &Clause{Name: g.text(), Body: g.term(), Span: g.span()}
		for range g.r.IntN(3) {
			c.Patterns = append(c.Patterns, g.pattern())
		}
		d.Clauses = append(d.Clauses, c)
	}
	if g.r.IntN(3) == 0 {
		d.LawLHS, d.LawRHS = g.termOf(KApp), g.termOf(KVar)
	}
	return d
}

// module covers every term kind, connective and proof kind at least once
// (each at the root of a declaration body, contract or proof).
func (g *wireGen) module() ModuleData {
	md := ModuleData{Version: g.uint(), Module: g.text(), Source: g.hash(), ProofsErased: g.uint()}
	for range g.r.IntN(3) {
		md.Spans = append(md.Spans, g.span())
	}
	for k := range KMult + 1 {
		md.Decls = append(md.Decls, g.decl(g.termOf(k)))
	}
	for k := range FormExists + 1 {
		md.Obligations = append(md.Obligations, Obligation{ID: g.uint(), Kind: g.text(), Goal: g.text(), Assumptions: g.texts(),
			Formula: g.formulaOf(k), Span: g.span(), CertHash: g.hash(), Discharged: g.r.IntN(2) == 0, Solver: g.text()})
	}
	for k := range PDecrease + 1 {
		md.Decls[int(k)%len(md.Decls)].Proof = g.proofOf(k)
	}
	for range g.r.IntN(3) {
		if c := g.certificate(); c != nil {
			md.Certificates = append(md.Certificates, *c)
		}
	}
	for range g.r.IntN(3) {
		md.Diagnostics = append(md.Diagnostics, Diagnostic{Code: g.text(), Span: g.span(), Message: g.text()})
	}
	return md
}

// The CORE encoding is canonical over every node kind: encoding is
// deterministic, decoding inverts it exactly, and re-encoding a decoded
// tree reproduces the payload byte for byte.
func TestWireRoundTripAllNodeKinds(t *testing.T) {
	g := &wireGen{r: rand.New(rand.NewPCG(1, 2))}
	for i := range 16 {
		md := g.module()
		data := Encode(md)
		if again := Encode(md); !bytes.Equal(again, data) {
			t.Fatalf("module %d: encoding is not deterministic", i)
		}
		got, err := DecodeData(data)
		if err != nil {
			t.Fatalf("module %d: %v", i, err)
		}
		if diff := wireDiff("module", reflect.ValueOf(got), reflect.ValueOf(md)); diff != "" {
			t.Fatalf("module %d: decode(encode(x)) differs from x at %s", i, diff)
		}
		if again := Encode(got); !bytes.Equal(again, data) {
			t.Fatalf("module %d: re-encoding a decoded module changed its bytes", i)
		}
	}
}

// wireDiff is the path of the first difference between a and b, or "".
func wireDiff(path string, a, b reflect.Value) string {
	switch a.Kind() {
	case reflect.Pointer:
		if a.IsNil() || b.IsNil() {
			if a.IsNil() != b.IsNil() {
				return fmt.Sprintf("%s: nil %v vs %v", path, a.IsNil(), b.IsNil())
			}
			return ""
		}
		return wireDiff(path, a.Elem(), b.Elem())
	case reflect.Struct:
		for i := range a.NumField() {
			if d := wireDiff(path+"."+a.Type().Field(i).Name, a.Field(i), b.Field(i)); d != "" {
				return d
			}
		}
		return ""
	case reflect.Slice:
		if a.IsNil() != b.IsNil() || a.Len() != b.Len() {
			return fmt.Sprintf("%s: len %d (nil %v) vs %d (nil %v)", path, a.Len(), a.IsNil(), b.Len(), b.IsNil())
		}
		for i := range a.Len() {
			if d := wireDiff(fmt.Sprintf("%s[%d]", path, i), a.Index(i), b.Index(i)); d != "" {
				return d
			}
		}
		return ""
	}
	if !reflect.DeepEqual(a.Interface(), b.Interface()) {
		return fmt.Sprintf("%s: %v vs %v", path, a.Interface(), b.Interface())
	}
	return ""
}

// A Decoder decodes only the declarations whose encoding changed: moved,
// kept and duplicated declarations share the last program's trees, and
// every decode equals a fresh one, whatever happens to earlier payloads.
func TestDecoderSharesUnchangedDeclarations(t *testing.T) {
	g := &wireGen{r: rand.New(rand.NewPCG(3, 4))}
	var md ModuleData
	md.Version, md.Module = 1, "incremental"
	for k := range 8 {
		md.Decls = append(md.Decls, g.decl(g.termOf(TermKind(k))))
		md.Decls[k].Name = "d" + strconv.Itoa(k)
	}
	var d Decoder
	first := Encode(md)
	prev, err := d.Decode(first)
	if err != nil {
		t.Fatal(err)
	}
	// Change d1, drop d3, insert a new declaration first, swap d6 and d7,
	// and repeat d0 at the end.
	next := md
	next.Decls = nil
	next.Decls = append(next.Decls, g.decl(g.termOf(KLam)))
	changed := md.Decls[1]
	changed.Body = g.termOf(KIf)
	next.Decls = append(next.Decls, md.Decls[0], changed, md.Decls[2], md.Decls[4], md.Decls[5], md.Decls[7], md.Decls[6], md.Decls[0])
	shared := map[int]int{1: 0, 3: 2, 4: 4, 5: 5, 6: 7, 7: 6, 8: 0} // position in next → position in md
	data := Encode(next)
	want, err := DecodeData(data)
	if err != nil {
		t.Fatal(err)
	}
	got, err := d.Decode(data)
	if err != nil {
		t.Fatal(err)
	}
	if diff := wireDiff("module", reflect.ValueOf(*got), reflect.ValueOf(want)); diff != "" {
		t.Fatalf("incremental decode differs from a fresh one at %s", diff)
	}
	for i := range got.Decls {
		k, ok := shared[i]
		if reuse := ok && got.Decls[i].Body == prev.Decls[k].Body; reuse != ok {
			t.Errorf("declaration %d (%s): shared %v, want %v", i, got.Decls[i].Name, !ok, ok)
		}
	}
	// The decoder owns what it compares against: renaming d4 in the
	// payload it saw, then decoding the renamed program, decodes d4 again.
	at := bytes.Index(data, []byte("\x62d4"))
	if at < 0 {
		t.Fatal("no name d4 in the payload")
	}
	data[at+1] = 'e'
	again := bytes.Clone(data)
	want, err = DecodeData(again)
	if err != nil {
		t.Fatal(err)
	}
	if got, err = d.Decode(again); err != nil {
		t.Fatal(err)
	}
	if diff := wireDiff("module", reflect.ValueOf(*got), reflect.ValueOf(want)); diff != "" {
		t.Fatalf("decode after the payloads changed differs from a fresh one at %s", diff)
	}
	// A changed declaration that is not valid CBOR is rejected, and the
	// decoder still decodes the program it last accepted.
	bad := bytes.Clone(again)
	if _, err := d.Decode(bad[:len(bad)-1]); err == nil {
		t.Fatal("accepted a truncated declaration")
	}
	if got, err = d.Decode(again); err != nil || !MatchesEncoding(*got, again) {
		t.Fatalf("decoder lost its program after a rejected payload: %v", err)
	}
}
