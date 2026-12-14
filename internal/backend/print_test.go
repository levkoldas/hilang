package backend

import (
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"hilang/internal/hash"
)

func checkRoundTrip(t *testing.T, fn *Function) {
	t.Helper()
	text := fn.String()
	back, err := ParseFunction(text)
	if err != nil {
		t.Fatalf("%v\n%s", err, text)
	}
	if got := back.String(); got != text {
		t.Fatalf("round trip differs:\n%s\nreparsed:\n%s", text, got)
	}
	if back.Hash() != fn.Hash() {
		t.Fatalf("hash differs for %s", fn.Name)
	}
}

func TestPrintParseRoundTrip(t *testing.T) {
	for seed := 1; seed <= 50; seed++ {
		t.Run(fmt.Sprint(seed), func(t *testing.T) {
			t.Parallel()
			g := &programGen{r: rand.New(rand.NewPCG(uint64(seed), 99))}
			md := g.module()
			m, err := Build(md, X86_64, 0, nil)
			if err != nil {
				t.Skipf("build: %v", err)
			}
			for i := range m.Functions {
				checkRoundTrip(t, &m.Functions[i])
			}
			var rep Report
			if err := Optimize(m, 3, &rep, testEngine(t)); err != nil {
				t.Fatal(err)
			}
			for i := range m.Functions {
				checkRoundTrip(t, &m.Functions[i])
			}
		})
	}
}

func TestPrintParseWireEdgeCases(t *testing.T) {
	c := uint64(7)
	fn := &Function{Name: "h\"x", Params: []Class{ClassInt, ClassFloat}, Result: ClassFloat, Facts: Facts{
		Pure: true, Effects: []string{"io", "exn"}, EvidenceSlots: map[string]int{"io": 1, "exn": 0},
		Constant: &c, ColdPaths: []int{1}, Secret: []int{0}, NoAlloc: true, SizeBudget: 64,
	}, Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpCall, Dst: regValue(1), Target: "g", Args: []Value{regValue(0), immediate(^uint64(4))}},
			{Op: OpSelect, Cmp: CondLt, Dst: regValue(2), A: regValue(1), B: immediate(3), C: regValue(0), D: Value{Kind: StackSlot, ID: 8}},
		}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(2), Then: "a b", Else: "c"}},
		{Label: "a b", Cold: true, Hot: true, Term: Term{Kind: TermBranch, Then: "c"}},
		{Label: "c", Insts: []Inst{
			{Op: OpPhi, Dst: regValue(3), Phi: []PhiArg{{Pred: "entry", Value: regValue(1)}, {Pred: "a b", Value: immediate(1)}}},
			{Op: OpRegionEnter, Dst: regValue(4)},
			{Op: OpRegionExit, A: regValue(4)},
		}, Term: Term{Kind: TermExit, Value: regValue(3)}},
	}}
	const want = `func "h\"x" (int, float) -> float
facts pure=true open=false effects=["io","exn"] slots={"exn":0,"io":1} const=7 cold=[1] secret=[0] flowsecret=[] noalloc=true size=64
block "entry":
  call v1 _ _ _ _ @"g" (v0 #-5)
  select.lt v2 v1 #3 v0 [sp+8]
  if.nz v2 _ "a b" "c"
block "a b" cold hot:
  br "c"
block "c":
  phi v3 _ _ _ _ ["entry": v1, "a b": #1]
  region.enter v4 _ _ _ _
  region.exit _ v4 _ _ _
  exit v3
`
	if got := fn.String(); got != want {
		t.Fatalf("canonical MIR text changed:\n%s\nwant:\n%s", got, want)
	}
	if got := fn.Hash(); got != hash.Bytes([]byte(want)) {
		t.Fatalf("digest of canonical MIR text changed: %s", got)
	}
	checkRoundTrip(t, fn)
	if _, err := ParseFunction("func \"f\" () -> int\nfacts pure=false\n"); err == nil {
		t.Fatal("truncated facts parsed")
	}
}

func TestParseQuotedNamesAndLineNumbers(t *testing.T) {
	text := (&Function{Name: "base", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn}}}}).String()
	for _, tc := range []struct{ literal, name string }{
		{`"plain"`, "plain"},
		{`'世'`, "世"},
		{"`raw\rname`", "rawname"},
		{`"quote\"and\xff"`, "quote\"and\xff"},
	} {
		fn, err := ParseFunction(strings.Replace(text, `"base"`, tc.literal, 1))
		if err != nil {
			t.Fatalf("%s: %v", tc.literal, err)
		}
		if fn.Name != tc.name {
			t.Errorf("%s: name = %q, want %q", tc.literal, fn.Name, tc.name)
		}
	}
	for _, tc := range []struct{ input, want string }{
		{`func "base" () -> int` + "\n", "backend: parse: line 1: missing facts"},
		{strings.Replace(text, `"base"`, `"\xzz"`, 1), "backend: parse: line 1: expected quoted string at column 6"},
		{text + "\n", `backend: parse: line 5: unexpected line ""`},
	} {
		if _, err := ParseFunction(tc.input); err == nil || err.Error() != tc.want {
			t.Errorf("got %v, want %q", err, tc.want)
		}
	}
}

func TestParseMIRRowsStayIndependentWhenAppended(t *testing.T) {
	fn := &Function{Name: "f", Blocks: []Block{
		{Label: "a", Term: Term{Kind: TermBranch, Then: "b"}},
		{Label: "b", Term: Term{Kind: TermBranch, Then: "c"}},
		{Label: "c", Term: Term{Kind: TermBranch, Then: "d"}},
		{Label: "d", Term: Term{Kind: TermReturn, Value: immediate(0)}},
	}}
	for i := range 3 {
		fn.Blocks[i].Insts = []Inst{
			{Op: OpCall, Dst: regValue(i), Target: "g", Args: []Value{immediate(uint64(i))}},
			{Op: OpPhi, Dst: regValue(4 + i), Phi: []PhiArg{{Pred: "a", Value: immediate(uint64(i))}}},
		}
	}
	fn.Blocks[2].Insts = append(fn.Blocks[2].Insts, Inst{Op: OpPhi, Dst: regValue(7), Phi: []PhiArg{}})
	parsed, err := ParseFunction(fn.String())
	if err != nil {
		t.Fatal(err)
	}
	b, c := &parsed.Blocks[1], &parsed.Blocks[2]
	b.Insts = append(b.Insts, Inst{Op: OpMov, A: immediate(99)})
	b.Insts[0].Args = append(b.Insts[0].Args, immediate(99))
	b.Insts[1].Phi = append(b.Insts[1].Phi, PhiArg{Pred: "b", Value: immediate(99)})
	if c.Insts[0].Op != OpCall || c.Insts[0].Args[0] != immediate(2) ||
		c.Insts[1].Phi[0] != (PhiArg{Pred: "a", Value: immediate(2)}) {
		t.Fatalf("appending to block b overwrote block c: %+v", c.Insts)
	}
	if c.Insts[2].Phi == nil || parsed.Blocks[3].Insts != nil {
		t.Fatal("lost the distinction between an empty phi list and no instruction rows")
	}
}

func TestParseMIRSignedOperandsAndDiagnostics(t *testing.T) {
	text := (&Function{Name: "f", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn}}}}).String()
	for _, tc := range []struct {
		token string
		want  Value
	}{
		{"v-3", regValue(-3)},
		{"#-120", immediate(^uint64(119))},
		{"#-9223372036854775808", immediate(1 << 63)},
		{"#+42", immediate(42)},
		{"#00000000000000001", immediate(1)},
		{"[sp+-48]", Value{Kind: StackSlot, ID: -48}},
	} {
		fn, err := ParseFunction(strings.Replace(text, "ret _", "ret "+tc.token, 1))
		if err != nil || fn.Blocks[0].Term.Value != tc.want {
			t.Fatalf("ret %s: got %v, %v; want %v", tc.token, fn, err, tc.want)
		}
	}
	for _, tc := range []struct{ token, want string }{
		{"v12x", `backend: parse: line 4: bad integer "12x"`},
		{"#9223372036854775808", `backend: parse: line 4: bad immediate "9223372036854775808"`},
	} {
		_, err := ParseFunction(strings.Replace(text, "ret _", "ret "+tc.token, 1))
		if err == nil || err.Error() != tc.want {
			t.Fatalf("ret %s: got %v; want %s", tc.token, err, tc.want)
		}
	}
}
