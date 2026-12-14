package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
)

func TestEffectFuseDoesNotCrossFuseDistinctEffects(t *testing.T) {
	src := `module example::multistate where
  @[state]
  effect StateA { get : Int; put : Int -> Unit }
  @[state]
  effect StateB { get : Int; put : Int -> Unit }
  effect Other { get : Int; put : Int -> Unit }

  total fn separate : Int ! {StateA, StateB} =
    let u1 = perform StateA.put(10) in
    let u2 = perform StateB.put(20) in
    let a = perform StateA.get() in
    let b = perform StateB.get() in
    a + b

  total fn nonState : Int ! {StateA, Other} =
    let u1 = perform StateA.put(7) in
    let u2 = perform Other.put(9) in
    perform Other.get()
`
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	sep := declNamed(out, "separate").Body.String()
	// Both puts MUST survive: StateB.put does not overwrite StateA.put.
	if !strings.Contains(sep, "StateA.put") || !strings.Contains(sep, "StateB.put") {
		t.Fatalf("effect-fuse dropped a distinct state effect's put:\n%s", sep)
	}
	// StateA.get() -> 10 and StateB.get() -> 20 may fuse within their own effects,
	// never cross-fusing StateA's 10 into StateB.get().
	non := declNamed(out, "nonState").Body.String()
	if !strings.Contains(non, "Other.put") || !strings.Contains(non, "Other.get") {
		t.Fatalf("effect-fuse touched non-@[state] effect Other:\n%s", non)
	}
	_ = rep
}

func TestBCEAndLifetimePlaceProduceArrayGetLastUnchecked(t *testing.T) {
	src := `module example::lastunchecked where
  total fn readFresh : Int ! {alloc} =
    let1 a = array_new 4 10 in
    array_get a 2
`
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	if rep.BoundsChecksEliminated == 0 || rep.ArraysReleased == 0 {
		t.Fatalf("expected both BCE and lifetime-place, got %+v", rep)
	}
	body := declNamed(out, "readFresh").Body.String()
	if !strings.Contains(body, ArrayGetLastUnchecked) {
		t.Fatalf("expected %s in readFresh, got:\n%s", ArrayGetLastUnchecked, body)
	}
}

func TestContractSpecializeIncludesArithChecks(t *testing.T) {
	src := `module example::arithspec where
  total fn safeDiv (x : Int) (d : Int) : Int
    requires d ≥ 1
    = x / d

  total fn caller (x : Int) : Int =
    safeDiv x 4
`
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, rep, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Specialized == 0 {
		t.Fatalf("expected contract-specialize to specialize safeDiv on ArithChecksEliminated, got %+v", rep)
	}
	if declNamed(out, "safeDiv%spec") == nil {
		t.Fatalf("missing %s clone", "safeDiv%spec")
	}
}

func TestCountUsesBranchAndShadowAware(t *testing.T) {
	// Mutually exclusive branches each use `a` once -> max dynamic use is 1.
	a := &Term{Kind: KVar, Name: "a"}
	cond := &Term{Kind: KVar, Name: "c"}
	ifTerm := &Term{Kind: KIf, Args: []*Term{cond, a, a}}
	uses := map[string]int{}
	countUses(ifTerm, uses)
	if uses["a"] != 1 {
		t.Fatalf("expected branch max use 1 for a, got %d", uses["a"])
	}
	// Shadowed binding does not count as use of outer variable.
	letTerm := &Term{
		Kind:  KLet,
		Binds: []*Binding{{Name: "a"}},
		Args:  []*Term{{Kind: KLit, Name: "int", Text: "1"}, a},
	}
	uses = map[string]int{}
	countUses(letTerm, uses)
	if uses["a"] != 0 {
		t.Fatalf("expected shadowed use count 0 for outer a, got %d", uses["a"])
	}
}
