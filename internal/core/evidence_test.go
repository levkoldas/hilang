package core

import (
	"errors"
	"os"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

func lowerFile(t *testing.T, path, entry string) ModuleData {
	t.Helper()
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	out, _, err := LowerEffects(md, entry)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func lowerSource(t *testing.T, src, entry string) (ModuleData, error) {
	t.Helper()
	m, err := Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	out, _, err := LowerEffects(md, entry)
	return out, err
}

func hasKind(t *Term, kind TermKind) bool {
	found := false
	walkTerms(t, func(x *Term) { found = found || x.Kind == kind })
	return found
}

// A tail-resumptive state handler resolved statically leaves plain code:
// no yield cell, continuation or prompt, and no handle or perform.
func TestTailResumptiveHandlerLowersToPlainCode(t *testing.T) {
	out := lowerFile(t, "../../testdata/effects_state.hi", "main")
	for _, d := range out.Decls {
		if strings.Contains(d.Name, "%") && !strings.HasPrefix(d.Name, "sum%") {
			t.Fatalf("generated %s %s", d.Kind, d.Name)
		}
		for _, p := range d.Params {
			if p.Name == ycParam {
				t.Fatalf("%s takes the yield cell", d.Name)
			}
		}
		if hasKind(d.Body, KHandle) || hasKind(d.Body, KPerform) || hasKind(d.Body, KResume) {
			t.Fatalf("%s keeps an effect node", d.Name)
		}
	}
}

// map called with a pure closure outside the handler and with an effectful
// one inside it is two specializations; the pure call needs no handler.
func TestHigherOrderFunctionIsSpecializedPerClosure(t *testing.T) {
	out := lowerFile(t, "../../testdata/effects_map.hi", "main")
	maps := 0
	for _, d := range out.Decls {
		if d.Name == "std::list::map" || strings.HasPrefix(d.Name, "std::list::map%") {
			maps++
		}
	}
	if maps != 2 {
		t.Fatalf("%d versions of map, want 2", maps)
	}
}

// Every handled operation the entry performs without a handler is an
// error naming it, even when a callee performs it.
func TestUnhandledOperationIsAnError(t *testing.T) {
	_, err := lowerSource(t, `module t where
  effect Ask { ask : Int -> Int }
  handler h : Ask where
    op ask x => resume k x
  total fn f (x : Int) : Int
    = perform ask(x)
  total fn main (n : Int) : Int
    = f n + (handle h with f n)
`, "main")
	var u *UnhandledError
	if err == nil || !errors.As(err, &u) || u.Op != "ask" || u.Effect != "Ask" {
		t.Fatalf("error %v", err)
	}
}

// Two effects may declare operations of the same name: a bare use is
// ambiguous, a qualified one names its effect.
func TestOperationNamesAreScopedByEffect(t *testing.T) {
	const decls = `module t where
  effect State { get : Int -> Int }
  effect Config { get : Int -> Int }
`
	_, err := Elaborate([]byte(decls+"  total fn f (n : Int) : Int\n    = perform get(n)\n"), hash.Bytes(nil))
	if err == nil || !strings.Contains(err.Error(), "operation get is ambiguous: Config.get, State.get") {
		t.Fatalf("bare get: %v", err)
	}
	m, err := Elaborate([]byte(decls+"  total fn f (n : Int) : Int\n    = perform State.get(n) + perform Config.get(n)\n"), hash.Bytes(nil))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := CheckAndDecode(m, nil); err != nil {
		t.Fatal(err)
	}
}

// A linear value passed twice as a handler's parameters is rejected.
func TestLinearHandlerArgumentUsedTwiceIsRejected(t *testing.T) {
	src := []byte(`module t where
  effect Ask { ask : Int -> Int }
  handler h (a : Array Int) (b : Array Int) : Ask where
    op ask x => resume k x
  total fn main (1 v : Array Int) : Int
    = handle h v v with perform ask(1)
`)
	m, err := Elaborate(src, hash.Bytes(src))
	if err == nil {
		_, err = CheckAndDecode(m, nil)
	}
	if err == nil || !strings.Contains(err.Error(), "linear variable v used more than once") {
		t.Fatalf("error %v", err)
	}
}

// The result of an operation or call that consumed a linear value holds
// it: a qubit returned by a gate cannot be cloned into two operands,
// while a scalar result (a measurement) stays unrestricted.
func TestLinearResultOfConsumingOperationIsLinear(t *testing.T) {
	const decls = `module t where
  data Qubit where
    MkQubit : Nat -> Qubit
  data Qubits where
    Both : (1 a : Qubit) -> (1 b : Qubit) -> Qubits
  effect Quantum { h : 1 Qubit -> Qubit; cnot : 1 Qubit -> 1 Qubit -> Qubits; mz : 1 Qubit -> Bool }
  total fn hh (1 q : Qubit) : Qubit = MkQubit 0
`
	check := func(body string) error {
		src := []byte(decls + body)
		m, err := Elaborate(src, hash.Bytes(src))
		if err == nil {
			_, err = CheckAndDecode(m, nil)
		}
		return err
	}
	for _, body := range []string{
		"  total fn f (1 a : Qubit) : Qubits ! {Quantum}\n    = let a1 = perform h(a) in perform cnot(a1, a1)\n",
		"  total fn f (1 a : Qubit) : Qubits ! {Quantum}\n    = let a1 = hh a in perform cnot(a1, a1)\n",
	} {
		if err := check(body); err == nil || !strings.Contains(err.Error(), "linear variable a1 used more than once") {
			t.Fatalf("%s: %v", body, err)
		}
	}
	if err := check("  total fn f (1 a : Qubit) : Bool ! {Quantum}\n    = let m = perform mz(a) in m && m\n"); err != nil {
		t.Fatalf("measured bit used twice: %v", err)
	}
}

// Admission re-checks handler clauses from the payload: a one-shot
// handler whose clause resumes twice is rejected even when the payload
// was produced without the elaborator.
func TestForgedOneShotHandlerResumingTwiceIsRejected(t *testing.T) {
	src := []byte(`module t where
  effect Choose { flip : Int -> Int }
  handler multishot pair : Choose where
    op flip x => (resume k 0) + (resume k 1)
  total fn main (n : Int) : Int
    = handle pair with perform flip(n)
`)
	m, err := Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := CheckAndDecode(m, nil); err != nil {
		t.Fatalf("the multishot handler is rejected: %v", err)
	}
	for i := range md.Decls {
		if md.Decls[i].Kind == "handler" {
			md.Decls[i].Modifiers = nil
		}
	}
	data := Encode(md)
	forged := ir.Module{IR: m.IR, Data: data, Hash: hash.Bytes(data)}
	if _, err := CheckAndDecode(forged, nil); err == nil || !strings.Contains(err.Error(), "resumes its one-shot continuation more than once") {
		t.Fatalf("error %v", err)
	}
}

// A parameterised effect is used at two instances, each with its own
// handler; the instances are distinct row labels.
func TestEffectInstancesAreDistinct(t *testing.T) {
	out := lowerFile(t, "../../testdata/effects_reader.hi", "main")
	for _, d := range out.Decls {
		if hasKind(d.Body, KPerform) || hasKind(d.Body, KHandle) {
			t.Fatalf("%s keeps an effect node", d.Name)
		}
	}
	src, err := os.ReadFile("../../testdata/effects_reader.hi")
	if err != nil {
		t.Fatal(err)
	}
	m, err := Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	labels := map[string]bool{}
	for _, d := range md.Decls {
		walkTerms(d.Body, func(x *Term) {
			if x.Kind == KPerform {
				labels[x.Name] = true
			}
		})
	}
	if !labels["Reader<Int>.ask"] || !labels["Reader<Bool>.ask"] {
		t.Fatalf("perform labels %v", labels)
	}
}
