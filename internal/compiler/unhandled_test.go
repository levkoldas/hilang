package compiler

import (
	"os"
	"strings"
	"testing"
)

// An entry performing a user effect no handler handles is rejected before
// native code generation, naming the operation and its effect. agent.hi
// has no main: its entry is its own first function of one parameter the
// entry ABI admits (refund: helper takes a String), never a function the
// prelude or an import brings in.
func TestNativeEntryRejectsUnhandledEffect(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/agent.hi")
	if err != nil {
		t.Fatal(err)
	}
	_, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err == nil {
		t.Fatal("agent.hi compiled to native code")
	}
	if !strings.HasPrefix(err.Error(), "E.UNHANDLED: ") || !strings.Contains(err.Error(), "entry refund performs propose of effect Agent") {
		t.Fatalf("error %v (%v)", err, rep.Diagnostics)
	}
}

// A declared operation has no built-in meaning: one named like the
// built-in throw still needs a handler, even in a constant entry, and the
// operation a callee performs counts.
func TestDeclaredOperationNeedsAHandler(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::unhandled where
  effect Exn { throw : Int -> Int }

  total fn boom (n : Int) : Int
    = perform throw(n) + 1

  total fn main : Int
    = boom 9
`)
	_, _, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err == nil || !strings.HasPrefix(err.Error(), "E.UNHANDLED: ") || !strings.Contains(err.Error(), "performs throw of effect Exn") {
		t.Fatalf("error %v", err)
	}
}

// A clause resuming its linear continuation twice is rejected unless the
// handler is multishot.
func TestOneShotContinuationResumedTwiceIsRejected(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::oneshot where
  effect Choose { flip : Int -> Int }

  handler pair : Choose where
    op flip x => (resume k 0) + (resume k 1)

  total fn main (n : Int) : Int
    = handle pair with perform flip(n)
`)
	_, _, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err == nil || !strings.Contains(err.Error(), "resumes its linear continuation more than once") {
		t.Fatalf("error %v", err)
	}
}

// A continuation that holds a linear value is one-shot: a multishot
// handler could use the value twice.
func TestMultishotContinuationCapturingLinearValueIsRejected(t *testing.T) {
	t.Parallel()
	src := []byte(`module example::linear where
  effect Choose { flip : Int -> Int }

  handler multishot pair : Choose where
    op flip x => (resume k 0) + (resume k 1)

  total fn pick (1 a : Array Int) : Int
    = let b = perform flip(0) in array_get a 0 + b

  total fn main (n : Int) : Int
    = handle pair with pick (array_new 1 0)
`)
	_, _, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"})
	if err == nil || !strings.Contains(err.Error(), "captures the linear value a") {
		t.Fatalf("error %v", err)
	}
}
