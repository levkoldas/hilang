package solver

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"hilang/internal/bv"
)

func TestScriptTranslatesGoalAndHypotheses(t *testing.T) {
	script, err := Script("fact(-1 + n)*n ≥ 1", []string{"n ≥ 0", "n ≠ 0", "fact(-1 + n) ≥ 1", "(x$1 = 0 ∨ x$1 > 2) ⇒ ¬(y ≤ 3)"})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"(set-logic ALL)",
		"(declare-fun n () Int)",
		"(declare-fun |x$1| () Int)",
		"(declare-fun fact (Int) Int)",
		"(assert (>= n 0))",
		"(assert (not (= n 0)))",
		"(assert (>= (fact (+ (- 1) n)) 1))",
		"(assert (=> (or (= |x$1| 0) (> |x$1| 2)) (not (<= y 3))))",
		"(assert (not (>= (* (fact (+ (- 1) n)) n) 1)))",
		"(check-sat)",
	} {
		if !strings.Contains(script, want) {
			t.Fatalf("missing %q in\n%s", want, script)
		}
	}
}

func TestScriptRejectsOutsideTheLogic(t *testing.T) {
	for _, goal := range []string{"x ≥", "f(x) ≥ f(x, y)", "x ∈ s"} {
		if _, err := Script(goal, nil); err == nil {
			t.Fatalf("translated %q", goal)
		}
	}
}

// fakeSolver installs an executable answering as an SMT solver would.
func fakeSolver(t *testing.T, dir, name, answer string) {
	t.Helper()
	script := "#!/bin/sh\nwhile read -r _; do :; done\nprintf '" + answer + "'\n"
	if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
}

func TestCheckReadsTheSolverAnswer(t *testing.T) {
	dir := t.TempDir()
	fakeSolver(t, dir, "z3", `unsat\n`)
	fakeSolver(t, dir, "cvc5", `sat\n(\n(define-fun x () Int (- 1))\n)\n`)
	t.Setenv("PATH", dir)
	if Available("z3", "cvc5") != "z3" || Available("missing", "cvc5") != "cvc5" {
		t.Fatal("solvers on PATH not found")
	}
	script, err := Script("x ≥ 0", nil)
	if err != nil {
		t.Fatal(err)
	}
	r, err := Check("z3", script)
	if err != nil || r.Status != "unsat" || r.Solver != "z3" {
		t.Fatalf("z3: %+v %v", r, err)
	}
	r, err = Check("cvc5", script)
	if err != nil || r.Status != "sat" {
		t.Fatalf("cvc5: %+v %v", r, err)
	}
	model, err := Model("cvc5", script)
	if err != nil || !strings.Contains(model, "(define-fun x () Int (- 1))") {
		t.Fatalf("model %q, %v", model, err)
	}
}

func TestCheckWithInstalledSolver(t *testing.T) {
	name := Available("z3", "cvc5")
	if name == "" {
		t.Skip("no external SMT solver installed")
	}
	script, err := Script("n + m ≥ 5", []string{"n ≥ 2", "m ≥ 3"})
	if err != nil {
		t.Fatal(err)
	}
	result, err := Check(name, script)
	if err != nil {
		t.Fatal(err)
	}
	if result.Status != "unsat" {
		t.Fatalf("status = %s, want unsat (%s)", result.Status, result.Raw)
	}
}

func TestProveBitVector(t *testing.T) {
	x := bv.Var(0)
	if !ProveBitVector(bv.Bin("mul", x, bv.Const(8)), bv.Shift("shl", x, 3), 250_000) {
		t.Fatal("failed to prove x*8 == x<<3")
	}
	if ProveBitVector(bv.Bin("mul", x, bv.Const(8)), bv.Shift("shl", x, 2), 250_000) {
		t.Fatal("incorrectly proved x*8 == x<<2")
	}
}
