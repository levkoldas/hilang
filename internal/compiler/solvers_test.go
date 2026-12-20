package compiler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fakeSolvers puts executables named like the SMT solvers on PATH; each
// prints its answer whatever the query.
func fakeSolvers(t *testing.T, answers map[string]string) {
	t.Helper()
	dir := t.TempDir()
	for name, answer := range answers {
		script := "#!/bin/sh\nwhile read -r line; do [ \"$line\" = '(check-sat)' ] && break; done\nprintf '" + answer + "'\nwhile read -r _; do :; done\n"
		writeExecutable(t, filepath.Join(dir, name), []byte(script))
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
}

func compileRefine(t *testing.T, choice string) (Report, error) {
	t.Helper()
	src, err := os.ReadFile("../../testdata/refine.hi")
	if err != nil {
		t.Fatal(err)
	}
	_, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "asm", Solver: choice})
	return rep, err
}

func TestSolverConfirmsEveryObligation(t *testing.T) {
	fakeSolvers(t, map[string]string{"z3": `unsat\n`, "cvc5": `unsat\n`})
	rep, err := compileRefine(t, "both")
	if err != nil {
		t.Fatal(err)
	}
	if rep.Obligations == 0 {
		t.Fatal("expected at least one refinement obligation")
	}
	found := false
	for _, diag := range rep.Diagnostics {
		if strings.Contains(diag, "per-obligation solver decisions") && strings.Contains(diag, `"value":"z3+cvc5"`) &&
			strings.Contains(diag, `"checked","value":"1"`) && strings.Contains(diag, `"unsat","value":"1"`) {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing per-obligation solver summary: %v", rep.Diagnostics)
	}
}

func TestSolverCounterexampleIsAHardError(t *testing.T) {
	fakeSolvers(t, map[string]string{"z3": `unsat\n`, "cvc5": `sat\n((define-fun n () Int 1))\n`})
	_, err := compileRefine(t, "both")
	if err == nil || !strings.Contains(err.Error(), "cvc5 refutes obligation") || !strings.Contains(err.Error(), "(define-fun n () Int 1)") {
		t.Fatalf("expected cvc5's counterexample as an error, got %v", err)
	}
	fakeSolvers(t, map[string]string{"z3": `sat\n((define-fun n () Int 2))\n`})
	if _, err := compileRefine(t, "z3"); err == nil || !strings.Contains(err.Error(), "z3 refutes obligation") {
		t.Fatalf("expected z3's counterexample as an error, got %v", err)
	}
}

func TestSolverChoiceRunsOnlyTheSelectedSolver(t *testing.T) {
	fakeSolvers(t, map[string]string{"z3": `unsat\n`, "cvc5": `sat\n()\n`})
	if _, err := compileRefine(t, "z3"); err != nil {
		t.Fatalf("--solver=z3 ran cvc5: %v", err)
	}
	if _, err := compileRefine(t, "cvc5"); err == nil {
		t.Fatal("--solver=cvc5 did not run cvc5")
	}
}
