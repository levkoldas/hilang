package solver

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// fakeSolver installs an executable answering as an SMT solver would.
func fakeSolver(t *testing.T, dir, name, answer string) {
	t.Helper()
	status, payload, _ := strings.Cut(answer, "\\n")
	script := "#!/bin/sh\nwhile read -r line; do [ \"$line\" = '(check-sat)' ] && break; done\n" +
		"printf '" + status + "\\n'\n" +
		"if read -r query; then\ncase \"$query\" in '(get-model)'|'(get-unsat-core)') printf '" + payload + "';; *) exit 2;; esac\nfi\n"
	if err := os.WriteFile(filepath.Join(dir, name), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
}

const script = "(set-option :produce-models true)\n(set-option :produce-unsat-cores true)\n(set-logic ALL)\n" +
	"(declare-fun n () Int)\n(declare-fun m () Int)\n" +
	"(assert (! (>= n 2) :named h0))\n(assert (! (>= m 3) :named h1))\n(assert (! (>= m 0) :named h2))\n" +
	"(assert (! (not (>= (+ n m) 5)) :named goal))\n(check-sat)\n"

// Decide reads the answer, the unsat core of an unsat script and the
// model of a sat one.
func TestDecideReadsCoreAndModel(t *testing.T) {
	dir := t.TempDir()
	fakeSolver(t, dir, "z3", `unsat\n(h0 h1 goal)\n`)
	fakeSolver(t, dir, "cvc5", `sat\n(\n(define-fun x () Int (- 1))\n)\n`)
	t.Setenv("PATH", dir)
	if Available("z3", "cvc5") != "z3" || Available("missing", "cvc5") != "cvc5" || Available("missing") != "" {
		t.Fatal("solvers on PATH not found")
	}
	a, err := Decide("z3", script, true)
	if err != nil || a.Status != "unsat" || !slices.Equal(a.Core, []string{"h0", "h1", "goal"}) {
		t.Fatalf("z3: %+v %v", a, err)
	}
	a, err = Decide("cvc5", script, true)
	if err != nil || a.Status != "sat" || !strings.Contains(a.Model, "(define-fun x () Int (- 1))") {
		t.Fatalf("cvc5: %+v %v", a, err)
	}
}

func TestDecideUnknownAndFailure(t *testing.T) {
	dir := t.TempDir()
	fakeSolver(t, dir, "z3", `unknown\n`)
	t.Setenv("PATH", dir)
	if a, err := Decide("z3", script, true); err != nil || a.Status != "unknown" || a.Core != nil {
		t.Fatalf("%+v %v", a, err)
	}
	if _, err := Decide("cvc5", script, true); err == nil {
		t.Fatal("a missing solver decided")
	}
}

func TestDecideRejectsInvalidResponses(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	for _, raw := range []string{`(error "ambiguous symbol")\nsat\n`, `unsat\n(error "invalid assertion")\n`, `unrecognized\n`, `sat\n`} {
		fakeSolver(t, dir, "z3", raw)
		if a, err := Decide("z3", script, true); err == nil {
			t.Fatalf("accepted %q as %+v", raw, a)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "z3"), []byte("#!/bin/sh\necho '(error \"ambiguous constant\")'\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := Decide("z3", script, false); err == nil || !strings.Contains(err.Error(), "ambiguous constant") {
		t.Fatalf("missing solver diagnostic: %v", err)
	}
}

func TestDecideWithInstalledSolver(t *testing.T) {
	name := Available("z3", "cvc5")
	if name == "" {
		t.Skip("no external SMT solver installed")
	}
	a, err := Decide(name, script, true)
	if err != nil {
		t.Fatal(err)
	}
	if a.Status != "unsat" || !slices.Contains(a.Core, "goal") {
		t.Fatalf("%+v: want unsat with the goal in its core", a)
	}
}
