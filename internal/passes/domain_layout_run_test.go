package passes_test

import (
	"os"
	"strings"
	"testing"

	"hilang/internal/compiler"
)

// The layout and I/O rewrites change how systems13.hi runs, never what it
// computes or writes: the program with its attributes removed exits with
// the same status and writes the same bytes.
func TestLayoutRewritesPreserveRuns(t *testing.T) {
	src, err := os.ReadFile("../../testdata/systems13.hi")
	if err != nil {
		t.Fatal(err)
	}
	plain := string(src)
	for _, a := range []string{"  @[layout(soa)]\n", "  @[hot_fields(vx, x)]\n", "  @[layout(tagged)]\n"} {
		if !strings.Contains(plain, a) {
			t.Fatalf("systems13.hi has no %q", a)
		}
		plain = strings.Replace(plain, a, "", 1)
	}
	opts := compiler.Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"}
	rewritten, rep, err := compiler.Interpret(src, opts, nil, 1<<26, nil)
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	original, rep, err := compiler.Interpret([]byte(plain), opts, nil, 1<<26, nil)
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	if rewritten.Trapped || rewritten.Exit != original.Exit || string(rewritten.Stdout) != string(original.Stdout) || rewritten.Exit != 63 || string(rewritten.Stdout) != "hello, world\n" {
		t.Fatalf("rewritten run %+v, original %+v", rewritten, original)
	}
}
