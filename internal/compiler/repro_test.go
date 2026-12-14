package compiler_test

import (
	"os"
	"runtime"
	"testing"

	"hilang/internal/compiler"
	"hilang/internal/verify"
)

func TestCompilationIsByteIdenticalAcrossParallelism(t *testing.T) {
	compileAt := func(src []byte, procs int) []byte {
		old := runtime.GOMAXPROCS(procs)
		defer runtime.GOMAXPROCS(old)
		out, _, err := compiler.Compile(src, compiler.Options{
			Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3",
			Opt: 2, OptSet: true,
		})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	for _, name := range []string{"factorial.hi", "runtime_handler.hi"} {
		src, err := os.ReadFile("../../testdata/" + name)
		if err != nil {
			t.Fatal(err)
		}
		one := compileAt(src, 1)
		four := compileAt(src, 4)
		result := verify.ByteIdentical(one, four)
		if !result.OK {
			t.Fatalf("%s: %s (%s vs %s)", name, result.Message, result.Expected.String(), result.Actual.String())
		}
	}
}
