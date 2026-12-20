package compiler_test

import (
	"bytes"
	"errors"
	"os"
	"reflect"
	"testing"

	"hilang/internal/compiler"
)

// A program's backends share its front end and each optimization level's
// mid end; every backend must still produce exactly what a whole
// compilation with the same options produces, in any order.
func TestBackendOfFrontendMatchesCompile(t *testing.T) {
	src, err := os.ReadFile("../../testdata/factorial.hi")
	if err != nil {
		t.Fatal(err)
	}
	base := compiler.Options{Target: "x86_64-unknown-linux-gnu", TargetCPU: "x86-64", Emit: "elf", Solver: "kernel", SourcePath: "factorial.hi"}
	with := func(edit func(*compiler.Options)) compiler.Options {
		o := base
		edit(&o)
		return o
	}
	variants := []compiler.Options{
		with(func(o *compiler.Options) { o.Opt, o.OptSet = 4, true }),
		with(func(o *compiler.Options) { o.Opt, o.OptSet = 0, true }),
		with(func(o *compiler.Options) { o.Opt, o.OptSet, o.DisableStages = 4, true, []string{"aegraph"} }),
		with(func(o *compiler.Options) { o.Opt, o.OptSet, o.Emit = 2, true, "asm" }),
		with(func(o *compiler.Options) { o.Target, o.TargetCPU = "wasm32-wasi", "" }),
		with(func(o *compiler.Options) { o.Emit = "check" }),
		with(func(o *compiler.Options) { o.Opt, o.OptSet = 0, true }),
	}
	prog, _, err := compiler.Frontend(src, variants[0])
	if err != nil {
		t.Fatal(err)
	}
	for i, o := range variants {
		want, wantRep, wantErr := compiler.Compile(src, o)
		got, gotRep, gotErr := prog.Backend(o)
		if (wantErr == nil) != (gotErr == nil) || wantErr != nil && wantErr.Error() != gotErr.Error() {
			t.Fatalf("variant %d: error %v, whole compilation %v", i, gotErr, wantErr)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("variant %d: the backend's artifact differs from the whole compilation's", i)
		}
		if !reflect.DeepEqual(gotRep, wantRep) {
			t.Fatalf("variant %d: report %+v, whole compilation %+v", i, gotRep, wantRep)
		}
	}
	other := base
	other.Solver = "z3"
	if _, _, err := prog.Backend(other); !errors.Is(err, compiler.ErrOtherFrontEnd) {
		t.Fatalf("a backend under another solver: %v, want ErrOtherFrontEnd", err)
	}
}
