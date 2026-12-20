package compiler

import (
	"errors"
	"os/exec"
	"path/filepath"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// A linear parameter does not make its argument unique: QTT passes an
// unrestricted value to it, and the caller may read that value again. The
// callee then copies (the caller still reads 7 at a[0]); passed a fresh
// array it updates in place.
func TestSharedLinearArgumentKeepsItsValue(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		main string
		want int
	}{
		{"let a = array_new 4 7 in let b = setFirst a in array_get b 0 + array_get b 1 + array_get a 0", 99 + 7 + 7},
		{"let a = array_new 4 7 in let b = setFirst a in array_get a 0", 7},
		{"array_get (setFirst (array_new 4 7)) 0", 99},
	} {
		src := []byte("module t::probe where\n" +
			"  total fn setFirst (1 x : Array Int) : Array Int ! {alloc} = array_set x 0 99\n" +
			"  fn main : Int ! {alloc} = " + tc.main + "\n")
		out, rep, err := Compile(src, Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "kernel"})
		if err != nil {
			t.Fatalf("%s: %v (%v)", tc.main, err, rep.Diagnostics)
		}
		path := filepath.Join(t.TempDir(), "probe")
		writeExecutable(t, path, out)
		var exit *exec.ExitError
		code := 0
		if err := exec.Command(path).Run(); errors.As(err, &exit) {
			code = exit.ExitCode()
		} else if err != nil {
			t.Fatal(err)
		}
		if code != tc.want {
			t.Errorf("%s: exit %d, want %d", tc.main, code, tc.want)
		}
	}
}

// A linearly owned Vec, HashMap or string Builder is updated in place: the
// mid-end turns every array_set of the library's updating functions into
// an in-place store (array_set%inplace), so an update never copies the
// buffer; only growth (array_resize, array_new) allocates.
func TestStdlibContainersUpdateInPlace(t *testing.T) {
	t.Parallel()
	src := []byte(`module t::inplace where
  import std::vec as V
  import std::hashmap as H
  import std::string as S
  import std::char as C

  total fn fill (i : Int) (n : Int) (1 v : V::Vec Int) (1 m : H::HashMap Int Int) : Int ! {alloc}
    decreases n - i
    = if i ≥ n then i else fill (i + 1) n (V::set (V::push v i) 0 i) (H::remove 0 (H::insert i i m))

  fn main : Int = fill 0 100 V::empty H::empty + S::byteLength (S::showInt 42) + S::byteLength (C::toString 'é')
`)
	cfg, err := normalizeOptions(Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "kernel"})
	if err != nil {
		t.Fatal(err)
	}
	m, err := core.ElaborateModule(src, hash.Bytes(src), cfg.resolver(nil))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	out, _, err := core.Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	updates := map[string]bool{
		"std::vec::push": true, "std::vec::set": true, "std::hashmap::place": true, "std::hashmap::moveIn": true,
		"std::hashmap::shiftBack": true, "std::string::addByte": true, "std::char::toString": true,
	}
	for _, d := range out.Decls {
		if !updates[d.Name] {
			continue
		}
		delete(updates, d.Name)
		inPlace := 0
		walkTerm(d.Body, func(x *core.Term) {
			switch name, _, _ := core.ArrayCall(x); name {
			case "array_set", core.ArraySetUnchecked:
				t.Errorf("%s copies its array: %s", d.Name, x)
			case core.ArraySetInPlace, core.ArraySetInPlaceUnchecked:
				inPlace++
			}
		})
		if inPlace == 0 {
			t.Errorf("%s has no in-place update", d.Name)
		}
	}
	for name := range updates {
		t.Errorf("%s is not in the module", name)
	}
}
