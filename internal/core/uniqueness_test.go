package core

import (
	"strings"
	"testing"
)

// The unsoundness this guards against: QTT passes an unrestricted value
// to a linear parameter, so `1 x` does not mean no one else holds x. A
// caller that keeps a and passes it to setFirst must still read the old
// element, so it calls the clone setFirst%shared, which copies; a caller
// passing a fresh array lets setFirst update in place.
func TestSharedArgumentIsNotUpdatedInPlace(t *testing.T) {
	const setFirst = "  total fn setFirst (1 x : Array Int) : Array Int ! {alloc} = array_set x 0 99\n"
	cases := []struct {
		main    string
		inPlace bool
		open    bool // setFirst is used as a value: it is not cloned
	}{
		{"  fn main : Int ! {alloc} = let a = array_new 4 7 in let b = setFirst a in array_get b 1 + array_get a 0\n", false, false},
		{"  fn main : Int ! {alloc} = array_get (setFirst (array_new 4 7)) 1\n", true, false},
		{"  fn main : Int ! {alloc} = let 1 a = array_new 4 7 in array_get (setFirst a) 1\n", true, false},
		// A function value's callers are not known.
		{"  fn apply (f : (1 x : Array Int) -> Array Int ! {alloc}) (a : Array Int) : Array Int ! {alloc} = f a\n" +
			"  fn main : Int ! {alloc} = array_get (apply setFirst (array_new 4 7)) 1\n", false, true},
	}
	for _, tc := range cases {
		md := checkedModule(t, "module t::u where\n"+setFirst+tc.main)
		out, _, err := Midend(md)
		if err != nil {
			t.Fatal(err)
		}
		body := declNamed(out, calledVersion("setFirst", tc.inPlace || tc.open)).Body
		if got := callsBuiltin(body, ArraySetInPlace); got != tc.inPlace {
			t.Errorf("%s: setFirst in place = %t, want %t: %s", tc.main, got, tc.inPlace, body)
		}
		if err := checkUniquenessOf(out); err != nil {
			t.Errorf("%s: the kernel rejects the mid-end's in-place forms: %v", tc.main, err)
		}
	}
}

// A linear pattern variable of an owned field is unique only when the
// matched value is: a shared vector's buffer is copied (by the clone its
// caller calls), a unique one's is updated in place.
func TestOwnedFieldOfSharedValueIsCopied(t *testing.T) {
	const lib = `module t::v where
  data Box where
    MkBox : (1 buf : Array Int) -> Box
  total fn poke (1 b : Box) : Box ! {alloc}
    = match b with
      | MkBox buf => MkBox (array_set buf 0 1)
  total fn first (b : Box) : Int
    = match b with
      | MkBox buf => array_get buf 0
`
	for _, tc := range []struct {
		main    string
		inPlace bool
	}{
		{"  fn main : Int ! {alloc} = let b = MkBox (array_new 2 0) in first (poke b) + first b\n", false},
		{"  fn main : Int ! {alloc} = first (poke (MkBox (array_new 2 0)))\n", true},
		// A cell is unique only when its owned fields are.
		{"  fn main : Int ! {alloc} = let a = array_new 2 0 in first (poke (MkBox a)) + array_get a 0\n", false},
	} {
		md := checkedModule(t, lib+tc.main)
		out, _, err := Midend(md)
		if err != nil {
			t.Fatal(err)
		}
		body := declNamed(out, calledVersion("poke", tc.inPlace)).Body
		if got := callsBuiltin(body, ArraySetInPlace); got != tc.inPlace {
			t.Errorf("%s: poke in place = %t, want %t: %s", tc.main, got, tc.inPlace, body)
		}
		if err := checkUniquenessOf(out); err != nil {
			t.Errorf("%s: %v", tc.main, err)
		}
	}
}

// The kernel re-checks every in-place form: one acting on a value that
// another binding still holds is rejected, whoever produced the module.
func TestKernelRejectsInPlaceUpdateOfSharedValue(t *testing.T) {
	md := checkedModule(t, `module t::k where
  total fn setFirst (1 x : Array Int) : Array Int ! {alloc} = array_set x 0 99
  fn main : Int ! {alloc} = let a = array_new 4 7 in let b = setFirst a in array_get b 1 + array_get a 0
`)
	d := declNamed(md, "setFirst")
	forged := *d.Body
	forged.Args = append([]*Term{{Kind: KVar, Name: ArraySetInPlace, Type: d.Body.Args[0].Type}}, d.Body.Args[1:]...)
	d.Body = &forged
	err := checkModule(md)
	if err == nil || !strings.Contains(err.Error(), "not unique") {
		t.Fatalf("in-place update of a shared array admitted: %v", err)
	}
}

// The allocation grade counts an update of a linear parameter as free
// only when every call passes a unique value: a shared caller makes it a
// copy of unknown length.
func TestAllocationGradeCountsCopyOfSharedLinearParameter(t *testing.T) {
	const setFirst = "  total fn setFirst (1 x : Array Int) : Array Int ! {alloc}\n    allocation ≤ 0\n    = array_set x 0 99\n"
	if _, err := elaborateAndCheck("module t::g where\n" + setFirst +
		"  fn main : Int ! {alloc} = array_get (setFirst (array_new 4 7)) 1\n"); err != nil {
		t.Fatalf("unique callers only: %v", err)
	}
	_, err := elaborateAndCheck("module t::g where\n" + setFirst +
		"  fn main : Int ! {alloc} = let a = array_new 4 7 in array_get (setFirst a) 1 + array_get a 0\n")
	if err == nil || !strings.Contains(err.Error(), "8*len(x)") {
		t.Fatalf("a shared caller's copy was not counted: %v", err)
	}
}

// calledVersion is the function a caller passing unique values calls
// (name), or a caller passing a shared one (its clone, splitSharedCalls).
func calledVersion(name string, unique bool) string {
	if unique {
		return name
	}
	return name + sharedCloneSuffix
}

// callsBuiltin reports whether t applies the builtin name anywhere.
func callsBuiltin(t *Term, name string) bool {
	if t == nil {
		return false
	}
	if t.Kind == KApp && len(t.Args) > 0 && t.Args[0].Kind == KVar && t.Args[0].Name == name {
		return true
	}
	for _, a := range t.Args {
		if callsBuiltin(a, name) {
			return true
		}
	}
	for _, c := range t.Cases {
		if callsBuiltin(c.Body, name) {
			return true
		}
	}
	return false
}

// checkUniquenessOf runs the kernel's uniqueness check on every
// declaration of md.
func checkUniquenessOf(md ModuleData) error {
	env := moduleEnv(md)
	facts := uniqueTable(md, nil)
	for i := range md.Decls {
		if err := checkUniqueness(env, &md.Decls[i], facts); err != nil {
			return err
		}
	}
	return nil
}

// One caller passing a shared value does not make every call copy: it
// calls the clone, and the unique caller keeps the in-place update.
func TestSharedCallerGetsClone(t *testing.T) {
	md := checkedModule(t, `module t::c where
  total fn setFirst (1 x : Array Int) : Array Int ! {alloc} = array_set x 0 99
  fn main : Int ! {alloc} = let a = array_new 4 7 in array_get (setFirst a) 0 + array_get a 0 + array_get (setFirst (array_new 4 7)) 0
`)
	out, _, err := Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	if !callsBuiltin(declNamed(out, "setFirst").Body, ArraySetInPlace) {
		t.Errorf("the unique caller's setFirst copies: %s", declNamed(out, "setFirst").Body)
	}
	clone := declNamed(out, "setFirst"+sharedCloneSuffix)
	if clone == nil || callsBuiltin(clone.Body, ArraySetInPlace) {
		t.Fatalf("the shared caller's call is not a copying clone: %v", clone)
	}
	if !callsBuiltin(declNamed(out, "main").Body, "setFirst"+sharedCloneSuffix) || !callsBuiltin(declNamed(out, "main").Body, "setFirst") {
		t.Fatalf("main does not call both versions: %s", declNamed(out, "main").Body)
	}
	if err := checkUniquenessOf(out); err != nil {
		t.Fatalf("the kernel rejects the split module's in-place forms: %v", err)
	}
}
