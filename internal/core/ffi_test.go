package core

import (
	"reflect"
	"strings"
	"testing"
)

const foreignHead = `module t::ffi where
  structure Pair where
    lo : {v : Int | -2147483648 ≤ v ∧ v < 2147483648}
    weight : Float

`

// The C types of foreign functions: every scalar mapping, a struct by
// value, a variadic prototype, a callback with an environment, and void.
func TestForeignSignatures(t *testing.T) {
	src := foreignHead + `  @[extern("c", "c_scale")]
  fn scale (x : {v : Int | -2147483648 ≤ v ∧ v < 2147483648}) (y : {v : Int | 0 ≤ v ∧ v < 256}) (f : Float) (b : Bool) : Float ! {ffi}

  @[extern("c")]
  fn shift (p : Pair) (n : Int) : Pair ! {ffi}

  @[extern("c", "format"), variadic(2)]
  fn formatTwo (buf : Array Int) (fmt : String) (a : Int) (x : Float) : {v : Int | -2147483648 ≤ v ∧ v < 2147483648} ! {ffi}

  @[extern("c", "apply_cb")]
  fn applyCb (f : Int -> Int) (x : Int) : Nat ! {ffi}

  @[extern("c", "pulse")]
  fn pulse (n : Int) : Unit ! {ffi}
`
	md := checkedModule(t, src)
	structs := ModuleStructs(md)
	sig := func(name string) *ForeignDecl {
		t.Helper()
		d := declNamed(md, name)
		if d == nil {
			t.Fatalf("no declaration %s", name)
		}
		fd, err := ForeignOf(d, structs)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return fd
	}
	scale := sig("scale")
	if scale.Symbol != "c_scale" || scale.Variadic != -1 || len(scale.Params) != 4 ||
		!reflect.DeepEqual(scale.Params[0], ForeignType{Kind: ForeignInt, Bits: 32, Signed: true}) ||
		!reflect.DeepEqual(scale.Params[1], ForeignType{Kind: ForeignInt, Bits: 8}) ||
		scale.Params[2].Kind != ForeignDouble || scale.Params[3].Kind != ForeignBool || scale.Result.Kind != ForeignDouble {
		t.Errorf("scale: %+v", scale)
	}
	shift := sig("shift")
	if shift.Symbol != "shift" || shift.Params[0].Kind != ForeignStruct || shift.Params[0].Ctor == "" ||
		len(shift.Params[0].Fields) != 2 || shift.Params[0].Fields[0].Bits != 32 || shift.Params[0].Fields[1].Kind != ForeignDouble ||
		shift.Result.Kind != ForeignStruct {
		t.Errorf("shift: %+v", shift)
	}
	format := sig("formatTwo")
	if format.Variadic != 2 || !reflect.DeepEqual(format.Params[0], ForeignType{Kind: ForeignPointer, Array: true}) ||
		!reflect.DeepEqual(format.Params[1], ForeignType{Kind: ForeignPointer}) || format.Result.Bits != 32 {
		t.Errorf("formatTwo: %+v", format)
	}
	cb := sig("applyCb")
	if cb.Params[0].Kind != ForeignClosure || len(cb.Params[0].Params) != 1 || cb.Params[0].Result == nil ||
		cb.Params[0].Result.Kind != ForeignInt || !cb.Result.NonNegative {
		t.Errorf("applyCb: %+v", cb)
	}
	if pulse := sig("pulse"); pulse.Result.Kind != ForeignVoid {
		t.Errorf("pulse: %+v", pulse)
	}
}

// A HILANG function C calls: c_function's target and an export.
func TestForeignCallables(t *testing.T) {
	src := foreignHead + `  @[export("c", "hl_twice")]
  total fn twice (x : {v : Int | -2147483648 ≤ v ∧ v < 2147483648}) : Int = x + x

  total fn inc (x : Int) : Int = x + 1

  @[extern("c", "run")]
  fn run (f : Int) (x : Int) : Int ! {ffi}

  fn main : Int ! {ffi} = run (c_function inc) 41
`
	md := checkedModule(t, src)
	d := declNamed(md, "twice")
	sym, ok, err := CExportAttr(d)
	if err != nil || !ok || sym != "hl_twice" {
		t.Fatalf("CExportAttr = %q, %t, %v", sym, ok, err)
	}
	fd, err := CallbackSignature(d, ModuleStructs(md))
	if err != nil || len(fd.Params) != 1 || fd.Params[0].Bits != 32 {
		t.Fatalf("CallbackSignature = %+v, %v", fd, err)
	}
	var found bool
	visitTerms(declNamed(md, "main").Body, func(t *Term) bool {
		if name, ok := CFunctionTarget(t); ok && name == "inc" {
			found = true
		}
		return true
	})
	if !found {
		t.Error("main's body names no c_function inc")
	}
}

// Every declaration the C boundary cannot express is rejected, with the
// reason.
func TestForeignRejections(t *testing.T) {
	cases := []struct{ name, decls, want string }{
		{"no ffi row", `  @[extern("c")]
  fn f (x : Int) : Int
`, "must declare the effect ffi"},
		{"body", `  @[extern("c")]
  fn f (x : Int) : Int ! {ffi} = x
`, "has a body"},
		{"ensures", `  @[extern("c")]
  fn f (x : Int) : Int ! {ffi}
    ensures result ≥ 0
`, "ensures clause"},
		{"refinement", `  @[extern("c")]
  fn f (x : {v : Int | 0 ≤ v ∧ v < 1000}) : Int ! {ffi}
`, "not a C integer type"},
		{"array of narrow ints", `  @[extern("c")]
  fn f (a : Array Bool) : Int ! {ffi}
`, "int64_t or double"},
		{"variadic struct", `  @[extern("c"), variadic(1)]
  fn f (x : Int) (p : Pair) : Int ! {ffi}
`, "variadic argument is a scalar"},
		{"variadic count", `  @[extern("c"), variadic(3)]
  fn f (x : Int) : Int ! {ffi}
`, "has only 1 parameters"},
		{"symbol", `  @[extern("c", "not-c")]
  fn f (x : Int) : Int ! {ffi}
`, "not a C identifier"},
		{"export struct", `  @[export("c")]
  total fn f (p : Pair) : Int = p.lo
`, "has no C counterpart"},
		{"export foreign", `  @[extern("c"), export("c")]
  fn f (x : Int) : Int ! {ffi}
`, "only a function with a body"},
		{"c_function of a local", `  fn f (g : Int -> Int) : Int = c_function g
`, "not a local value"},
		{"c_function without arguments", `  total fn k : Int = 3
  fn f : Int = c_function k
`, "at least one argument"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := checkSource(foreignHead + c.decls)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %v, want one containing %q", err, c.want)
			}
		})
	}
}
