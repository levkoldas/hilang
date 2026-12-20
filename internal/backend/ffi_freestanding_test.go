package backend

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func emitForeign(t *testing.T, src string, freestanding bool) error {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	if err := core.Check(m); err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = Emit(md, hash.Hash{}, Options{Target: X86_64, Opt: 2, Freestanding: freestanding}, testEngine(t))
	return err
}

// A freestanding program has no C runtime: a C call, a function C calls
// through c_function, and an export are each refused with CapForeign.
func TestFFIFreestandingRefused(t *testing.T) {
	cases := []struct{ name, decls, want string }{
		{"call", `  @[extern("c", "c_twice")]
  fn twice (x : Int) : Int ! {ffi}

  fn main (n : Int) : Int ! {ffi} = twice n
`, "twice is a C function"},
		{"c_function", `  total fn inc (x : Int) : Int = x + 1

  @[extern("c", "c_apply")]
  fn apply (f : Int) (x : Int) : Int ! {ffi}

  fn main (n : Int) : Int ! {ffi} = apply (c_function inc) n
`, "is a C function"},
		{"export", `  @[export("c", "hl_inc")]
  total fn inc (x : Int) : Int = x + 1

  total fn main (n : Int) : Int = inc n
`, "hl_inc is called by C"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			src := "module t::ffi_fs where\n" + c.decls
			if err := emitForeign(t, src, false); err != nil {
				t.Fatalf("hosted: %v", err)
			}
			err := emitForeign(t, src, true)
			if err == nil || !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), "no C runtime") {
				t.Fatalf("freestanding: %v, want an error containing %q", err, c.want)
			}
			if c, ok := Limit(err); !ok || c != CapForeign {
				t.Errorf("freestanding: %v is not a %s limit", err, CapForeign)
			}
		})
	}
}
