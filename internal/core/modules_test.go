package core

import (
	"fmt"
	"strings"
	"testing"

	"hilang/internal/hash"
)

var library = map[string]string{
	"util::math": `module util::math where
  data Sign where
    Neg : Sign
    Pos : Int -> Sign

  total fn double (n : Int) : Int
    = n + n

  total fn quad (n : Int) : Int
    = double (double n)
`,
	"loop::a": "module loop::a where\n  import loop::b\n  total fn fa (n : Int) : Int\n    = n\n",
	"loop::b": "module loop::b where\n  import loop::a\n  total fn fb (n : Int) : Int\n    = n\n",
}

func resolveLibrary(path string) ([]byte, error) {
	src, ok := library[path]
	if !ok {
		return nil, fmt.Errorf("module %s not found", path)
	}
	return []byte(src), nil
}

func elaborateWithLibrary(src string) (ModuleData, error) {
	m, err := ElaborateModule([]byte(src), hash.Bytes([]byte(src)), resolveLibrary)
	if err != nil {
		return ModuleData{}, err
	}
	return CheckAndDecode(m, nil)
}

func TestImportsLinkQualifiedDeclarations(t *testing.T) {
	md, err := elaborateWithLibrary(`module app::main where
  import util::math as M

  total fn sign (n : Int) : M::Sign
    = M::Pos (M::quad n)

  total fn size (s : M::Sign) : Int
    = match s with
      | M::Neg => 0
      | M::Pos k => k
`)
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, d := range md.Decls {
		names[d.Name] = true
	}
	for _, want := range []string{"util::math::double", "util::math::quad", "util::math::Sign", "sign", "size"} {
		if !names[want] {
			t.Fatalf("missing %s in %v", want, names)
		}
	}
	for _, d := range md.Decls {
		if d.Name == "util::math::quad" && !strings.Contains(d.Body.String(), "util::math::double") {
			t.Fatalf("imported body still refers to unqualified names: %s", d.Body)
		}
	}
}

func TestImportErrors(t *testing.T) {
	good := hash.Bytes([]byte(library["util::math"])).String()
	if _, err := elaborateWithLibrary("module a::b where\n  import util::math hash \"" + good + "\"\n  total fn f (n : Int) : Int\n    = util::math::double n\n"); err != nil {
		t.Fatalf("pinned import rejected: %v", err)
	}
	for src, want := range map[string]string{
		"module a::b where\n  import util::math hash \"00\"\n":                                              "does not match the pinned",
		"module a::b where\n  import loop::a\n":                                                             "import cycle",
		"module a::b where\n  import util::math as M\n  import util::math as M\n":                           "collides",
		"module a::b where\n  total fn f (n : Int) : Int\n    = n\n  total fn f (n : Int) : Int\n    = n\n": "declared twice",
		"module a::b where\n  import nowhere::x\n":                                                          "not found",
	} {
		if _, err := elaborateWithLibrary(src); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%q: expected %q, got %v", src, want, err)
		}
	}
}
