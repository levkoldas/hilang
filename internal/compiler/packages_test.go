package compiler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// hic resolves a source's packages from the nearest workspace manifest
// above it, without hibuild and without the network: local packages from
// their directories, the workspace's own modules from its root. An import
// of a package the workspace does not require is rejected, and a fetched
// package hibuild has not vendored is an error naming hibuild.
func TestCompileDiscoversWorkspacePackages(t *testing.T) {
	root := t.TempDir()
	write := func(path, text string) {
		t.Helper()
		p := filepath.Join(root, filepath.FromSlash(path))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("ws/hi.pkg", "package(name = \"app\", version = \"0.1.0\")\nrequire(name = \"geom\", version = \"1.0.0\", path = \"../geom\")\n")
	write("ws/app/helper.hi", "module app::helper where\n  total fn two : Int\n    = 2\n")
	write("geom/hi.pkg", "package(name = \"geom\", version = \"1.0.0\")\nrequire(name = \"util\", version = \"1.0.0\", path = \"../util\")\n")
	write("geom/geom/shapes.hi", "module geom::shapes where\n  import util::math\n\n  total fn area (w : Int) (h : Int) : Int\n    = util::math::mul w h\n")
	write("util/hi.pkg", "package(name = \"util\", version = \"1.0.0\")\n")
	write("util/util/math.hi", "module util::math where\n  total fn mul (a : Int) (b : Int) : Int\n    = a * b\n")
	compile := func(src string) error {
		path := filepath.Join(root, "ws", "app", "main.hi")
		_, rep, err := Compile([]byte(src), Options{Emit: "check", Solver: "kernel", SourcePath: path})
		if err != nil {
			t.Logf("%v", rep.Diagnostics)
		}
		return err
	}
	if err := compile("module app::main where\n  import geom::shapes\n  import app::helper\n\n  total fn main : Int\n    = geom::shapes::area app::helper::two 3\n"); err != nil {
		t.Fatalf("workspace build: %v", err)
	}
	// util is geom's dependency, not the workspace's.
	if err := compile("module app::main where\n  import util::math\n\n  total fn main : Int\n    = util::math::mul 2 3\n"); err == nil ||
		!strings.Contains(err.Error(), "E.PACKAGES") || !strings.Contains(err.Error(), "does not require package util") {
		t.Fatalf("import of an unrequired package: %v", err)
	}
	write("ws/hi.pkg", "package(name = \"app\", version = \"0.1.0\")\nrequire(name = \"geom\", version = \"1.0.0\", path = \"../geom\")\n"+
		"require(name = \"json\", version = \"2.0.0\", url = \"https://example.invalid/json.tar.gz\", sha256 = \""+strings.Repeat("0", 64)+"\")\n")
	if err := compile("module app::main where\n  total fn main : Int\n    = 1\n"); err == nil || !strings.Contains(err.Error(), "run hibuild") {
		t.Fatalf("unvendored package: %v", err)
	}
}
