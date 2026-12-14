package stdlib

import (
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/std"
)

// The index lists every module of the library, checked, with its
// declarations content-addressed and its laws stated.
func TestIndexFromSources(t *testing.T) {
	mods, err := Modules()
	if err != nil {
		t.Fatal(err)
	}
	if len(mods) != len(std.Modules()) {
		t.Fatalf("%d modules indexed, %d in std/", len(mods), len(std.Modules()))
	}
	names := map[string]Decl{}
	for _, m := range mods {
		for _, d := range m.Decls {
			if !strings.HasPrefix(d.Name, m.Path+"::") || d.Signature == "" || d.Hash == (hash.Hash{}) {
				t.Fatalf("malformed declaration %+v", d)
			}
			if _, dup := names[d.Name]; dup {
				t.Fatalf("%s listed twice", d.Name)
			}
			names[d.Name] = d
		}
	}
	for name, kind := range map[string]string{
		"std::list::map": "fn", "std::list::List": "data", "std::ord::Ord": "class",
		"std::ord::ordInt": "instance", "std::math::power_zero": "theorem", "std::verify::add_zero": "law",
		"std::effects::State": "effect", "std::effects::runState": "handler", "std::stream::Gen": "structure",
	} {
		if d, ok := names[name]; !ok || d.Kind != kind {
			t.Errorf("%s: %+v, want kind %s", name, d, kind)
		}
	}
	if law := names["std::math::isqrt"]; !strings.Contains(law.Signature, "r * r") && !strings.Contains(law.Signature, "≤") {
		t.Errorf("isqrt's refinement is missing from its signature: %s", law.Signature)
	}
	if d := names["std::math::power_zero"]; d.Statement == "" {
		t.Error("a theorem without its statement")
	}
	a, err := ManifestHash()
	if err != nil {
		t.Fatal(err)
	}
	b, _ := ManifestHash()
	if a != b || a == (hash.Hash{}) {
		t.Fatal("the manifest hash is not deterministic")
	}
}
