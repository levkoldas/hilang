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
		"std::ord::ordInt": "instance", "std::math::power_zero": "theorem", "std::verify::add_zero": "theorem",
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

// The systems modules are indexed with their types, operations and laws:
// a module that fails to elaborate, or a law that is no longer stated or
// proved, drops out of the index.
func TestSystemsModulesIndexed(t *testing.T) {
	decls, err := Declarations()
	if err != nil {
		t.Fatal(err)
	}
	byName := make(map[string]Decl, len(decls))
	for _, d := range decls {
		byName[d.Name] = d
	}
	for name, kind := range map[string]string{
		"std::char::fromCode": "fn", "std::char::toString": "fn", "std::char::from_code_scalar": "theorem",
		"std::string::Builder": "data", "std::string::parseInt": "fn", "std::string::split": "fn",
		"std::string::ordString": "instance", "std::string::parseInt_showInt": "theorem",
		"std::hash::Hash": "class", "std::hash::hashBytes": "fn", "std::hash::hashString": "instance",
		"std::hashmap::HashMap": "data", "std::hashmap::insert": "fn", "std::hashmap::remove": "fn",
		"std::hashmap::lookup_empty": "theorem",
		"std::vec::Vec":              "data", "std::vec::push": "fn", "std::vec::get_push_last": "theorem",
		"std::os::IoError": "data", "std::os::readFile": "fn", "std::os::listDir": "fn", "std::os::lookupEnv": "fn",
		"std::persistent::PMap": "data", "std::persistent::insert": "fn", "std::persistent::lookup_insert": "theorem",
		"std::persistent::insert_insert": "theorem", "std::persistent::Persistent": "data",
		"std::persistent::plookup_pinsert": "theorem", "std::persistent::PVec": "data", "std::persistent::vpush": "fn",
		"std::task::Live": "data", "std::task::live": "fn", "std::task::run": "fn",
	} {
		d, ok := byName[name]
		switch {
		case !ok:
			t.Errorf("%s is not indexed", name)
		case d.Kind != kind:
			t.Errorf("%s is a %s, want %s", name, d.Kind, kind)
		case kind == "theorem" && d.Statement == "":
			t.Errorf("%s has no statement", name)
		}
	}
}
