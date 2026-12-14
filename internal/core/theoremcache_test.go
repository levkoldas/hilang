package core

import (
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/query"
	"hilang/std"
)

// An admitted theorem is remembered by the content of everything its
// proof reads: after the function it unfolds changes, the same theorem
// and proof are checked again and rejected.
func TestTheoremCacheFollowsUnfoldedDefinition(t *testing.T) {
	src := `module t::cone where
  total fn bump (x : Int) : Int = x + 1
  theorem bumped (x : Int) : bump x = x + 1 := by { simp bump }
`
	m, err := elaborateAndCheck(src)
	if err != nil {
		t.Fatalf("%v\n%s", err, src)
	}
	md, err := DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	// The admission is remembered: checking the same module again hits.
	if err := Check(m); err != nil {
		t.Fatal(err)
	}
	bump := declNamed(md, "bump")
	changed := false
	var walk func(x *Term)
	walk = func(x *Term) {
		if x == nil {
			return
		}
		if x.Kind == KLit && x.Text == "1" {
			x.Text, x.Value, changed = "2", 2, true
		}
		for _, a := range x.Args {
			walk(a)
		}
	}
	walk(bump.Body)
	if !changed {
		t.Fatalf("no literal 1 in the body of bump: %s", bump.Body)
	}
	data := Encode(md)
	err = Check(ir.Module{IR: m.IR, Data: data, Hash: hash.Bytes(data)})
	if err == nil || !strings.Contains(err.Error(), "bumped") {
		t.Fatalf("the proof of bumped was accepted for bump x = x + 2: %v", err)
	}
}

// The library cache is addressed by the module's source: a changed library
// text is elaborated and checked anew, never served the module stored for
// the old text, and the old text still hits its own entry.
func TestStdCacheInvalidatedBySourceChange(t *testing.T) {
	store, err := query.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	const path = "std::option"
	src, ok := std.Source(path)
	if !ok {
		t.Fatalf("no %s", path)
	}
	old, oldMD, err := checkedStd(store, path, src, hash.Bytes(src), nil)
	if err != nil {
		t.Fatal(err)
	}
	if declNamed(oldMD, "cacheProbe") != nil {
		t.Fatal("the library already declares cacheProbe")
	}
	changed := append([]byte(strings.TrimRight(string(src), "\n")), "\n  total fn cacheProbe : Int = 7\n"...)
	mod, md, err := checkedStd(store, path, changed, hash.Bytes(changed), nil)
	if err != nil {
		t.Fatal(err)
	}
	if mod.Hash == old.Hash || declNamed(md, "cacheProbe") == nil {
		t.Fatal("the changed library text was served the module of the old one")
	}
	key, err := stdCacheKey(path, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	if h, ok := store.Ref(key); !ok || h != old.Hash {
		t.Fatal("the old text's entry is gone")
	}
	again, _, err := checkedStd(store, path, src, hash.Bytes(src), nil)
	if err != nil {
		t.Fatal(err)
	}
	if again.Hash != old.Hash {
		t.Fatal("the old text no longer gives its module")
	}
}
