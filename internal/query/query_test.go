package query

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"hilang/internal/hash"
)

func TestQueryKeyMatchesLegacyEncoding(t *testing.T) {
	for _, kind := range []string{"", "query", strings.Repeat("q", 24), strings.Repeat("q", 256)} {
		for _, n := range []int{0, 1, 23, 24} {
			var inputs []hash.Hash
			for i := range n {
				inputs = append(inputs, hash.Bytes([]byte{byte(i)}))
			}
			for _, version := range []uint64{0, 23, 24, 256, ^uint64(0)} {
				key := Key{Kind: kind, Inputs: inputs, Version: version}
				want := hash.From(key)
				if got := key.digest(); got != want {
					t.Fatalf("kind length %d, inputs %d, version %d: digest %v, want %v", len(kind), n, version, got, want)
				}
				if got, want := evidenceKey(want), hash.From([]any{"evidence", want}); got != want {
					t.Fatalf("evidence key %v, want %v", got, want)
				}
			}
		}
	}
}

func TestEnginePersistsAcrossEngines(t *testing.T) {
	dir := t.TempDir()
	calls := 0
	q := QueryFunc{NameFn: "double", Fn: func(c *Context, k Key) (Result, error) {
		calls++
		in, err := c.Read(k.Inputs[0])
		if err != nil {
			return Result{}, err
		}
		for _, h := range k.Inputs[1:] {
			if _, err := c.Read(h); err != nil {
				return Result{}, err
			}
		}
		return Result{Value: append(in, in...)}, nil
	}}
	var wantDeps []hash.Hash
	run := func() (Result, *Engine) {
		s, err := NewStore(dir)
		if err != nil {
			t.Fatal(err)
		}
		in, err := s.Put([]byte("ab"))
		if err != nil {
			t.Fatal(err)
		}
		inputs := []hash.Hash{in}
		for i := range 6 {
			h, err := s.Put([]byte{byte(i)})
			if err != nil {
				t.Fatal(err)
			}
			inputs = append(inputs, h)
		}
		wantDeps = slices.Clone(inputs)
		slices.SortFunc(wantDeps, func(a, b hash.Hash) int { return bytes.Compare(a[:], b[:]) })
		inputs = append(inputs, inputs[len(inputs)-1], in)
		e := NewEngine(s)
		e.Register(q)
		r, err := e.Run(Key{Kind: "double", Inputs: inputs, Version: 1})
		if err != nil {
			t.Fatal(err)
		}
		return r, e
	}
	first, e1 := run()
	second, e2 := run()
	if string(first.Value) != "abab" || string(second.Value) != "abab" {
		t.Fatalf("values %q, %q", first.Value, second.Value)
	}
	if calls != 1 || e1.Computed() != 1 || e2.Computed() != 0 {
		t.Fatalf("computed %d times (engines: %d, %d), want once", calls, e1.Computed(), e2.Computed())
	}
	for _, r := range []Result{first, second} {
		if !slices.Equal(r.Evidence.Deps, wantDeps) {
			t.Fatalf("dependencies %v, want %v", r.Evidence.Deps, wantDeps)
		}
	}
}

func TestStoreReusesValidObjectsAndRepairsCorruption(t *testing.T) {
	dir := t.TempDir()
	open := func() *Store {
		t.Helper()
		s, err := NewStore(dir)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	put := func(s *Store, data string) hash.Hash {
		t.Helper()
		h, err := s.Put([]byte(data))
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	const contents = "correct"
	h := put(open(), contents)
	path := filepath.Join(dir, "objects", h.String())
	stamp := time.Unix(100, 0)
	if err := os.Chtimes(path, stamp, stamp); err != nil {
		t.Fatal(err)
	}
	if got := put(open(), contents); got != h {
		t.Fatalf("cached address %s, want %s", got, h)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if !info.ModTime().Equal(stamp) {
		t.Fatal("put rewrote an already valid cache object")
	}
	if err := os.WriteFile(path, []byte("corrupt"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := put(open(), contents); got != h {
		t.Fatalf("repaired address %s, want %s", got, h)
	}
	if stored, ok := open().Get(h); !ok || string(stored) != contents {
		t.Fatalf("new engine read %q, %t instead of repaired contents", stored, ok)
	}
}
