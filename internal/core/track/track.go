// Package track records which entries of a set of tables a computation
// reads, so that the computation's result can be reused for as long as
// every entry it read keeps its fingerprint (a Salsa-style dependency
// memo). A table's map is reachable only through its methods, and every
// method that reads records the read in the space's active recorder, so a
// computation cannot depend on an entry without the dependency being
// recorded: reading one key records that key (present or absent), while
// iterating or measuring a table records the whole table.
package track

import (
	"encoding/binary"
	"iter"
	"slices"

	"hilang/internal/hash"
)

// Fingerprint identifies the content of an entry. Equal fingerprints
// must mean equal content for every reader; the zero fingerprint is an
// absent entry.
type Fingerprint = hash.Hash

// Space is the set of tables one computation reads, each under a fixed
// identifier, so dependencies recorded against one space can be
// revalidated against another built the same way.
type Space struct {
	tables []table
	rec    map[read]struct{} // the reads being recorded, or nil
}

type table interface {
	fingerprint(key string) Fingerprint
	fingerprintAll() Fingerprint
}

type read struct {
	table int
	key   string
	all   bool
}

// Dep is one recorded read with the fingerprint of what it read.
type Dep struct {
	read
	fp Fingerprint
}

// Begin starts recording reads. Recording does not nest.
func (s *Space) Begin() {
	if s.rec != nil {
		panic("track: nested recording")
	}
	s.rec = map[read]struct{}{}
}

// End stops recording and returns what was read, with the fingerprints
// of the entries as they are now.
func (s *Space) End() []Dep {
	rec := s.rec
	s.rec = nil
	deps := make([]Dep, 0, len(rec))
	for r := range rec {
		deps = append(deps, Dep{read: r, fp: s.fingerprint(r)})
	}
	return deps
}

// Abort stops recording and discards the reads.
func (s *Space) Abort() { s.rec = nil }

// Valid reports whether every dependency still has its fingerprint in s.
func (s *Space) Valid(deps []Dep) bool {
	for _, d := range deps {
		if d.table >= len(s.tables) || s.tables[d.table] == nil || s.fingerprint(d.read) != d.fp {
			return false
		}
	}
	return true
}

func (s *Space) fingerprint(r read) Fingerprint {
	t := s.tables[r.table]
	if r.all {
		return t.fingerprintAll()
	}
	return t.fingerprint(r.key)
}

func (s *Space) record(id int, key string, all bool) {
	if s != nil && s.rec != nil {
		s.rec[read{table: id, key: key, all: all}] = struct{}{}
	}
}

// Table maps names to values. Tables of a Space record their reads;
// wrapped tables (Wrap) belong to no space and record nothing.
type Table[V any] struct {
	m     map[string]V
	space *Space
	id    int
	fp    func(key string, v V) Fingerprint
	fps   map[string]Fingerprint
	all   Fingerprint
}

// New creates the table with identifier id in s. fp fingerprints an
// entry's content: every reader of the value must see the same content
// whenever fp returns the same fingerprint.
func New[V any](s *Space, id int, fp func(key string, v V) Fingerprint) *Table[V] {
	t := &Table[V]{m: map[string]V{}, space: s, id: id, fp: fp}
	if id >= len(s.tables) {
		s.tables = append(s.tables, make([]table, id+1-len(s.tables))...)
	}
	if s.tables[id] != nil {
		panic("track: table identifier used twice")
	}
	s.tables[id] = t
	return t
}

// Wrap views m as an untracked table; the table and its owner share m.
func Wrap[V any](m map[string]V) *Table[V] {
	if m == nil {
		m = map[string]V{}
	}
	return &Table[V]{m: m}
}

// Get is the value of key and whether it is present.
func (t *Table[V]) Get(key string) (V, bool) {
	if t == nil {
		var zero V
		return zero, false
	}
	t.space.record(t.id, key, false)
	v, ok := t.m[key]
	return v, ok
}

// At is the value of key, or the zero value when absent.
func (t *Table[V]) At(key string) V {
	v, _ := t.Get(key)
	return v
}

// Has reports whether key is present.
func (t *Table[V]) Has(key string) bool {
	_, ok := t.Get(key)
	return ok
}

// Len is the number of entries; it depends on the whole table.
func (t *Table[V]) Len() int {
	if t == nil {
		return 0
	}
	t.space.record(t.id, "", true)
	return len(t.m)
}

// All iterates over the entries in an unspecified order; it depends on
// the whole table.
func (t *Table[V]) All() iter.Seq2[string, V] {
	return func(yield func(string, V) bool) {
		if t == nil {
			return
		}
		t.space.record(t.id, "", true)
		for k, v := range t.m {
			if !yield(k, v) {
				return
			}
		}
	}
}

// Set binds key to v.
func (t *Table[V]) Set(key string, v V) {
	t.m[key] = v
	delete(t.fps, key)
	t.all = Fingerprint{}
}

// Delete removes key.
func (t *Table[V]) Delete(key string) {
	delete(t.m, key)
	delete(t.fps, key)
	t.all = Fingerprint{}
}

func (t *Table[V]) fingerprint(key string) Fingerprint {
	if f, ok := t.fps[key]; ok {
		return f
	}
	v, ok := t.m[key]
	if !ok {
		return Fingerprint{}
	}
	f := t.fp(key, v)
	if t.fps == nil {
		t.fps = map[string]Fingerprint{}
	}
	t.fps[key] = f
	return f
}

func (t *Table[V]) fingerprintAll() Fingerprint {
	if t.all != (Fingerprint{}) {
		return t.all
	}
	keys := make([]string, 0, len(t.m))
	for k := range t.m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var d hash.Digest
	var n [binary.MaxVarintLen64]byte
	for _, k := range keys {
		d.Append(n[:binary.PutUvarint(n[:], uint64(len(k)))])
		d.Append([]byte(k))
		f := t.fingerprint(k)
		d.Append(f[:])
	}
	t.all = d.Sum()
	return t.all
}
