// Package query implements the content-addressed store and memoized query
// engine shared by the compiler and build tool.
package query

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"

	"hilang/internal/cbor"
	"hilang/internal/hash"
)

const (
	hashSize   = len(hash.Hash{})
	inlineDeps = 4
)

// Key identifies a deterministic compiler or build query.
type Key struct {
	Kind    string
	Inputs  []hash.Hash
	Version uint64
}

// digest uses the historical struct field order, which is lexical rather
// than CBOR map-key order. Existing cache directories use these addresses.
func (k Key) digest() hash.Hash {
	const overhead = 1 + len("InputsKindVersion") + 3 + 5 + 5 + 9
	wire := cbor.BorrowEncoder(overhead + len(k.Kind) + len(k.Inputs)*(2+hashSize))
	wire.Map(3)
	wire.Text("Inputs")
	wire.Array(len(k.Inputs))
	for i := range k.Inputs {
		wire.ByteString(k.Inputs[i][:])
	}
	wire.Text("Kind")
	wire.Text(k.Kind)
	wire.Text("Version")
	wire.Uint(k.Version)
	h := hash.Bytes(*wire)
	cbor.ReleaseEncoder(wire)
	return h
}

// Evidence records the content dependencies observed while computing a query.
type Evidence struct {
	Hash hash.Hash
	Deps []hash.Hash
}

// Result is a memoized query result.
type Result struct {
	Value    []byte
	Evidence Evidence
}

// Store is a content-addressed blob store with a ref index, kept in memory
// and, with a directory, persisted under dir/objects/<hash> and
// dir/refs/<key>.
type Store struct {
	dir  string
	mu   sync.RWMutex
	mem  map[hash.Hash][]byte
	refs map[hash.Hash]hash.Hash
}

// NewStore opens a store rooted at dir. An empty dir creates an in-memory store.
func NewStore(dir string) (*Store, error) {
	if dir != "" {
		for _, sub := range []string{"objects", "refs"} {
			if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
				return nil, err
			}
		}
	}
	return &Store{dir: dir, mem: map[hash.Hash][]byte{}, refs: map[hash.Hash]hash.Hash{}}, nil
}

// writeAtomic writes data to path through a temporary file and a rename,
// so readers never see a partial file.
func writeAtomic(path string, data []byte) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".tmp-*")
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		os.Remove(f.Name())
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(f.Name())
		return err
	}
	if err := os.Rename(f.Name(), path); err != nil {
		os.Remove(f.Name())
		return err
	}
	return nil
}

// Put stores data and returns its content address.
func (s *Store) Put(data []byte) (hash.Hash, error) {
	h := hash.Bytes(data)
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.mem[h]; ok {
		return h, nil
	}
	if s.dir != "" {
		path := filepath.Join(s.dir, "objects", h.String())
		// A previous engine may already have written this immutable blob.
		// Check the bytes, not just the filename, so Put still repairs
		// corrupt entries. Non-regular files are never read here.
		if info, err := os.Lstat(path); err == nil && info.Mode().IsRegular() && info.Size() == int64(len(data)) {
			if stored, err := os.ReadFile(path); err == nil && bytes.Equal(stored, data) {
				s.mem[h] = stored
				return h, nil
			}
		}
		if err := writeAtomic(path, data); err != nil {
			return h, err
		}
	}
	s.mem[h] = append([]byte(nil), data...)
	return h, nil
}

// Has reports whether h addresses a blob in the store, without copying its
// contents. A disk hit is subject to the same digest check as Get.
func (s *Store) Has(h hash.Hash) bool {
	_, ok := s.get(h)
	return ok
}

// Get retrieves a copy of a blob by content address.
func (s *Store) Get(h hash.Hash) ([]byte, bool) {
	data, ok := s.get(h)
	return append([]byte(nil), data...), ok
}

// get borrows immutable store bytes for internal consumers.
func (s *Store) get(h hash.Hash) ([]byte, bool) {
	s.mu.RLock()
	data, ok := s.mem[h]
	s.mu.RUnlock()
	if ok {
		return data, true
	}
	if s.dir == "" {
		return nil, false
	}
	data, err := os.ReadFile(filepath.Join(s.dir, "objects", h.String()))
	if err != nil || hash.Bytes(data) != h {
		return nil, false
	}
	s.mu.Lock()
	s.mem[h] = data
	s.mu.Unlock()
	return data, true
}

// SetRef points key at val.
func (s *Store) SetRef(key, val hash.Hash) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.dir != "" {
		if err := writeAtomic(filepath.Join(s.dir, "refs", key.String()), []byte(val.String())); err != nil {
			return err
		}
	}
	s.refs[key] = val
	return nil
}

// Ref returns the value key points at.
func (s *Store) Ref(key hash.Hash) (hash.Hash, bool) {
	s.mu.RLock()
	val, ok := s.refs[key]
	s.mu.RUnlock()
	if ok || s.dir == "" {
		return val, ok
	}
	data, err := os.ReadFile(filepath.Join(s.dir, "refs", key.String()))
	if err != nil {
		return hash.Hash{}, false
	}
	val, err = hash.Parse(string(data))
	if err != nil {
		return hash.Hash{}, false
	}
	s.mu.Lock()
	s.refs[key] = val
	s.mu.Unlock()
	return val, true
}

// Context is passed to query computations and records dependencies.
type Context struct {
	store *Store
	small [inlineDeps]hash.Hash
	nread int
	extra map[hash.Hash]struct{}
	env   any
}

// Env is the environment the caller passed to RunEnv: in-memory forms of
// inputs the key addresses by hash, and context for checks that do not
// shape the value. A query's value must be determined by its key.
func (c *Context) Env() any { return c.env }

// Store returns the content store the computation runs against.
func (c *Context) Store() *Store { return c.store }

// Read reads a blob and records a dependency on it.
func (c *Context) Read(h hash.Hash) ([]byte, error) {
	data, ok := c.store.Get(h)
	if !ok {
		return nil, os.ErrNotExist
	}
	if !slices.Contains(c.small[:c.nread], h) {
		if c.nread < len(c.small) {
			c.small[c.nread] = h
			c.nread++
		} else {
			if c.extra == nil {
				c.extra = make(map[hash.Hash]struct{})
			}
			c.extra[h] = struct{}{}
		}
	}
	return data, nil
}

// Query is a named deterministic computation.
type Query interface {
	Name() string
	Compute(*Context, Key) (Result, error)
}

// QueryFunc adapts a function to the Query interface.
type QueryFunc struct {
	NameFn string
	Fn     func(*Context, Key) (Result, error)
}

func (q QueryFunc) Name() string                              { return q.NameFn }
func (q QueryFunc) Compute(c *Context, k Key) (Result, error) { return q.Fn(c, k) }

// Engine memoizes query results by canonical query key: in memory, then
// through the store's ref index, so a persistent store carries results
// across engines. Runs of one key are single-flight.
type Engine struct {
	store    *Store
	queries  map[string]Query
	mu       sync.Mutex
	cache    map[hash.Hash]Result
	flights  map[hash.Hash]*sync.Mutex
	computed int
}

// NewEngine creates an engine using the provided store.
func NewEngine(store *Store) *Engine {
	return &Engine{store: store, queries: map[string]Query{}, cache: map[hash.Hash]Result{}, flights: map[hash.Hash]*sync.Mutex{}}
}

// Register adds a query to the engine. Registering a name twice is a
// programming error.
func (e *Engine) Register(q Query) {
	if _, dup := e.queries[q.Name()]; dup {
		panic("query: duplicate registration of " + q.Name())
	}
	e.queries[q.Name()] = q
}

// Has reports whether a query of that name is registered.
func (e *Engine) Has(name string) bool {
	_, ok := e.queries[name]
	return ok
}

// Store returns the engine's content store.
func (e *Engine) Store() *Store { return e.store }

// Computed returns how many queries this engine computed rather than
// found in its cache or store.
func (e *Engine) Computed() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.computed
}

const evidenceLabel = "evidence"

var evidencePrefix = func() []byte {
	var wire cbor.Encoder
	wire.Array(2)
	wire.Text(evidenceLabel)
	return cbor.AppendByteStringHeader(wire, hashSize)
}()

func evidenceKey(qh hash.Hash) hash.Hash {
	var b [1 + 1 + len(evidenceLabel) + 2 + hashSize]byte
	n := copy(b[:], evidencePrefix)
	copy(b[n:], qh[:])
	return hash.Bytes(b[:n+hashSize])
}

// Run computes or retrieves a query result.
func (e *Engine) Run(k Key) (Result, error) { return e.RunEnv(k, nil) }

// RunEnv is Run with an environment for the computation (Context.Env).
func (e *Engine) RunEnv(k Key, env any) (Result, error) {
	q, ok := e.queries[k.Kind]
	if !ok {
		return Result{}, errors.New("unknown query: " + k.Kind)
	}
	qh := k.digest()
	e.mu.Lock()
	if r, ok := e.cache[qh]; ok {
		e.mu.Unlock()
		return r, nil
	}
	flight := e.flights[qh]
	if flight == nil {
		flight = &sync.Mutex{}
		e.flights[qh] = flight
	}
	e.mu.Unlock()
	flight.Lock()
	defer flight.Unlock()
	e.mu.Lock()
	r, ok := e.cache[qh]
	e.mu.Unlock()
	if ok {
		return r, nil
	}
	if r, ok := e.load(qh); ok {
		e.remember(qh, r)
		return r, nil
	}
	c := &Context{store: e.store, env: env}
	r, err := q.Compute(c, k)
	if err != nil {
		return Result{}, err
	}
	deps := make([]hash.Hash, c.nread, c.nread+len(c.extra))
	copy(deps, c.small[:c.nread])
	for h := range c.extra {
		deps = append(deps, h)
	}
	slices.SortFunc(deps, func(a, b hash.Hash) int { return bytes.Compare(a[:], b[:]) })
	vh, err := e.store.Put(r.Value)
	if err != nil {
		return Result{}, fmt.Errorf("query %s: %w", k.Kind, err)
	}
	r.Evidence = Evidence{Hash: vh, Deps: deps}
	var scratch [inlineDeps * hashSize]byte
	size := len(deps) * hashSize
	depBytes := scratch[:min(size, len(scratch))]
	if size > len(scratch) {
		depBytes = make([]byte, size)
	}
	for i := range deps {
		copy(depBytes[i*hashSize:], deps[i][:])
	}
	eh, err := e.store.Put(depBytes)
	if err == nil {
		err = e.store.SetRef(evidenceKey(qh), eh)
	}
	if err == nil {
		err = e.store.SetRef(qh, vh)
	}
	if err != nil {
		return Result{}, fmt.Errorf("query %s: %w", k.Kind, err)
	}
	e.mu.Lock()
	e.computed++
	e.cache[qh] = r
	e.mu.Unlock()
	return r, nil
}

func (e *Engine) remember(qh hash.Hash, r Result) {
	e.mu.Lock()
	e.cache[qh] = r
	e.mu.Unlock()
}

// load finds a result an earlier engine stored for qh.
func (e *Engine) load(qh hash.Hash) (Result, bool) {
	vh, ok := e.store.Ref(qh)
	if !ok {
		return Result{}, false
	}
	value, ok := e.store.Get(vh)
	if !ok {
		return Result{}, false
	}
	r := Result{Value: value, Evidence: Evidence{Hash: vh}}
	if eh, ok := e.store.Ref(evidenceKey(qh)); ok {
		if deps, ok := e.store.get(eh); ok && len(deps) != 0 && len(deps)%hashSize == 0 {
			r.Evidence.Deps = make([]hash.Hash, len(deps)/hashSize)
			for i := range r.Evidence.Deps {
				r.Evidence.Deps[i] = hash.Hash(deps[i*hashSize : (i+1)*hashSize])
			}
		}
	}
	return r, true
}
