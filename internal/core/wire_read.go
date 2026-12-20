package core

import (
	"encoding/binary"
	"errors"
	"fmt"
	"sync"

	"hilang/internal/hash"
)

// The tape stores one offset per item, with a jump to the next sibling.
// Keys, scalar values, and counts are read from the original CBOR. Only
// values that survive into typed CORE are copied out of the input.
type cborItem struct {
	offset int
	next   int
}

type cborReader struct {
	data  []byte
	off   int
	items []cborItem // nil when validating without building a tape
	terms []Term     // current heap slab, owned by this decoded tree
	// known holds the declarations a Decoder may reuse; reused maps the
	// tape index of each declaration skipped as unchanged to its index
	// in known.decls.
	known  *Decoder
	reused map[int]int
}

type wireValue struct {
	reader *cborReader
	index  int
}

type wireMap struct{ wireValue }

// The tape is scratch: no wireValue may outlive the reader. Typed values
// copy any strings and byte slices they retain.
var cborReaders = sync.Pool{New: func() any { return new(cborReader) }}

func borrowCBOR(data []byte) *cborReader {
	r := cborReaders.Get().(*cborReader)
	r.data = data
	r.off = 0
	if n := min(len(data)/5+2, 16<<10); cap(r.items) < n {
		r.items = make([]cborItem, 0, n)
	}
	return r
}

func (r *cborReader) release() {
	if cap(r.items) > 1<<17 {
		return // do not retain exceptionally large tapes
	}
	r.terms = nil
	r.data = nil
	r.items = r.items[:0]
	r.known = nil
	clear(r.reused)
	cborReaders.Put(r)
}

// allocTerm amortizes allocations while keeping each pointer stable.
// Completed slabs stay alive through their nodes, never through the reader pool.
func (r *cborReader) allocTerm() *Term {
	if len(r.terms) == cap(r.terms) {
		r.terms = make([]Term, 0, min(max(8, 2*cap(r.terms)), 16))
	}
	i := len(r.terms)
	r.terms = r.terms[:i+1]
	return &r.terms[i]
}

func (r *cborReader) document() (wireValue, error) {
	if err := r.readValue(); err != nil {
		return wireValue{}, err
	}
	return r.finish()
}

func (r *cborReader) finish() (wireValue, error) {
	if r.off != len(r.data) {
		return wireValue{}, errors.New("core: trailing bytes after CBOR payload")
	}
	// The sentinel gives the last scalar its end offset as well.
	r.items = append(r.items, cborItem{offset: r.off})
	return wireValue{reader: r}, nil
}

// moduleDocument is document for a Decoder: in a module's top-level
// "decls" array, a declaration encoded exactly as one of known's is one
// opaque tape item, recorded in r.reused, rather than validated again.
func (r *cborReader) moduleDocument(known *Decoder) (wireValue, error) {
	if len(r.data) == 0 || r.data[0]>>5 != 5 || len(known.decls) == 0 {
		return r.document()
	}
	r.known = known
	if r.reused == nil {
		r.reused = make(map[int]int, len(known.decls))
	}
	r.items = append(r.items, cborItem{})
	_, info, _ := r.head() // a map, checked above
	n, err := r.count(info)
	if err != nil {
		return wireValue{}, err
	}
	for range n {
		key, err := r.readKey()
		if err != nil {
			return wireValue{}, err
		}
		if string(key) == "decls" && r.off < len(r.data) && r.data[r.off]>>5 == 4 {
			err = r.readDecls()
		} else {
			err = r.readValue()
		}
		if err != nil {
			return wireValue{}, err
		}
	}
	r.items[0].next = len(r.items)
	return r.finish()
}

// readDecls is readValue for a module's array of declarations.
func (r *cborReader) readDecls() error {
	i := len(r.items)
	r.items = append(r.items, cborItem{offset: r.off})
	_, info, _ := r.head() // an array, checked by the caller
	n, err := r.count(info)
	if err != nil {
		return err
	}
	cursor := 0
	for pos := range n {
		start, item := r.off, len(r.items)
		k := r.known.knownDecl(r.data[start:], int(pos), cursor)
		if k >= 0 {
			r.items = append(r.items, cborItem{offset: start, next: item + 1})
			r.off += len(r.known.decls[k].raw)
		} else {
			if err := r.readValue(); err != nil {
				return err
			}
			// Validated here, but perhaps moved: still shared, not decoded.
			if k = r.known.declWithRaw(r.data[start:r.off]); k < 0 {
				continue
			}
		}
		r.reused[item] = k
		cursor = k + 1
	}
	r.items[i].next = len(r.items)
	return nil
}

func (r *cborReader) head() (major, info byte, err error) {
	if r.off >= len(r.data) {
		return 0, 0, errors.New("core: truncated CBOR head")
	}
	b := r.data[r.off]
	r.off++
	return b >> 5, b & 31, nil
}

func (r *cborReader) count(info byte) (uint64, error) {
	if info < 24 {
		return uint64(info), nil
	}
	if info > 27 {
		return 0, fmt.Errorf("core: unsupported CBOR info byte %d", info)
	}
	width := 1 << (info - 24)
	if width > len(r.data)-r.off {
		return 0, errors.New("core: truncated CBOR count")
	}
	n := longCount(info, r.data[r.off:])
	r.off += width
	return n, nil
}

func longCount(info byte, data []byte) uint64 {
	switch info {
	case 24:
		return uint64(data[0])
	case 25:
		return uint64(binary.BigEndian.Uint16(data))
	case 26:
		return uint64(binary.BigEndian.Uint32(data))
	default: // additional info 27, checked by the reader
		return binary.BigEndian.Uint64(data)
	}
}

func (r *cborReader) take(n uint64) ([]byte, error) {
	if n > uint64(len(r.data)-r.off) {
		return nil, errors.New("core: truncated CBOR item")
	}
	start := r.off
	r.off += int(n)
	return r.data[start:r.off], nil
}

func (r *cborReader) readKey() ([]byte, error) {
	start := r.off
	if start == len(r.data) || r.data[start]>>5 != 3 {
		if err := r.readValue(); err != nil {
			return nil, err
		}
		return nil, errors.New("core: non-string CBOR map key")
	}
	r.off++
	info := r.data[start] & 31
	n := uint64(info)
	if info >= 24 {
		var err error
		n, err = r.count(info)
		if err != nil {
			return nil, err
		}
	}
	key, err := r.take(n)
	if err != nil {
		return nil, err
	}
	if r.items != nil {
		r.items = append(r.items, cborItem{offset: start, next: len(r.items) + 1})
	}
	return key, nil
}

func (r *cborReader) readValue() error {
	start := r.off
	major, info, err := r.head()
	if err != nil {
		return err
	}
	i := len(r.items)
	if r.items != nil {
		r.items = append(r.items, cborItem{offset: start, next: i + 1})
	}
	switch major {
	case 7:
		if info != 20 && info != 21 && info != 22 {
			return fmt.Errorf("core: unsupported CBOR simple value %d", info)
		}
		return nil
	case 6:
		return fmt.Errorf("core: unsupported CBOR major type %d", major)
	}
	n := uint64(info)
	if info >= 24 {
		n, err = r.count(info)
		if err != nil {
			return err
		}
	}
	switch major {
	case 2, 3:
		_, err = r.take(n)
	case 4, 5:
		for range n {
			if major == 5 {
				if _, err := r.readKey(); err != nil {
					return err
				}
			}
			if err := r.readValue(); err != nil {
				return err
			}
		}
		if r.items != nil {
			r.items[i].next = len(r.items)
		}
	}
	return err
}

func (v wireValue) head() byte {
	if v.reader == nil {
		return 0xf6 // an omitted field has the same meaning as null
	}
	return v.reader.data[v.reader.items[v.index].offset]
}

func isNull(v wireValue) bool { return v.head() == 0xf6 }

func (v wireValue) number() uint64 {
	r := v.reader
	p := r.items[v.index].offset
	info := r.data[p] & 31
	if info < 24 {
		return uint64(info)
	}
	return longCount(info, r.data[p+1:])
}

func (v wireValue) payload() []byte {
	r := v.reader
	start := r.items[v.index].offset
	info := r.data[start] & 31
	start++
	if info >= 24 {
		start += 1 << (info - 24)
	}
	return r.data[start:r.items[v.index+1].offset]
}

// valueAt resolves an optional field index. Zero denotes a missing field:
// the tape's root occupies index zero and is never a field value.
func (r *cborReader) valueAt(index int) wireValue {
	if index == 0 {
		return wireValue{}
	}
	return wireValue{r, index}
}

func (v wireValue) first() wireValue { return wireValue{v.reader, v.index + 1} }
func (v wireValue) next() wireValue  { return wireValue{v.reader, v.reader.items[v.index].next} }

func (v wireValue) values(yield func(wireValue) bool) {
	limit := v.reader.items[v.index].next
	for child := v.first(); child.index < limit; child = child.next() {
		if !yield(child) {
			return
		}
	}
}

func asMap(v wireValue, where string) (wireMap, error) {
	if v.head()>>5 != 5 {
		return wireMap{}, fmt.Errorf("core: %s is not a map", where)
	}
	return wireMap{v}, nil
}

func (m wireMap) lookup(key string) wireValue {
	r := m.reader
	items, data := r.items, r.data
	found := 0
	for k, limit := m.index+1, items[m.index].next; k < limit; k = items[k+1].next {
		// Every validated text key occupies exactly one tape entry.
		start, end := items[k].offset, items[k+1].offset
		info := data[start] & 31
		start++
		if info >= 24 {
			start += 1 << (info - 24)
		}
		if string(data[start:end]) == key {
			found = k + 1 // duplicate fields retain the last occurrence
		}
	}
	return r.valueAt(found)
}

func (m wireMap) entries(yield func([]byte, wireValue) bool) {
	r := m.reader
	for k, limit := m.index+1, r.items[m.index].next; k < limit; {
		v := wireValue{r, k + 1} // text keys occupy one tape entry
		if !yield((wireValue{r, k}).payload(), v) {
			return
		}
		k = r.items[v.index].next
	}
}

func asString(v wireValue, where string) (string, error) {
	if v.head()>>5 != 3 {
		return "", fmt.Errorf("core: %s is not a string", where)
	}
	return string(v.payload()), nil
}

func asUint(v wireValue, where string) (uint64, error) {
	switch v.head() >> 5 {
	case 0:
		return v.number(), nil
	case 1:
		if n := -int64(v.number()) - 1; n >= 0 {
			return uint64(n), nil
		}
	}
	return 0, fmt.Errorf("core: %s is not an unsigned integer", where)
}

func asInt(v wireValue, where string) (int64, error) {
	switch v.head() >> 5 {
	case 0:
		return int64(v.number()), nil
	case 1:
		return -int64(v.number()) - 1, nil
	}
	return 0, fmt.Errorf("core: %s is not an integer", where)
}

func asBytes(v wireValue, where string) ([]byte, error) {
	if v.head()>>5 != 2 {
		return nil, fmt.Errorf("core: %s is not a byte string", where)
	}
	return v.payload(), nil
}

func fieldString(m wireMap, key string) (string, error) {
	return optionalString(m.lookup(key), key)
}

func optionalString(v wireValue, key string) (string, error) {
	if isNull(v) {
		return "", nil
	}
	return asString(v, key)
}

func fieldUint(m wireMap, key string) (uint64, error) {
	return optionalUint(m.lookup(key), key)
}

func optionalUint(v wireValue, key string) (uint64, error) {
	if isNull(v) {
		return 0, nil
	}
	return asUint(v, key)
}

func fieldInt(m wireMap, key string) (int64, error) {
	v := m.lookup(key)
	if isNull(v) {
		return 0, nil
	}
	return asInt(v, key)
}

func fieldBool(m wireMap, key string) (bool, error) {
	switch m.lookup(key).head() {
	case 0xf4, 0xf6:
		return false, nil
	case 0xf5:
		return true, nil
	}
	return false, fmt.Errorf("core: %s is not a boolean", key)
}

func fieldBytes(m wireMap, key string) ([]byte, error) {
	v := m.lookup(key)
	if isNull(v) {
		return nil, nil
	}
	b, err := asBytes(v, key)
	if err != nil {
		return nil, err
	}
	return append([]byte(nil), b...), nil
}

func fieldHash(m wireMap, key string, dst *hash.Hash) error {
	return wireHash(m.lookup(key), key, dst)
}

func wireHash(v wireValue, key string, dst *hash.Hash) error {
	if isNull(v) {
		return nil
	}
	b, err := asBytes(v, key)
	if err != nil {
		return err
	}
	if len(b) != len(dst) {
		return fmt.Errorf("core: %s is not a 32-byte hash", key)
	}
	copy(dst[:], b)
	return nil
}

func eachField(m wireMap, key string, fn func(wireValue) error) error {
	return eachWireArray(m.lookup(key), key, fn)
}

func eachWireArray(v wireValue, key string, fn func(wireValue) error) error {
	if isNull(v) {
		return nil
	}
	if v.head()>>5 != 4 {
		return fmt.Errorf("core: %s is not an array", key)
	}
	for item := range v.values {
		if err := fn(item); err != nil {
			return err
		}
	}
	return nil
}

// wireSlice decodes an array in order, returning only the successfully
// decoded prefix on error. Null, missing, and empty arrays yield nil.
func wireSlice[T any](v wireValue, key string, decode func(wireValue) (T, error)) ([]T, error) {
	head := v.head()
	if head == 0xf6 {
		return nil, nil
	}
	if head>>5 != 4 {
		return nil, fmt.Errorf("core: %s is not an array", key)
	}
	n := int(v.number())
	if n == 0 {
		return nil, nil
	}
	// Bound speculative space: a declared array may contain many
	// structurally valid items that fail the element decoder.
	out := make([]T, 0, min(n, 1024))
	for item := range v.values {
		elem, err := decode(item)
		if err != nil {
			if len(out) == 0 {
				return nil, err
			}
			return out, err
		}
		out = append(out, elem)
	}
	return out, nil
}
