// Package cbor provides the deterministic CBOR encoding (RFC 8949 §4.2.1)
// used for content addresses and manifest serialization, and its decoder.
// It supports the subset of CBOR needed by HILANG: unsigned/negative integers,
// byte strings, text strings, arrays, maps with sorted keys, booleans, null
// and floating-point numbers in their shortest exact form.
package cbor

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"math"
	"reflect"
	"slices"
	"sort"
	"strings"
	"sync"
)

// Encoder appends typed CBOR items to a byte buffer. Map callers must emit
// their key/value pairs in encoded key order.
type Encoder []byte

func (e *Encoder) Map(n int)           { *e = appendHead(*e, 5, uint64(n)) }
func (e *Encoder) Array(n int)         { *e = appendHead(*e, 4, uint64(n)) }
func (e *Encoder) ByteString(b []byte) { *e = appendBytes(*e, b) }
func (e *Encoder) Uint(n uint64)       { *e = appendUint(*e, n) }
func (e *Encoder) Int(n int64)         { *e = appendInt(*e, n) }
func (e *Encoder) Bool(v bool)         { *e = appendBool(*e, v) }
func (e *Encoder) Null()               { *e = append(*e, 0xf6) }

func (e *Encoder) Text(s string) {
	// A separate long path lets callers with short literal keys inline
	// the one-byte header without a length dispatch.
	if len(s) >= 24 {
		e.longText(s)
		return
	}
	*e = append(append(*e, 0x60|byte(len(s))), s...)
}

func (e *Encoder) longText(s string) { *e = appendString(*e, s) }

var encoders = sync.Pool{New: func() any { return new(Encoder) }}

// BorrowEncoder returns an empty encoder with room for at least n bytes.
// Its bytes must not be retained after ReleaseEncoder.
func BorrowEncoder(n int) *Encoder {
	e := encoders.Get().(*Encoder)
	if cap(*e) < n {
		*e = make(Encoder, 0, n)
	}
	return e
}

// ReleaseEncoder returns a temporary encoder to the pool.
func ReleaseEncoder(e *Encoder) {
	// Retain scratch for proof-bearing manifests around one MiB even
	// when buffer growth has rounded their capacity above that size.
	if cap(*e) <= 2<<20 {
		*e = (*e)[:0]
	} else {
		*e = nil
	}
	encoders.Put(e)
}

// Encode returns the canonical CBOR encoding of v.
func Encode(v any) []byte {
	return Append(make([]byte, 0, 64), v)
}

// EncodeMaps serializes struct fields in encoded map-key order too, as
// when a payload with text-keyed records is decoded and re-encoded as maps.
func EncodeMaps(v any) []byte {
	return AppendMaps(make([]byte, 0, 64), v)
}

// Append adds v in the same wire format as Encode.
func Append(dst []byte, v any) []byte {
	return appendAny(dst, v, false)
}

// AppendMaps adds v in the same wire format as EncodeMaps.
func AppendMaps(dst []byte, v any) []byte {
	return appendAny(dst, v, true)
}

func appendAny(b []byte, v any, mapOrder bool) []byte {
	switch v := v.(type) {
	case nil:
		return append(b, 0xf6)
	case bool:
		return appendBool(b, v)
	case int:
		return appendInt(b, int64(v))
	case int64:
		return appendInt(b, v)
	case uint32:
		return appendUint(b, uint64(v))
	case uint64:
		return appendUint(b, v)
	case float64:
		return appendFloat(b, v)
	case string:
		return appendString(b, v)
	case []byte:
		return appendBytes(b, v)
	case []string:
		return appendTextList(b, v)
	case map[string]any:
		return appendTextMap(b, v, mapOrder)
	case map[string]string:
		return appendStringMap(b, v)
	default:
		return appendValue(b, reflect.ValueOf(v), mapOrder)
	}
}

var (
	textMapType   = reflect.TypeFor[map[string]any]()
	stringMapType = reflect.TypeFor[map[string]string]()
	byteType      = reflect.TypeFor[byte]()
	textListType  = reflect.TypeFor[[]string]()
	recordLayouts sync.Map // reflect.Type → *recordLayout
)

type recordField struct {
	name  string
	key   []byte
	index int
}

type recordLayout struct {
	lexical, mapOrder []recordField
}

func layoutFor(t reflect.Type) *recordLayout {
	if layout, ok := recordLayouts.Load(t); ok {
		return layout.(*recordLayout)
	}
	fields := make([]recordField, 0, t.NumField())
	for i := range t.NumField() {
		f := t.Field(i)
		if f.PkgPath != "" {
			continue
		}
		name := f.Tag.Get("cbor")
		if name == "-" {
			continue
		}
		if name == "" {
			name = f.Name
		}
		fields = append(fields, recordField{name, appendString(nil, name), i})
	}
	// Both sorts start from declaration order, including records whose
	// tags give two fields the same key.
	byMapKey := slices.Clone(fields)
	slices.SortFunc(byMapKey, func(a, b recordField) int { return CompareTextKeys(a.name, b.name) })
	sort.Slice(fields, func(i, j int) bool { return fields[i].name < fields[j].name })
	layout, _ := recordLayouts.LoadOrStore(t, &recordLayout{fields, byMapKey})
	return layout.(*recordLayout)
}

func sortedTextKeys[V any](m map[string]V, keys []string) []string {
	keys = slices.Grow(keys, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, CompareTextKeys)
	return keys
}

func appendTextMap(b []byte, m map[string]any, mapOrder bool) []byte {
	var inline [32]string
	keys := sortedTextKeys(m, inline[:0])
	b = appendHead(b, 5, uint64(len(keys)))
	for _, k := range keys {
		b = appendString(b, k)
		b = appendAny(b, m[k], mapOrder)
	}
	return b
}

func appendStringMap(b []byte, m map[string]string) []byte {
	var inline [32]string
	keys := sortedTextKeys(m, inline[:0])
	b = appendHead(b, 5, uint64(len(keys)))
	for _, k := range keys {
		b = appendString(b, k)
		b = appendString(b, m[k])
	}
	return b
}

func appendTextList(b []byte, values []string) []byte {
	b = appendHead(b, 4, uint64(len(values)))
	if len(values) >= 16 {
		// Large diagnostic lists dominate manifest size. Reserve for the
		// text and its at-most-five-byte length headers in one growth.
		n := 5 * len(values)
		for _, s := range values {
			n += len(s)
		}
		b = slices.Grow(b, n)
	}
	for _, s := range values {
		b = appendString(b, s)
	}
	return b
}

// appendByteArrayList writes a list of addressable byte arrays, such as []Hash.
// Every element has the same wire size, so reserve space and form its header once.
func appendByteArrayList(b []byte, v reflect.Value, size int) []byte {
	var header [5]byte
	hdr := AppendByteStringHeader(header[:0], size)
	b = slices.Grow(b, v.Len()*(len(hdr)+size))
	for i := range v.Len() {
		b = append(b, hdr...)
		b = append(b, v.Index(i).Bytes()...)
	}
	return b
}

func appendValue(b []byte, v reflect.Value, mapOrder bool) []byte {
	if !v.IsValid() {
		return append(b, 0xf6)
	}
	switch v.Kind() {
	case reflect.Bool:
		return appendBool(b, v.Bool())
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return appendInt(b, v.Int())
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return appendUint(b, v.Uint())
	case reflect.String:
		return appendString(b, v.String())
	case reflect.Slice, reflect.Array:
		if v.Type() == textListType {
			return appendTextList(b, v.Interface().([]string))
		}
		elem := v.Type().Elem()
		if elem.Kind() == reflect.Uint8 {
			if v.Kind() == reflect.Array && (elem != byteType || !v.CanAddr()) {
				n := v.Len()
				b = appendHead(b, 2, uint64(n))
				start := len(b)
				b = slices.Grow(b, n)[:start+n]
				reflect.Copy(reflect.ValueOf(b[start:]), v)
				return b
			}
			return appendBytes(b, v.Bytes())
		}
		b = appendHead(b, 4, uint64(v.Len()))
		if v.Len() != 0 {
			switch elem.Kind() {
			case reflect.Array:
				if elem.Elem() == byteType && (v.Kind() == reflect.Slice || v.CanAddr()) {
					return appendByteArrayList(b, v, elem.Len())
				}
			case reflect.Struct:
				fields := recordFields(elem, mapOrder)
				for i := range v.Len() {
					b = appendRecord(b, v.Index(i), fields, mapOrder)
				}
				return b
			}
		}
		for i := range v.Len() {
			b = appendValue(b, v.Index(i), mapOrder)
		}
		return b
	case reflect.Map:
		t := v.Type()
		switch t {
		case textMapType:
			return appendTextMap(b, v.Interface().(map[string]any), mapOrder)
		case stringMapType:
			return appendStringMap(b, v.Interface().(map[string]string))
		}
		keys := v.MapKeys()
		if t.Key().Kind() == reflect.String {
			slices.SortFunc(keys, func(a, b reflect.Value) int {
				return CompareTextKeys(a.String(), b.String())
			})
		} else {
			sort.Slice(keys, func(i, j int) bool {
				return string(appendValue(nil, keys[i], mapOrder)) < string(appendValue(nil, keys[j], mapOrder))
			})
		}
		b = appendHead(b, 5, uint64(len(keys)))
		for _, k := range keys {
			b = appendValue(b, k, mapOrder)
			b = appendValue(b, v.MapIndex(k), mapOrder)
		}
		return b
	case reflect.Pointer, reflect.Interface:
		if v.IsNil() {
			return append(b, 0xf6)
		}
		return appendValue(b, v.Elem(), mapOrder)
	case reflect.Struct:
		return appendRecord(b, v, recordFields(v.Type(), mapOrder), mapOrder)
	case reflect.Float32, reflect.Float64:
		return appendFloat(b, v.Float())
	default:
		// Funcs, channels, complex numbers and unsafe pointers have no
		// canonical CBOR form; encoding one is a programming error.
		panic("cbor: cannot encode a value of kind " + v.Kind().String())
	}
}

func recordFields(t reflect.Type, mapOrder bool) []recordField {
	layout := layoutFor(t)
	if mapOrder {
		return layout.mapOrder
	}
	return layout.lexical
}

func appendRecord(b []byte, v reflect.Value, fields []recordField, mapOrder bool) []byte {
	b = appendHead(b, 5, uint64(len(fields)))
	for _, f := range fields {
		b = append(b, f.key...)
		b = appendValue(b, v.Field(f.index), mapOrder)
	}
	return b
}

// CompareTextKeys compares text keys by their encoded length header and bytes.
func CompareTextKeys(a, b string) int {
	if len(a) != len(b) {
		if uint64(max(len(a), len(b))) < 1<<32 {
			return cmp.Compare(len(a), len(b))
		}
		// Match appendHead even for lengths beyond its four-byte width.
		var ka, kb [5]byte
		if order := bytes.Compare(appendHead(ka[:0], 3, uint64(len(a))), appendHead(kb[:0], 3, uint64(len(b)))); order != 0 {
			return order
		}
	}
	return strings.Compare(a, b)
}

func appendBool(b []byte, v bool) []byte {
	if v {
		return append(b, 0xf5)
	}
	return append(b, 0xf4)
}

func appendInt(b []byte, n int64) []byte {
	if n >= 0 {
		return appendUint(b, uint64(n))
	}
	return appendHead(b, 1, uint64(-(n + 1)))
}

func appendUint(b []byte, n uint64) []byte { return appendHead(b, 0, n) }

func appendHead(b []byte, major, n uint64) []byte {
	m := byte(major << 5)
	if n < 24 {
		return append(b, m|byte(n))
	}
	return appendLongHead(b, m, n)
}

func appendLongHead(b []byte, major byte, n uint64) []byte {
	if n < 1<<8 {
		return append(b, major|24, byte(n))
	}
	if n < 1<<16 {
		return binary.BigEndian.AppendUint16(append(b, major|25), uint16(n))
	}
	if n < 1<<32 {
		return binary.BigEndian.AppendUint32(append(b, major|26), uint32(n))
	}
	return binary.BigEndian.AppendUint64(append(b, major|27), n)
}

// AppendByteStringHeader appends the header for a byte string of n bytes.
// The caller supplies the payload separately.
func AppendByteStringHeader(b []byte, n int) []byte {
	return appendHead(b, 2, uint64(n))
}

func appendBytes(b, data []byte) []byte {
	b = AppendByteStringHeader(b, len(data))
	return append(b, data...)
}

func appendString(b []byte, s string) []byte {
	b = appendHead(b, 3, uint64(len(s)))
	return append(b, s...)
}

// appendFloat writes f in its shortest exact encoding (RFC 8949 §4.2.1
// preferred serialization): half precision when it represents f exactly,
// else single, else double. Every NaN is the canonical half NaN 0x7e00.
func appendFloat(b []byte, f float64) []byte {
	if f != f {
		return append(b, 0xf9, 0x7e, 0x00)
	}
	if f32 := float32(f); float64(f32) == f {
		if h, ok := halfBits(f32); ok {
			return binary.BigEndian.AppendUint16(append(b, 0xf9), h)
		}
		return binary.BigEndian.AppendUint32(append(b, 0xfa), math.Float32bits(f32))
	}
	return binary.BigEndian.AppendUint64(append(b, 0xfb), math.Float64bits(f))
}

// halfBits returns the IEEE 754 binary16 encoding of f when it represents
// f exactly. f is not a NaN.
func halfBits(f float32) (uint16, bool) {
	bits := math.Float32bits(f)
	sign := uint16(bits>>16) & 0x8000
	exp := int(bits>>23) & 0xff
	mant := bits & 0x7fffff
	switch {
	case exp == 0xff:
		return sign | 0x7c00, true
	case exp == 0 && mant == 0:
		return sign, true
	case exp == 0:
		return 0, false // single-precision subnormals are below half's range
	}
	e := exp - 127
	switch {
	case e >= -14 && e <= 15:
		if mant&0x1fff != 0 {
			return 0, false
		}
		return sign | uint16(e+15)<<10 | uint16(mant>>13), true
	case e >= -24 && e < -14:
		// A half subnormal is m·2^-24 with the leading one made explicit.
		full := 0x800000 | mant
		shift := uint(-1 - e)
		if full&(1<<shift-1) != 0 {
			return 0, false
		}
		return sign | uint16(full>>shift), true
	}
	return 0, false
}
