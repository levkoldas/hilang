package cbor

import (
	"bytes"
	"strings"
	"testing"
)

func TestTypedTextMatchesGenericEncoding(t *testing.T) {
	for _, n := range []int{0, 1, 23, 24, 255, 256, 65535, 65536} {
		s := strings.Repeat("x", n)
		var out Encoder
		out.Text(s)
		if !bytes.Equal(out, Encode(s)) {
			t.Fatalf("typed text with %d bytes differs from the canonical encoding", n)
		}
	}
}

func TestTextMapKeysSortByEncodedBytes(t *testing.T) {
	type key string
	keys := []key{
		"z", "aa", "az",
		key(strings.Repeat("z", 23)), key(strings.Repeat("a", 24)),
		key(strings.Repeat("z", 255)), key(strings.Repeat("a", 256)),
	}
	m := make(map[key]int, len(keys))
	want := []byte{0xa7}
	for i, k := range keys {
		m[k] = i
		want = append(want, Encode(k)...)
		want = append(want, byte(i))
	}
	if got := Encode(m); !bytes.Equal(got, want) {
		t.Fatalf("encoded map keys do not follow wire order: got %x, want %x", got, want)
	}
	text := map[string]string{"aa": "long", "z": "short"}
	wantText := []byte("\xa2\x61z\x65short\x62aa\x64long")
	for _, value := range []any{text, &text} {
		if got := Encode(value); !bytes.Equal(got, wantText) {
			t.Fatalf("string map: got %x, want %x", got, wantText)
		}
	}
}

func TestRecordLayoutsPreserveBothWireOrders(t *testing.T) {
	type child struct {
		Z         uint64
		LongField string
	}
	type record struct {
		Renamed child `cbor:"alpha"`
		Z       bool
		Skipped uint64 `cbor:"-"`
		private uint64
	}
	v := &record{Renamed: child{Z: 4, LongField: "nested"}, Z: true, Skipped: 9, private: 12}
	var lexical Encoder
	lexical.Map(2)
	lexical.Text("Z")
	lexical.Bool(true)
	lexical.Text("alpha")
	lexical.Map(2)
	lexical.Text("LongField")
	lexical.Text("nested")
	lexical.Text("Z")
	lexical.Uint(4)
	maps := Encode(map[string]any{"Z": true, "alpha": map[string]any{"Z": uint64(4), "LongField": "nested"}})
	for range 2 {
		if got := EncodeMaps(v); !bytes.Equal(got, maps) {
			t.Fatalf("map order: got %x, want %x", got, maps)
		}
		if got := Encode(v); !bytes.Equal(got, lexical) {
			t.Fatalf("lexical order: got %x, want %x", got, lexical)
		}
	}
	for _, tc := range []struct {
		encode func(any) []byte
		item   []byte
	}{
		{Encode, lexical},
		{EncodeMaps, maps},
	} {
		want := append(append([]byte{0x82}, tc.item...), tc.item...)
		if got := tc.encode([]record{*v, *v}); !bytes.Equal(got, want) {
			t.Fatalf("record list: got %x, want %x", got, want)
		}
	}
}

func TestByteArrayListsKeepByteStrings(t *testing.T) {
	type digest [32]byte
	items := [2]digest{{1, 2, 3}, {4, 5}}
	var wire Encoder
	wire.Array(len(items))
	for i := range items {
		wire.ByteString(items[i][:])
	}
	for _, value := range []any{items[:], &items, items} {
		if got := Encode(value); !bytes.Equal(got, wire) {
			t.Fatalf("%T: got %x, want %x", value, got, wire)
		}
	}
	if got, want := Encode(make([][0]byte, 2)), []byte{0x82, 0x40, 0x40}; !bytes.Equal(got, want) {
		t.Fatalf("zero-width byte array list: got %x, want %x", got, want)
	}
}
