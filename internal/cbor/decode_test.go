package cbor

import (
	"bytes"
	"encoding/hex"
	"math"
	"reflect"
	"testing"
)

// RFC 8949 Appendix A vectors for floats in preferred serialization.
func TestFloatsUseShortestExactEncoding(t *testing.T) {
	for _, tc := range []struct {
		f    float64
		want string
	}{
		{0.0, "f90000"},
		{math.Copysign(0, -1), "f98000"},
		{1.0, "f93c00"},
		{1.1, "fb3ff199999999999a"},
		{1.5, "f93e00"},
		{65504.0, "f97bff"},
		{100000.0, "fa47c35000"},
		{3.4028234663852886e+38, "fa7f7fffff"},
		{1.0e+300, "fb7e37e43c8800759c"},
		{5.960464477539063e-8, "f90001"},
		{0.00006103515625, "f90400"},
		{-4.0, "f9c400"},
		{-4.1, "fbc010666666666666"},
		{math.Inf(1), "f97c00"},
		{math.Inf(-1), "f9fc00"},
		{math.NaN(), "f97e00"},
	} {
		got := hex.EncodeToString(Encode(tc.f))
		if got != tc.want {
			t.Errorf("Encode(%v) = %s, want %s", tc.f, got, tc.want)
		}
		v, err := Decode(Encode(tc.f))
		if err != nil {
			t.Fatalf("Decode(%s): %v", got, err)
		}
		f := v.(float64)
		if math.IsNaN(tc.f) != math.IsNaN(f) || (!math.IsNaN(f) && math.Float64bits(f) != math.Float64bits(tc.f)) {
			t.Errorf("Decode(%s) = %v, want %v", got, f, tc.f)
		}
	}
}

// RFC 8949 Appendix A vectors for integers, including the 64-bit heads of
// negative integers below -2^32.
func TestIntegersUseShortestHead(t *testing.T) {
	for _, tc := range []struct {
		n    int64
		want string
	}{
		{0, "00"},
		{23, "17"},
		{24, "1818"},
		{1000000, "1a000f4240"},
		{1000000000000, "1b000000e8d4a51000"},
		{math.MaxInt64, "1b7fffffffffffffff"},
		{-1, "20"},
		{-1000, "3903e7"},
		{-1 << 32, "3affffffff"},
		{-1<<32 - 1, "3b0000000100000000"},
		{math.MinInt64, "3b7fffffffffffffff"},
	} {
		var e Encoder
		e.Int(tc.n)
		if got := hex.EncodeToString(e); got != tc.want {
			t.Errorf("Int(%d) = %s, want %s", tc.n, got, tc.want)
		}
		v, err := Decode(e)
		if err != nil {
			t.Fatalf("Decode(%x): %v", []byte(e), err)
		}
		if got, ok := v.(int64); ok && got != tc.n {
			t.Errorf("Decode(Int(%d)) = %d", tc.n, got)
		} else if u, ok := v.(uint64); ok && (tc.n < 0 || u != uint64(tc.n)) {
			t.Errorf("Decode(Int(%d)) = %d", tc.n, u)
		}
	}
}

func TestDecodeRoundTripsCanonicalMaps(t *testing.T) {
	type rec struct {
		Name  string
		Value float64
		Data  []byte
	}
	in := map[string]any{
		"z": uint64(1) << 40, "aa": int64(-5), "list": []any{true, false, nil, "x"},
		"rec": rec{Name: "n", Value: 0.5, Data: []byte{1, 2}},
	}
	wire := EncodeMaps(in)
	v, err := Decode(wire)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(EncodeMaps(v), wire) {
		t.Fatalf("re-encoding differs:\n%x\n%x", EncodeMaps(v), wire)
	}
	want := map[string]any{"Data": []byte{1, 2}, "Name": "n", "Value": 0.5}
	if !reflect.DeepEqual(v.(map[string]any)["rec"], want) {
		t.Fatalf("record decoded as %#v", v.(map[string]any)["rec"])
	}
}

func TestDecodeRejectsNonCanonicalInput(t *testing.T) {
	for name, wire := range map[string]string{
		"long head for small int": "1817",
		"unsorted keys":           "a2616201616101",
		"duplicate keys":          "a2616101616101",
		"double for a half":       "fb3ff0000000000000",
		"indefinite array":        "9f01ff",
		"trailing bytes":          "0101",
		"truncated string":        "6461",
		"tag":                     "c001",
		"non-text key":            "a10101",
	} {
		b, err := hex.DecodeString(wire)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Decode(b); err == nil {
			t.Errorf("%s: Decode(%s) accepted non-canonical input", name, wire)
		}
	}
}
