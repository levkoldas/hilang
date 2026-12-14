package syntax

import (
	"bytes"
	"encoding/json"
	"errors"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

func TestCSTEncodingMatchesJSON(t *testing.T) {
	src := []byte("module example where\n  total fn show : String = \"a<&>λ\"\n")
	file, err := Parse(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	file.Comments = []Comment{{Text: "<tag>&\u2028\u2029\xff"}}
	file.Directives = []Directive{{Name: "opt", Args: []string{"4"}}}
	file.Attributes = []Attribute{{Name: "attr"}}
	file.ProofNotes = []string{"note"}
	file.Spans = append(file.Spans,
		ir.Span{File: hash.Bytes([]byte("other source")), Lo: 1 << 24, Hi: 1<<32 - 1},
		ir.Span{},
	)
	for _, tc := range []struct {
		name string
		file *File
	}{
		{"nil slices", &File{}},
		{"empty slices", &File{Spans: []ir.Span{}, Source: []byte{}, Decls: []Decl{}}},
		{"parsed and mixed spans", file},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body, err := json.Marshal(tc.file)
			if err != nil {
				t.Fatal(err)
			}
			want := append([]byte(cstMagic), body...)
			data, err := Encode(tc.file)
			if err != nil || !bytes.Equal(data, want) {
				t.Fatalf("CST bytes differ from the legacy JSON encoding: %v", err)
			}
			digest, err := ContentHash(tc.file)
			if err != nil || digest != hash.Bytes(want) {
				t.Fatalf("CST digest mismatch: %s, %v", digest, err)
			}
			if _, err := ContentHash(&File{Source: []byte("overwrite scratch")}); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(data, want) {
				t.Fatal("encoding bytes changed after subsequent hashes")
			}
		})
	}
}

func TestCSTEncodingRejectsCyclicTrees(t *testing.T) {
	file := &File{}
	// A recursive layout block is legal, but a cycle cannot be encoded.
	file.Decls = []Decl{{}}
	file.Decls[0].Where = file.Decls
	var unsupported *json.UnsupportedValueError
	if data, err := Encode(file); data != nil || !errors.As(err, &unsupported) {
		t.Fatalf("cyclic CST: got %d bytes, %v", len(data), err)
	}
}
