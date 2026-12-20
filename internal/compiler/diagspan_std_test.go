package compiler

import (
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/std"
)

// A diagnostic in an imported standard library module is located in its
// embedded source (std/list.hi), with a line and column, not only by the
// source's content hash.
func TestStdSpansAreLocated(t *testing.T) {
	src, ok := std.Source("std::list")
	if !ok {
		t.Fatal("std::list has no source")
	}
	at := strings.Index(string(src), "\n  ") + 3
	l := newLocator("main.hi", []byte("module main where\n"), hash.Bytes([]byte("module main where\n")))
	got := l.span(ir.Span{File: hash.Bytes(src), Lo: uint32(at), Hi: uint32(at + 1)})
	if got.File != "std/list.hi" || got.Line < 2 || got.Col != 3 {
		t.Fatalf("std span located at %+v", got)
	}
}
