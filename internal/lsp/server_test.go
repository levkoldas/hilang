package lsp

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
)

func frame(body string) string {
	return fmt.Sprintf("Content-Length: %d\r\n\r\n%s", len(body), body)
}

func TestLSPServerInitializeShutdown(t *testing.T) {
	in := strings.Join([]string{
		frame(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`),
		frame(`{"jsonrpc":"2.0","method":"initialized","params":{}}`),
		frame(`{"jsonrpc":"2.0","id":2,"method":"shutdown","params":null}`),
		frame(`{"jsonrpc":"2.0","method":"exit","params":null}`),
	}, "")
	server, err := New(Options{Stdio: true})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := server.Serve(strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "capabilities") {
		t.Fatalf("no initialize response: %s", out.String())
	}
	if !strings.Contains(out.String(), `{"jsonrpc":"2.0","id":2,"result":null}`) {
		t.Fatalf("shutdown response lacks a null result: %s", out.String())
	}
	if strings.Contains(out.String(), `"delta"`) {
		t.Fatalf("advertises semantic token deltas it does not implement: %s", out.String())
	}
}

// Columns count UTF-16 code units: λ is one unit, 🙂 two.
func TestPositionsAreUTF16CodeUnits(t *testing.T) {
	text := "ab\nλ🙂x = 1\n"
	x := strings.IndexByte(text, 'x')
	if got := offsetPosition(text, x); got != (position{Line: 1, Character: 3}) {
		t.Fatalf("offsetPosition(x) = %+v, want line 1 character 3", got)
	}
	if got := positionOffset(text, position{Line: 1, Character: 3}); got != x {
		t.Fatalf("positionOffset(1:3) = %d, want %d", got, x)
	}
	// The middle of the surrogate pair is not a character boundary.
	if got := positionOffset(text, position{Line: 1, Character: 2}); got != strings.Index(text, "🙂") {
		t.Fatalf("positionOffset inside a surrogate pair = %d", got)
	}
	if got := wordAt(text, position{Line: 1, Character: 3}); got != "x" {
		t.Fatalf("wordAt(1:3) = %q, want x", got)
	}
}
