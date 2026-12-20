package lsp

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"hilang/internal/pkgs"
)

// writeFiles writes files (slash paths) under root.
func writeFiles(t *testing.T, root string, files map[string]string) {
	t.Helper()
	for name, text := range files {
		p := filepath.Join(root, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// The editor resolves a document's packages as hic does, from the nearest
// workspace manifest: an import from a required local package elaborates
// (hover shows its signature), and an import of a package the manifest
// does not require is an E.PACKAGES diagnostic.
func TestSessionResolvesWorkspacePackages(t *testing.T) {
	root := t.TempDir()
	files := map[string]string{
		"ws/hi.pkg":           "package(name = \"app\", version = \"0.1.0\")\nrequire(name = \"geom\", version = \"1.0.0\", path = \"../geom\")\n",
		"geom/hi.pkg":         "package(name = \"geom\", version = \"1.0.0\")\nrequire(name = \"util\", version = \"1.0.0\", path = \"../util\")\n",
		"geom/geom/shapes.hi": "module geom::shapes where\n  total fn area (w : Int) (h : Int) : Int\n    = w * h\n",
		"util/hi.pkg":         "package(name = \"util\", version = \"1.0.0\")\n",
		"util/util/math.hi":   "module util::math where\n  total fn one : Int\n    = 1\n",
	}
	writeFiles(t, root, files)
	good := "module app::main where\n  import geom::shapes\n\n  total fn main : Int\n    = geom::shapes::area 3 4\n"
	bad := "module app::other where\n  import util::math\n\n  total fn main : Int\n    = util::math::one\n"
	s := startSession(t, Options{Debounce: 5 * time.Millisecond})
	defer s.close()
	s.request("initialize", map[string]any{"rootUri": pathURI(filepath.Join(root, "ws"))})
	goodURI := pathURI(filepath.Join(root, "ws", "app", "main.hi"))
	s.open(goodURI, good)
	if diags := s.await("textDocument/publishDiagnostics")["diagnostics"].([]any); len(diags) != 0 {
		t.Fatalf("diagnostics of a document importing a required package: %v", diags)
	}
	line, col := find(t, good, "area", 0, 1)
	if h := hoverText(t, s.request("textDocument/hover", at(goodURI, line, col))); !strings.Contains(h, "geom::shapes::area") {
		t.Fatalf("hover on area: %s", h)
	}
	s.open(pathURI(filepath.Join(root, "ws", "app", "other.hi")), bad)
	diags := s.await("textDocument/publishDiagnostics")["diagnostics"].([]any)
	found := false
	for _, d := range diags {
		m := d.(map[string]any)
		found = found || (m["code"] == "E.PACKAGES" && strings.Contains(m["message"].(string), "does not require package util"))
	}
	if !found {
		t.Fatalf("diagnostics of an import of an unrequired package: %v", diags)
	}
}

// A fetched package's files exist only in the workspace's package store
// (here the directory its manifest's workspace() names): a definition in
// one is a hipkg URI, whose text workspace/textDocumentContent serves; the
// opened package document elaborates against its package's imports, and
// its own definitions are hipkg URIs too.
func TestFetchedPackageFilesAreVirtualDocuments(t *testing.T) {
	base := "module util::base where\n  total fn two : Int\n    = 2\n"
	math := "module util::math where\n  import util::base\n\n  total fn mul (a : Int) (b : Int) : Int\n    = a * b * util::base::two\n"
	var archive bytes.Buffer
	gz := gzip.NewWriter(&archive)
	tw := tar.NewWriter(gz)
	for _, f := range [][2]string{{"hi.pkg", "package(name = \"util\", version = \"1.0.0\")\n"}, {"util/base.hi", base}, {"util/math.hi", math}} {
		if err := tw.WriteHeader(&tar.Header{Name: "util/" + f[0], Typeflag: tar.TypeReg, Mode: 0o644, Size: int64(len(f[1]))}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(f[1])); err != nil {
			t.Fatal(err)
		}
	}
	if err := errors.Join(tw.Close(), gz.Close()); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.Write(archive.Bytes()) }))
	defer srv.Close()
	sum := sha256.Sum256(archive.Bytes())
	root := t.TempDir()
	ws := filepath.Join(root, "ws")
	main := "module app::main where\n  import util::math\n\n  total fn main : Int\n    = util::math::mul 3 4\n"
	writeFiles(t, ws, map[string]string{
		"hi.pkg": "package(name = \"app\", version = \"0.1.0\")\n" +
			"require(name = \"util\", version = \"1.0.0\", url = \"" + srv.URL + "/util.tar.gz\", sha256 = \"" + hex.EncodeToString(sum[:]) + "\", strip_prefix = \"util\")\n" +
			"workspace(cache = \"../store\")\n",
	})
	// Vendor and pin the package as hibuild does.
	g, err := pkgs.Resolve(context.Background(), ws, pkgs.Store(filepath.Join(root, "store")), nil, true)
	if err != nil {
		t.Fatal(err)
	}
	lock, err := json.Marshal(map[string]any{"version": pkgs.LockVersion, "packages": g.Pins()})
	if err != nil {
		t.Fatal(err)
	}
	writeFiles(t, ws, map[string]string{pkgs.LockFile: string(lock)})

	s := startSession(t, Options{Debounce: 5 * time.Millisecond})
	defer s.close()
	caps := s.request("initialize", map[string]any{"rootUri": pathURI(ws)}).(map[string]any)["capabilities"].(map[string]any)
	schemes, _ := caps["workspace"].(map[string]any)["textDocumentContent"].(map[string]any)["schemes"].([]any)
	if !slices.Contains(schemes, any(pkgScheme)) {
		t.Fatalf("textDocumentContent schemes %v", schemes)
	}
	mainURI := pathURI(filepath.Join(ws, "app", "main.hi"))
	s.open(mainURI, main)
	if diags := s.await("textDocument/publishDiagnostics")["diagnostics"].([]any); len(diags) != 0 {
		t.Fatalf("diagnostics of a document importing a fetched package: %v", diags)
	}
	defOf := func(uri, text, name string) location {
		t.Helper()
		line, col := find(t, text, name, 0, 0)
		raw, err := json.Marshal(s.request("textDocument/definition", at(uri, line, col)))
		var loc location
		if err != nil || json.Unmarshal(raw, &loc) != nil || loc.URI == "" {
			t.Fatalf("definition of %s: %s %v", name, raw, err)
		}
		return loc
	}
	mathLoc := defOf(mainURI, main, "mul")
	mathURI := mathLoc.URI
	if f, ok := parsePkgURI(mathURI); !ok || f != (pkgFile{workspace: ws, pkg: "util", rel: "util/math.hi"}) || mathLoc.Range.Start.Line != 3 {
		t.Fatalf("definition of mul: %+v", mathLoc)
	}
	content, _ := s.request("workspace/textDocumentContent", map[string]any{"uri": mathURI}).(map[string]any)
	if content["text"] != math {
		t.Fatalf("content of %s: %v", mathURI, content)
	}
	s.open(mathURI, math)
	if p := s.await("textDocument/publishDiagnostics"); p["uri"] != mathURI || len(p["diagnostics"].([]any)) != 0 {
		t.Fatalf("diagnostics of the package document: %v", p)
	}
	if baseLoc := defOf(mathURI, math, "two"); baseLoc.URI != (pkgFile{workspace: ws, pkg: "util", rel: "util/base.hi"}).uri() || baseLoc.Range.Start.Line != 1 {
		t.Fatalf("definition of two: %+v", baseLoc)
	}
	if _, e := s.call("workspace/textDocumentContent", map[string]any{"uri": mainURI}); e == nil || e["code"] != float64(codeInvalidParams) {
		t.Fatalf("content of a file URI: %v", e)
	}
}
