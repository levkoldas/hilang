package build_test

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"hilang/internal/build"
	"hilang/internal/compiler"
	"hilang/internal/pkgs"
)

// writeTree writes files (slash paths) under dir.
func writeTree(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for name, text := range files {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// tarGz is a gzip-compressed tar of files under directory prefix.
func tarGz(t *testing.T, prefix string, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	if err := tw.WriteHeader(&tar.Header{Name: prefix + "/", Typeflag: tar.TypeDir, Mode: 0o755}); err != nil {
		t.Fatal(err)
	}
	for _, name := range sortedKeys(files) {
		if err := tw.WriteHeader(&tar.Header{Name: prefix + "/" + name, Typeflag: tar.TypeReg, Mode: 0o644, Size: int64(len(files[name]))}); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(files[name])); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func sortedKeys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// archiveServer serves archives by path and counts the requests.
type archiveServer struct {
	*httptest.Server
	mu       sync.Mutex
	archives map[string][]byte
	requests atomic.Int64
}

func newArchiveServer(t *testing.T) *archiveServer {
	s := &archiveServer{archives: map[string][]byte{}}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.requests.Add(1)
		s.mu.Lock()
		data, ok := s.archives[r.URL.Path]
		s.mu.Unlock()
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write(data)
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *archiveServer) serve(path string, data []byte) {
	s.mu.Lock()
	s.archives[path] = data
	s.mu.Unlock()
}

var utilFiles = map[string]string{
	"hi.pkg": `package(name = "util", version = "1.1.0")` + "\n",
	"util/math.hi": `module util::math where
  total fn mul (a : Int) (b : Int) : Int
    = a * b
`,
}

// packageWorkspace lays out a workspace requiring package geom by path;
// geom requires util 1.1.0, an archive the returned server holds, and
// provides the BUILD macro geom_binary.
func packageWorkspace(t *testing.T) (ws string, srv *archiveServer) {
	t.Helper()
	root := t.TempDir()
	srv = newArchiveServer(t)
	util := tarGz(t, "util-1.1.0", utilFiles)
	srv.serve("/util-1.1.0.tar.gz", util)
	ws = filepath.Join(root, "ws")
	writeTree(t, ws, map[string]string{
		"hi.pkg": `package(name = "app", version = "0.1.0")
require(name = "geom", version = "1.0.0", path = "../geom")
`,
		"BUILD.hi": `load("@geom//rules:defs.bzl", "geom_binary")
geom_binary(name = "tool", srcs = ["main.hi"])
`,
		"main.hi": `module app::main where
  import geom::shapes

  total fn main : Int
    = geom::shapes::area 3 4
`,
	})
	writeTree(t, filepath.Join(root, "geom"), map[string]string{
		"hi.pkg": fmt.Sprintf(`package(name = "geom", version = "1.0.0")
require(name = "util", version = "1.1.0", url = "%s/util-1.1.0.tar.gz", sha256 = "%s", strip_prefix = "util-1.1.0")
`, srv.URL, sha256Hex(util)),
		"rules/defs.bzl": `load("@std//rules:hi.bzl", "hi_binary")

def geom_binary(name, srcs):
    hi_binary(name = name, srcs = srcs, opt = 1, solver = "kernel")
`,
		"geom/shapes.hi": `module geom::shapes where
  import util::math

  total fn area (w : Int) (h : Int) : Int
    = util::math::mul w h + 1
`,
	})
	return ws, srv
}

func readLock(t *testing.T, ws string) build.Lockfile {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(ws, "hi.lock"))
	if err != nil {
		t.Fatal(err)
	}
	var l build.Lockfile
	if err := json.Unmarshal(data, &l); err != nil {
		t.Fatal(err)
	}
	return l
}

// A workspace builds a binary against a path package and that package's
// archive dependency, with the BUILD macro loaded from the package
// (@geom//rules:defs.bzl). hi.lock pins both packages; a rebuild takes the
// archive from the CAS without fetching, and the lock verifies.
func TestPackagesBuildWithLockfileAndTransitiveDependency(t *testing.T) {
	ws, srv := packageWorkspace(t)
	hic := hicLink(t)
	opt := build.Options{ConfigPath: filepath.Join(ws, "BUILD.hi"), Hic: hic, Sandbox: "none", Lock: true}
	rep, err := build.Run(context.Background(), opt)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	if got := statuses(rep); got["tool"] != "executed" {
		t.Fatalf("statuses %v", got)
	}
	err = exec.Command(filepath.Join(ws, "tool")).Run()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 13 {
		t.Fatalf("tool did not exit 3*4+1: %v", err)
	}
	lock := readLock(t, ws)
	byName := map[string]pkgs.Pin{}
	for _, p := range lock.Packages {
		byName[p.Name] = p
	}
	geom, util110 := byName["geom"], byName["util"]
	if len(lock.Packages) != 2 || !geom.Selected || !util110.Selected || geom.Source != "path:../geom" ||
		util110.Version != "1.1.0" || !strings.HasPrefix(util110.Source, "archive:"+srv.URL) ||
		strings.Join(geom.Requires, ",") != "util" {
		t.Fatalf("hi.lock packages %+v", lock.Packages)
	}
	fetches := srv.requests.Load()
	if fetches != 1 {
		t.Fatalf("%d archive fetches, want 1", fetches)
	}

	// Pinned and vendored: no fetch, every action cached.
	opt.Lock = false
	rep, err = build.Run(context.Background(), opt)
	if err != nil {
		t.Fatalf("rebuild: %v", err)
	}
	if rep.Cached != 1 || srv.requests.Load() != fetches {
		t.Fatalf("rebuild: cached %d, %d fetches", rep.Cached, srv.requests.Load()-fetches)
	}
	opt.VerifyLock = true
	if rep, err = build.Run(context.Background(), opt); err != nil {
		t.Fatalf("lock verification: %v", err)
	}
	key := rep.Actions[0].Key

	// A changed dependency changes the binary's action key (geom's module
	// is one of its inputs) and the lock.
	shapes := filepath.Join(ws, "..", "geom", "geom", "shapes.hi")
	text, err := os.ReadFile(shapes)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(shapes, bytes.Replace(text, []byte("+ 1"), []byte("+ 2"), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	rep, err = build.Run(context.Background(), opt)
	if err == nil || !strings.Contains(err.Error(), "hi.lock does not match") {
		t.Fatalf("verify-lock after a dependency changed: %v", err)
	}
	if a := rep.Actions[0]; a.Status != "executed" || a.Key == key {
		t.Fatalf("after a dependency changed the binary was %s under key %s (before %s)", a.Status, a.Key, key)
	}
	if err := exec.Command(filepath.Join(ws, "tool")).Run(); !errors.As(err, &exit) || exit.ExitCode() != 14 {
		t.Fatalf("rebuilt tool did not exit 3*4+2: %v", err)
	}
}

// The store directory is the workspace manifest's workspace(cache = …):
// hibuild keeps its CAS and provenance there and vendors the fetched
// archive into it, and the import search hic and hils use resolves that
// package from it offline.
func TestWorkspaceCacheIsSharedByHibuildAndDiscovery(t *testing.T) {
	ws, srv := packageWorkspace(t)
	writeTree(t, ws, map[string]string{"hi.pkg": `package(name = "app", version = "0.1.0")
require(name = "geom", version = "1.0.0", path = "../geom")
workspace(cache = "../shared")
`})
	rep, err := build.Run(context.Background(), build.Options{ConfigPath: filepath.Join(ws, "BUILD.hi"), Hic: hicLink(t), Sandbox: "none", Lock: true})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	shared := filepath.Join(filepath.Dir(ws), "shared")
	if p := rep.Actions[0].Provenance; !strings.HasPrefix(p, shared+string(filepath.Separator)) {
		t.Fatalf("provenance %s outside the configured cache %s", p, shared)
	}
	if _, err := os.Stat(filepath.Join(ws, pkgs.DefaultCache)); !os.IsNotExist(err) {
		t.Fatalf("hibuild used the default cache: %v", err)
	}
	fetches := srv.requests.Load()
	main := filepath.Join(ws, "main.hi")
	im, err := compiler.DiscoverImports(main, nil)
	if err != nil {
		t.Fatal(err)
	}
	src, err := compiler.ModuleResolver(im, nil)("util::math")
	if err != nil || string(src) != utilFiles["util/math.hi"] || srv.requests.Load() != fetches {
		t.Fatalf("util::math from the configured cache: %q %v (%d fetches)", src, err, srv.requests.Load()-fetches)
	}
}
