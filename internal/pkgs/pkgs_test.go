package pkgs_test

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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

	"hilang/internal/hash"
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
// geom requires util 1.1.0, an archive the returned server holds.
func packageWorkspace(t *testing.T) (ws string, srv *archiveServer, util []byte) {
	t.Helper()
	root := t.TempDir()
	srv = newArchiveServer(t)
	util = tarGz(t, "util-1.1.0", utilFiles)
	srv.serve("/util-1.1.0.tar.gz", util)
	ws = filepath.Join(root, "ws")
	writeTree(t, ws, map[string]string{
		"hi.pkg": `package(name = "app", version = "0.1.0")
require(name = "geom", version = "1.0.0", path = "../geom")
`,
		"app/main.hi": "module app::main where\n  import geom::shapes\n\n  total fn main : Int\n    = geom::shapes::area 3 4\n",
	})
	writeTree(t, filepath.Join(root, "geom"), map[string]string{
		"hi.pkg": fmt.Sprintf(`package(name = "geom", version = "1.0.0")
require(name = "util", version = "1.1.0", url = "%s/util-1.1.0.tar.gz", sha256 = "%s", strip_prefix = "util-1.1.0")
`, srv.URL, sha256Hex(util)),
		"geom/shapes.hi": "module geom::shapes where\n  import util::math\n\n  total fn area (w : Int) (h : Int) : Int\n    = util::math::mul w h + 1\n",
	})
	return ws, srv, util
}

// Fetched packages are checked at every step: an archive whose bytes
// differ from the manifest's SHA-256, a lockfile pin that differs from the
// fetched tree, and a vendored blob changed in the CAS all fail
// resolution.
func TestTamperDetection(t *testing.T) {
	ws, srv, util := packageWorkspace(t)
	ctx := context.Background()
	casDir := t.TempDir()
	store := pkgs.Store(casDir)
	g, err := pkgs.Resolve(ctx, ws, store, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	pins := g.Pins()

	// The host serves other bytes under the same URL.
	tampered := map[string]string{}
	for k, v := range utilFiles {
		tampered[k] = v
	}
	tampered["util/math.hi"] = strings.Replace(utilFiles["util/math.hi"], "a * b", "a + b", 1)
	srv.serve("/util-1.1.0.tar.gz", tarGz(t, "util-1.1.0", tampered))
	fresh := pkgs.Store(t.TempDir())
	if _, err := pkgs.Resolve(ctx, ws, fresh, pins, true); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("tampered archive: %v", err)
	}
	srv.serve("/util-1.1.0.tar.gz", util)

	// The lockfile pins another tree.
	bad := append([]pkgs.Pin(nil), pins...)
	for i := range bad {
		if bad[i].Name == "util" {
			bad[i].Digest = hash.Bytes([]byte("another tree"))
		}
	}
	if _, err := pkgs.Resolve(ctx, ws, fresh, bad, true); err == nil || !strings.Contains(err.Error(), "hi.lock pins") {
		t.Fatalf("tampered pin: %v", err)
	}

	// A vendored file blob is replaced in place by another valid blob.
	blobPath := func(dir string, data string) string {
		h := hash.Bytes([]byte(data)).String()
		return filepath.Join(dir, "cas", h[:2], h+".zst")
	}
	otherDir := t.TempDir()
	other := pkgs.Store(otherDir)
	if _, err := other.Put([]byte(tampered["util/math.hi"])); err != nil {
		t.Fatal(err)
	}
	dst := blobPath(casDir, utilFiles["util/math.hi"])
	data, err := os.ReadFile(blobPath(otherDir, tampered["util/math.hi"]))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dst, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := pkgs.Resolve(ctx, ws, store, pins, true); err == nil || !strings.Contains(err.Error(), "corrupt") {
		t.Fatalf("tampered CAS blob: %v", err)
	}
}

// Minimal version selection picks the highest version required of each
// package; requirements on another compatibility line, imports of
// packages a module's manifest does not require, and modules outside a
// package's namespace are errors.
func TestResolution(t *testing.T) {
	ctx := context.Background()
	pkg := func(name, version string, requires ...string) map[string]string {
		m := fmt.Sprintf("package(name = %q, version = %q)\n", name, version)
		for _, r := range requires {
			m += r + "\n"
		}
		return map[string]string{"hi.pkg": m, name + "/lib.hi": fmt.Sprintf("module %s::lib where\n  total fn one : Int\n    = 1\n", name)}
	}
	layout := func(t *testing.T, bRequiresC string) string {
		root := t.TempDir()
		writeTree(t, filepath.Join(root, "ws"), map[string]string{"hi.pkg": `package(name = "app", version = "1.0.0")
require(name = "a", version = "1.0.0", path = "../a")
require(name = "b", version = "1.0.0", path = "../b")
`})
		writeTree(t, filepath.Join(root, "a"), pkg("a", "1.0.0", `require(name = "c", version = "1.1.0", path = "../c11")`))
		writeTree(t, filepath.Join(root, "b"), pkg("b", "1.0.0", bRequiresC))
		writeTree(t, filepath.Join(root, "c11"), pkg("c", "1.1.0"))
		writeTree(t, filepath.Join(root, "c13"), pkg("c", "1.3.0"))
		writeTree(t, filepath.Join(root, "c20"), pkg("c", "2.0.0"))
		return filepath.Join(root, "ws")
	}
	store := pkgs.Store(t.TempDir())
	ws := layout(t, `require(name = "c", version = "1.3.0", path = "../c13")`)
	g, err := pkgs.Resolve(ctx, ws, store, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if c := g.Selected["c"]; c == nil || c.Version.String() != "1.3.0" {
		t.Fatalf("selected c %+v", c)
	}
	var read []string
	for _, p := range g.Pins() {
		read = append(read, fmt.Sprintf("%s@%s:%t", p.Name, p.Version, p.Selected))
	}
	if got := strings.Join(read, " "); got != "a@1.0.0:true b@1.0.0:true c@1.1.0:false c@1.3.0:true" {
		t.Fatalf("lock %s", got)
	}
	// c is a dependency of a and b, not of the workspace.
	if _, err := g.WorkspaceImports(map[string][]byte{"m.hi": []byte("module app::m where\n  import c::lib\n")}); err == nil ||
		!strings.Contains(err.Error(), "does not require package c") {
		t.Fatalf("import of an unrequired package: %v", err)
	}
	if _, err := g.WorkspaceImports(map[string][]byte{"m.hi": []byte("module a::m where\n")}); err == nil ||
		!strings.Contains(err.Error(), "belongs to package a") {
		t.Fatalf("workspace module in a package namespace: %v", err)
	}

	ws = layout(t, `require(name = "c", version = "2.0.0", path = "../c20")`)
	if _, err := pkgs.Resolve(ctx, ws, store, nil, true); err == nil || !strings.Contains(err.Error(), "incompatible versions") {
		t.Fatalf("incompatible requirements: %v", err)
	}

	ws = layout(t, `require(name = "c", version = "1.3.0", path = "../c13")`)
	writeTree(t, filepath.Join(ws, "..", "c13"), map[string]string{"c/bad.hi": "module other::bad where\n"})
	if _, err := pkgs.Resolve(ctx, ws, store, nil, true); err == nil || !strings.Contains(err.Error(), "declares module other::bad") {
		t.Fatalf("module outside its package: %v", err)
	}
}

// A git source is fetched at its pinned commit; a second resolution
// with the lock's pins and an empty CAS fetches the same tree.
func TestGitSource(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git is not installed")
	}
	root := t.TempDir()
	repo := filepath.Join(root, "repo")
	writeTree(t, repo, map[string]string{
		"hi.pkg":      `package(name = "bits", version = "0.2.0")` + "\n",
		"bits/ops.hi": "module bits::ops where\n  total fn low (x : Int) : Int\n    = x\n",
	})
	git := func(args ...string) string {
		cmd := exec.Command("git", append([]string{"-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.com"}, args...)...)
		cmd.Env = append(os.Environ(), "GIT_CONFIG_GLOBAL="+os.DevNull, "GIT_CONFIG_NOSYSTEM=1")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v: %s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	git("init", "-q")
	git("add", ".")
	git("commit", "-q", "-m", "bits 0.2.0")
	commit := git("rev-parse", "HEAD")
	writeTree(t, filepath.Join(root, "ws"), map[string]string{"hi.pkg": fmt.Sprintf(`package(name = "app", version = "1.0.0")
require(name = "bits", version = "0.2.0", git = "file://%s", commit = "%s")
`, repo, commit)})
	ws := filepath.Join(root, "ws")
	g, err := pkgs.Resolve(context.Background(), ws, pkgs.Store(t.TempDir()), nil, true)
	if err != nil {
		t.Fatal(err)
	}
	bits := g.Selected["bits"]
	if bits == nil || string(bits.Files["bits/ops.hi"]) == "" || bits.Source != "git:file://"+repo+"@"+commit {
		t.Fatalf("bits %+v", bits)
	}
	fresh := pkgs.Store(t.TempDir())
	again, err := pkgs.Resolve(context.Background(), ws, fresh, g.Pins(), true)
	if err != nil || again.Selected["bits"].Digest != bits.Digest {
		t.Fatalf("refetch: %v", err)
	}
}

// A source finds its workspace by the nearest manifest above it and
// resolves the packages offline: a fetched package hibuild has not
// vendored is an error naming hibuild; once vendored and pinned in
// hi.lock it resolves without the network, from a fetched tree held in
// memory and a local package's directory. A changed manifest is read
// again.
func TestDiscoverResolvesOffline(t *testing.T) {
	ws, srv, _ := packageWorkspace(t)
	src := filepath.Join(ws, "app", "main.hi")
	if _, err := pkgs.Discover(src); err == nil || !strings.Contains(err.Error(), "run hibuild") {
		t.Fatalf("discovery before hibuild fetched: %v", err)
	}
	if srv.requests.Load() != 0 {
		t.Fatal("discovery used the network")
	}
	g, err := pkgs.Resolve(context.Background(), ws, pkgs.Store(filepath.Join(ws, pkgs.DefaultCache)), nil, true)
	if err != nil {
		t.Fatal(err)
	}
	lock, err := json.Marshal(map[string]any{"version": pkgs.LockVersion, "packages": g.Pins()})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ws, pkgs.LockFile), lock, 0o644); err != nil {
		t.Fatal(err)
	}
	fetches := srv.requests.Load()
	w, err := pkgs.Discover(src)
	if err != nil {
		t.Fatal(err)
	}
	if w == nil || w.Dir != ws || srv.requests.Load() != fetches {
		t.Fatalf("discovered %+v, %d fetches", w, srv.requests.Load()-fetches)
	}
	roots := w.Graph.Roots()
	data, name, err := roots["util"].ReadFile("util", "util/math.hi")
	if err != nil || string(data) != utilFiles["util/math.hi"] || name != "@util//util/math.hi" {
		t.Fatalf("util root: %q %s %v", data, name, err)
	}
	if _, name, err := roots["geom"].ReadFile("geom", "geom/shapes.hi"); err != nil || name != filepath.Join(ws, "..", "geom", "geom", "shapes.hi") {
		t.Fatalf("geom root: %s %v", name, err)
	}
	if again, err := pkgs.Discover(src); err != nil || again != w {
		t.Fatalf("unchanged workspace resolved again: %v", err)
	}
	writeTree(t, ws, map[string]string{"hi.pkg": `package(name = "app", version = "0.1.0")` + "\n"})
	again, err := pkgs.Discover(src)
	if err != nil || again == w || len(again.Graph.Selected) != 0 {
		t.Fatalf("changed manifest: %+v %v", again, err)
	}
	if w, err := pkgs.Discover(filepath.Join(t.TempDir(), "x.hi")); err != nil || w != nil {
		t.Fatalf("source outside a workspace: %+v %v", w, err)
	}
}

// workspace(cache = …) names the workspace's store directory, relative to
// the workspace or absolute; without one it is .hicache. Discovery reads
// the packages vendored there, not the default directory.
func TestWorkspaceCacheSetting(t *testing.T) {
	ws, _, _ := packageWorkspace(t)
	if cache, err := pkgs.CachePath(ws); err != nil || cache != filepath.Join(ws, pkgs.DefaultCache) {
		t.Fatalf("default cache %s %v", cache, err)
	}
	writeTree(t, ws, map[string]string{"hi.pkg": `package(name = "app", version = "0.1.0")
require(name = "geom", version = "1.0.0", path = "../geom")
workspace(cache = "../shared")
`})
	cache, err := pkgs.CachePath(ws)
	if err != nil || cache != filepath.Join(filepath.Dir(ws), "shared") {
		t.Fatalf("relative cache %s %v", cache, err)
	}
	g, err := pkgs.Resolve(context.Background(), ws, pkgs.Store(cache), nil, true)
	if err != nil {
		t.Fatal(err)
	}
	lock, err := json.Marshal(map[string]any{"version": pkgs.LockVersion, "packages": g.Pins()})
	if err != nil {
		t.Fatal(err)
	}
	writeTree(t, ws, map[string]string{pkgs.LockFile: string(lock)})
	w, err := pkgs.Discover(filepath.Join(ws, "app", "main.hi"))
	if err != nil {
		t.Fatal(err)
	}
	if data, _, err := w.Graph.Roots()["util"].ReadFile("util", "util/math.hi"); err != nil || string(data) != utilFiles["util/math.hi"] {
		t.Fatalf("util from the configured cache: %q %v", data, err)
	}
	if _, err := os.Stat(filepath.Join(ws, pkgs.DefaultCache)); !os.IsNotExist(err) {
		t.Fatalf("the default cache was used: %v", err)
	}
	abs := t.TempDir()
	for text, want := range map[string]string{
		fmt.Sprintf("workspace(cache = %q)", abs):                  "",
		`workspace(cache = "")`:                                    "empty",
		`workspace(cache = "a")` + "\n" + `workspace(cache = "b")`: "twice",
	} {
		writeTree(t, ws, map[string]string{"hi.pkg": `package(name = "app", version = "0.1.0")` + "\n" + text + "\n"})
		cache, err := pkgs.CachePath(ws)
		if want == "" && (err != nil || cache != abs) || want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Fatalf("%s: %s %v", text, cache, err)
		}
	}
}
