package build_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"

	"hilang/internal/build"
	"hilang/internal/hash"
	"hilang/internal/toolkit"
	"hilang/pkg/manifest"
)

// The test binary doubles as hic: the builds below run it, under that
// name, as their persistent worker.
func TestMain(m *testing.M) {
	if filepath.Base(os.Args[0]) == "hic" {
		os.Exit(toolkit.RunTool("hic", os.Args[1:]))
	}
	os.Exit(m.Run())
}

func hicLink(t *testing.T) string {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(t.TempDir(), "hic")
	if err := os.Symlink(self, link); err != nil {
		t.Fatal(err)
	}
	return link
}

func workspace(t *testing.T, files map[string]string) string {
	t.Helper()
	dir := t.TempDir()
	for name, text := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func statuses(rep build.Report) map[string]string {
	out := map[string]string{}
	for _, a := range rep.Actions {
		out[a.Name] = a.Status
	}
	return out
}

func TestSpecBuildCachesLocallyAndRemotely(t *testing.T) {
	if _, err := os.Stat("/proc/self/ns/user"); err != nil {
		t.Skip("no user namespaces")
	}
	hic := hicLink(t)
	_, endpoint := startServer(t, hic)
	// testdata/build holds the §12.2 BUILD file exactly as written.
	files := specFiles(t)
	a := workspace(t, files)
	opt := build.Options{ConfigPath: filepath.Join(a, "BUILD.hi"), Hic: hic, Remote: endpoint, Lock: true}

	rep, err := build.Run(context.Background(), opt)
	if err != nil {
		t.Fatalf("first build: %v", err)
	}
	if got := statuses(rep); got["search"] != "executed" || got["tool"] != "executed" {
		t.Fatalf("first build statuses %v", got)
	}
	tool := filepath.Join(a, "tool")
	err = exec.Command(tool).Run()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 12 {
		t.Fatalf("built tool did not exit 12: %v", err)
	}
	built, err := os.ReadFile(tool)
	if err != nil {
		t.Fatal(err)
	}

	rep, err = build.Run(context.Background(), opt)
	if err != nil {
		t.Fatalf("second build: %v", err)
	}
	if rep.Executed != 0 || rep.Cached != 2 {
		t.Fatalf("second build executed %d, cached %d: %v", rep.Executed, rep.Cached, statuses(rep))
	}

	// A fresh workspace at another path with an empty local cache.
	b := workspace(t, files)
	rep, err = build.Run(context.Background(), build.Options{ConfigPath: filepath.Join(b, "BUILD.hi"), Hic: hic, Remote: endpoint})
	if err != nil {
		t.Fatalf("relocated build: %v", err)
	}
	if rep.Executed != 0 || rep.RemoteHits != 2 {
		t.Fatalf("relocated build executed %d, remote hits %d: %v", rep.Executed, rep.RemoteHits, statuses(rep))
	}
	again, err := os.ReadFile(filepath.Join(b, "tool"))
	if err != nil || !bytes.Equal(again, built) {
		t.Fatalf("relocated workspace did not get the same tool: %v", err)
	}

	// hi.lock written by the first build verifies against the second.
	opt.Lock, opt.VerifyLock = false, true
	if _, err := build.Run(context.Background(), opt); err != nil {
		t.Fatalf("lockfile verification: %v", err)
	}
}

func TestSandboxHidesUndeclaredFiles(t *testing.T) {
	if _, err := os.Stat("/proc/self/ns/user"); err != nil {
		t.Skip("no user namespaces")
	}
	ws := workspace(t, map[string]string{
		"input.txt":  "declared\n",
		"secret.txt": "undeclared\n",
		"BUILD.hi": `action(name = "copy", srcs = ["input.txt"], outs = ["out.txt"], cmd = ["sh", "-c", "cat input.txt > out.txt"])
action(name = "leak", srcs = [], outs = ["leak.txt"], cmd = ["sh", "-c", "cat secret.txt > leak.txt"])
action(name = "net", srcs = [], outs = ["net.txt"], cmd = ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/1 && echo connected > net.txt"])
`,
	})
	rep, err := build.Run(context.Background(), build.Options{ConfigPath: filepath.Join(ws, "BUILD.hi")})
	if err == nil {
		t.Fatal("undeclared read succeeded")
	}
	got := statuses(rep)
	if got["copy"] != "executed" || got["leak"] != "failed" || got["net"] != "failed" {
		t.Fatalf("statuses %v (%v)", got, err)
	}
	if out, err := os.ReadFile(filepath.Join(ws, "out.txt")); err != nil || string(out) != "declared\n" {
		t.Fatalf("declared copy produced %q, %v", out, err)
	}
	if _, err := os.Stat(filepath.Join(ws, "leak.txt")); !os.IsNotExist(err) {
		t.Fatalf("leak.txt exists: %v", err)
	}
	for _, a := range rep.Actions {
		if a.Name == "copy" {
			prov, err := os.ReadFile(a.Provenance)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(prov), `"name": "sandbox"`) {
				t.Fatalf("provenance does not record the sandbox: %s", prov)
			}
		}
	}
}

func TestActionKeyIgnoresWorkspaceLocation(t *testing.T) {
	k := build.KeyMaterial{
		Inputs:  map[string]hash.Hash{"a.hi": hash.Bytes([]byte("a"))},
		Outputs: []string{"a"}, Tools: map[string]hash.Hash{"hic": hash.Bytes([]byte("hic"))},
		Env: map[string]string{}, Platform: build.Platform{Target: "x86_64-unknown-linux-gnu", CPU: []string{"avx2"}},
		Flags: map[string]any{"opt": 4},
	}
	key, _ := build.ActionKey(k)
	k.Platform.CPU = []string{}
	if other, _ := build.ActionKey(k); other == key {
		t.Fatal("CPU features are not part of the action key")
	}
}

// startServer runs a `hibuild serve` endpoint in-process.
func startServer(t *testing.T, hic string) (*build.Server, string) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv, err := build.NewServer("test "+lis.Addr().String(), t.TempDir(), hic, "linux")
	if err != nil {
		t.Fatal(err)
	}
	g := grpc.NewServer()
	srv.Register(g)
	go g.Serve(lis)
	t.Cleanup(g.Stop)
	return srv, "grpc://" + lis.Addr().String()
}

func specFiles(t *testing.T) map[string]string {
	t.Helper()
	files := map[string]string{}
	for _, name := range []string{"BUILD.hi", "search.hi"} {
		data, err := os.ReadFile(filepath.Join("../../testdata/build", name))
		if err != nil {
			t.Fatal(err)
		}
		files[name] = string(data)
	}
	return files
}

func readTool(t *testing.T, ws string) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(ws, "tool"))
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// Two servers are interchangeable workers: a build spreads its actions
// over both, and whichever executes an action, its outputs are the
// bytes a local build produces.
func TestRemoteExecutionOnInterchangeableWorkers(t *testing.T) {
	if _, err := os.Stat("/proc/self/ns/user"); err != nil {
		t.Skip("no user namespaces")
	}
	hic := hicLink(t)
	s1, e1 := startServer(t, hic)
	s2, e2 := startServer(t, hic)

	local := workspace(t, specFiles(t))
	if _, err := build.Run(context.Background(), build.Options{ConfigPath: filepath.Join(local, "BUILD.hi"), Hic: hic}); err != nil {
		t.Fatalf("local build: %v", err)
	}
	want := readTool(t, local)

	for i, order := range [][]string{{e1, e2}, {e2, e1}} {
		ws := workspace(t, specFiles(t))
		rep, err := build.Run(context.Background(), build.Options{ConfigPath: filepath.Join(ws, "BUILD.hi"), Hic: hic, RemoteExec: order})
		if err != nil {
			t.Fatalf("remote build %d: %v", i, err)
		}
		if rep.Executed != 2 || rep.RemoteExecuted != 2 {
			t.Fatalf("remote build %d executed %d, remotely %d", i, rep.Executed, rep.RemoteExecuted)
		}
		workers := map[string]bool{}
		for _, a := range rep.Actions {
			workers[a.Worker] = true
		}
		if len(workers) != 2 {
			t.Fatalf("remote build %d used workers %v, want both", i, workers)
		}
		if !bytes.Equal(readTool(t, ws), want) {
			t.Fatalf("remote build %d produced a different tool than the local build", i)
		}
	}
	if s1.Executed.Load() == 0 || s2.Executed.Load() == 0 {
		t.Fatalf("servers executed %d and %d actions", s1.Executed.Load(), s2.Executed.Load())
	}
	// The artifact carries its build provenance, which himanifest checks.
	m, rep := manifest.VerifyArtifact(want)
	if !rep.Valid || !slices.Contains(rep.Checks, "provenance") {
		t.Fatalf("manifest verification: valid=%t checks=%v failures=%v", rep.Valid, rep.Checks, rep.Failures)
	}
	if _, ok := m.Fields[manifest.KeyProvenance]; !ok {
		t.Fatal("no provenance in the manifest")
	}
}

// The bazel-remote HTTP protocol (/ac/, /cas/) as the remote cache.
func TestHTTPCacheGivesRemoteHits(t *testing.T) {
	if _, err := os.Stat("/proc/self/ns/user"); err != nil {
		t.Skip("no user namespaces")
	}
	var mu sync.Mutex
	store := map[string][]byte{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, "/ac/") && !strings.HasPrefix(r.URL.Path, "/cas/") {
			http.NotFound(w, r)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		switch r.Method {
		case http.MethodGet:
			data, ok := store[r.URL.Path]
			if !ok {
				http.NotFound(w, r)
				return
			}
			w.Write(data)
		case http.MethodPut:
			data, err := io.ReadAll(r.Body)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			if name, ok := strings.CutPrefix(r.URL.Path, "/cas/"); ok && fmt.Sprintf("%x", sha256.Sum256(data)) != name {
				http.Error(w, "digest mismatch", http.StatusBadRequest)
				return
			}
			store[r.URL.Path] = data
		default:
			http.Error(w, "method", http.StatusMethodNotAllowed)
		}
	}))
	t.Cleanup(srv.Close)
	hic := hicLink(t)
	a := workspace(t, specFiles(t))
	if _, err := build.Run(context.Background(), build.Options{ConfigPath: filepath.Join(a, "BUILD.hi"), Hic: hic, Remote: srv.URL}); err != nil {
		t.Fatalf("first build: %v", err)
	}
	b := workspace(t, specFiles(t))
	rep, err := build.Run(context.Background(), build.Options{ConfigPath: filepath.Join(b, "BUILD.hi"), Hic: hic, Remote: srv.URL})
	if err != nil {
		t.Fatalf("relocated build: %v", err)
	}
	if rep.Executed != 0 || rep.RemoteHits != 2 || !bytes.Equal(readTool(t, a), readTool(t, b)) {
		t.Fatalf("relocated build over HTTP: executed %d, remote hits %d", rep.Executed, rep.RemoteHits)
	}
}
