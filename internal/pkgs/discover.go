package pkgs

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync"

	"hilang/internal/blobstore"
	"hilang/internal/hash"
)

const (
	// LockFile is the lockfile beside a workspace's manifest.
	LockFile = "hi.lock"
	// DefaultCache is the store directory of a workspace whose manifest
	// names none (workspace(cache = …)).
	DefaultCache = ".hicache"
	// LockVersion is the hi.lock format.
	LockVersion = 2
)

// CachePath is the store directory of the workspace directory workspace:
// the cache its manifest's workspace() names, relative to the workspace
// unless absolute, or workspace/.hicache.
func CachePath(workspace string) (string, error) {
	src, err := os.ReadFile(filepath.Join(workspace, ManifestFile))
	if errors.Is(err, fs.ErrNotExist) {
		return filepath.Join(workspace, DefaultCache), nil
	}
	if err != nil {
		return "", err
	}
	m, err := ParseManifest(ManifestFile, src)
	if err != nil {
		return "", err
	}
	switch {
	case m.Cache == "":
		return filepath.Join(workspace, DefaultCache), nil
	case filepath.IsAbs(m.Cache):
		return filepath.Clean(m.Cache), nil
	}
	return filepath.Join(workspace, m.Cache), nil
}

// Store is the package store in the store directory cache: its CAS,
// where hibuild vendors the fetched package trees.
func Store(cache string) *blobstore.Store[hash.Hash] {
	return blobstore.Open(filepath.Join(cache, "cas"), hash.Bytes)
}

// ReadPins are the package pins of the lockfile at path; none when there
// is no lockfile. A lockfile of another version is an error unless the
// caller rewrites it (rewrite), when it pins nothing.
func ReadPins(path string, rewrite bool) ([]Pin, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var l struct {
		Version  int   `json:"version"`
		Packages []Pin `json:"packages"`
	}
	if err := json.Unmarshal(data, &l); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if l.Version != LockVersion {
		if rewrite {
			return nil, nil
		}
		return nil, fmt.Errorf("%s is version %d, this toolchain reads version %d: rewrite it with hibuild --lock", path, l.Version, LockVersion)
	}
	return l.Packages, nil
}

// Workspace is a discovered workspace: the directory holding the nearest
// manifest and its resolved packages.
type Workspace struct {
	Dir   string
	Graph *Graph
}

// discovered caches resolutions by workspace directory; an entry is used
// while every local file it read is unchanged (the vendored trees are
// immutable by their digests).
var discovered sync.Map // dir → *Workspace

// Discover finds the workspace of the source at path — the nearest
// directory at or above path's directory holding a manifest, as go and
// cargo find theirs — and resolves its packages offline from hi.lock and
// the workspace's package store: a package hibuild has not fetched is an
// error telling the user to run it. A source outside every workspace has
// none (nil).
func Discover(path string) (*Workspace, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	dir := filepath.Dir(abs)
	for {
		if info, err := os.Stat(filepath.Join(dir, ManifestFile)); err == nil && info.Mode().IsRegular() {
			break
		} else if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return nil, err
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return nil, nil
		}
		dir = parent
	}
	if v, ok := discovered.Load(dir); ok {
		if w := v.(*Workspace); w.Graph.current() {
			return w, nil
		}
	}
	lock := filepath.Join(dir, LockFile)
	pins, err := ReadPins(lock, false)
	if err != nil {
		return nil, err
	}
	cache, err := CachePath(dir)
	if err != nil {
		return nil, fmt.Errorf("workspace %s: %w", dir, err)
	}
	g, err := Resolve(context.Background(), dir, Store(cache), pins, false)
	if err != nil {
		return nil, fmt.Errorf("workspace %s: %w", dir, err)
	}
	g.stamp(lock)
	w := &Workspace{Dir: dir, Graph: g}
	discovered.Store(dir, w)
	return w, nil
}
