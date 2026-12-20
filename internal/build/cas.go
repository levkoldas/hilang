package build

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"hilang/internal/blobstore"
	"hilang/internal/hash"
	"hilang/internal/pkgs"
)

// CAS is the local content-addressed store: blobs addressed by the
// BLAKE2b-256 of their bytes, stored zstd-compressed, plus the action
// cache mapping action keys to their results. Nothing in it depends on
// the workspace's location.
type CAS struct {
	*blobstore.Store[hash.Hash]
	dir string
}

// OpenCAS opens (creating) the store directory dir: the package store
// (pkgs.Store) is its CAS.
func OpenCAS(dir string) (*CAS, error) {
	if err := os.MkdirAll(filepath.Join(dir, "ac"), 0o755); err != nil {
		return nil, err
	}
	return &CAS{Store: pkgs.Store(dir), dir: dir}, nil
}

// OutputFile is one output of an executed action.
type OutputFile struct {
	Path       string    `json:"path"`
	Digest     hash.Hash `json:"digest"`
	Size       int64     `json:"size"`
	Executable bool      `json:"executable"`
}

// ActionRecord is the cached result of one action.
type ActionRecord struct {
	Outputs []OutputFile `json:"outputs"`
	// Solvers are the decision procedures the action's compilations used.
	Solvers []string `json:"solvers"`
}

func (c *CAS) actionPath(key hash.Hash) string {
	return filepath.Join(c.dir, "ac", key.String()+".json")
}

// GetAction returns the cached result of the action with key.
func (c *CAS) GetAction(key hash.Hash) (ActionRecord, bool, error) {
	var rec ActionRecord
	data, err := os.ReadFile(c.actionPath(key))
	if errors.Is(err, fs.ErrNotExist) {
		return rec, false, nil
	}
	if err != nil {
		return rec, false, err
	}
	if err := json.Unmarshal(data, &rec); err != nil {
		return rec, false, fmt.Errorf("action cache %s: %w", key, err)
	}
	return rec, true, nil
}

// PutAction records the result of the action with key.
func (c *CAS) PutAction(key hash.Hash, rec ActionRecord) error {
	data, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	return blobstore.WriteAtomic(c.actionPath(key), data, 0o644)
}
