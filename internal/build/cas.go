package build

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync"

	"github.com/klauspost/compress/zstd"

	"hilang/internal/hash"
)

// CAS is the local content-addressed store: blobs addressed by the
// BLAKE2b-256 of their bytes, stored zstd-compressed, plus the action
// cache mapping action keys to their results. Nothing in it depends on
// the workspace's location.
type CAS struct {
	dir string
}

var (
	zstdOnce sync.Once
	zstdEnc  *zstd.Encoder
	zstdDec  *zstd.Decoder
	zstdErr  error
)

func codecs() (*zstd.Encoder, *zstd.Decoder, error) {
	zstdOnce.Do(func() {
		zstdEnc, zstdErr = zstd.NewWriter(nil, zstd.WithEncoderLevel(zstd.SpeedDefault), zstd.WithEncoderConcurrency(1))
		if zstdErr == nil {
			zstdDec, zstdErr = zstd.NewReader(nil, zstd.WithDecoderConcurrency(1))
		}
	})
	return zstdEnc, zstdDec, zstdErr
}

// OpenCAS opens (creating) the store rooted at dir.
func OpenCAS(dir string) (*CAS, error) {
	for _, sub := range []string{"cas", "ac"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			return nil, err
		}
	}
	return &CAS{dir: dir}, nil
}

func (c *CAS) blobPath(h hash.Hash) string {
	s := h.String()
	return filepath.Join(c.dir, "cas", s[:2], s+".zst")
}

// Has reports whether the blob is stored.
func (c *CAS) Has(h hash.Hash) (bool, error) {
	_, err := os.Stat(c.blobPath(h))
	if err == nil {
		return true, nil
	}
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	return false, err
}

// Put stores data and returns its address.
func (c *CAS) Put(data []byte) (hash.Hash, error) {
	h := hash.Bytes(data)
	if ok, err := c.Has(h); err != nil || ok {
		return h, err
	}
	enc, _, err := codecs()
	if err != nil {
		return h, err
	}
	return h, writeAtomic(c.blobPath(h), enc.EncodeAll(data, nil), 0o444)
}

// Get returns the blob addressed by h; a missing blob is fs.ErrNotExist.
// The bytes are checked against their address.
func (c *CAS) Get(h hash.Hash) ([]byte, error) {
	compressed, err := os.ReadFile(c.blobPath(h))
	if err != nil {
		return nil, err
	}
	_, dec, err := codecs()
	if err != nil {
		return nil, err
	}
	data, err := dec.DecodeAll(compressed, nil)
	if err != nil {
		return nil, fmt.Errorf("cas blob %s: %w", h, err)
	}
	if hash.Bytes(data) != h {
		return nil, fmt.Errorf("cas blob %s is corrupt", h)
	}
	return data, nil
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
	return writeAtomic(c.actionPath(key), data, 0o644)
}

// writeAtomic replaces path by data through a temporary file.
func writeAtomic(path string, data []byte, perm os.FileMode) (err error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			os.Remove(tmp.Name())
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}
