// Package blobstore is a content-addressed blob store on disk: the
// local CAS of hibuild (BLAKE2b-256), the vendored package trees it holds,
// and the SHA-256 store of a REAPI server.
package blobstore

import (
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync"

	"github.com/klauspost/compress/zstd"
)

// Store holds zstd-compressed blobs addressed by the digest its sum
// function computes (BLAKE2b-256 for HILANG's own stores, SHA-256 for a
// REAPI server's), as dir/xx/<hex>.zst. Nothing in it depends on where it
// lives, and every blob read is checked against its address.
type Store[H ~[32]byte] struct {
	dir string
	sum func([]byte) H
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

// Open is the store in dir addressed by sum. Opening creates nothing: the
// directory appears with the first blob put, so a reader of a store that
// was never written finds no blob.
func Open[H ~[32]byte](dir string, sum func([]byte) H) *Store[H] {
	return &Store[H]{dir: dir, sum: sum}
}

// Dir is the store's directory.
func (c *Store[H]) Dir() string { return c.dir }

func (c *Store[H]) blobPath(h H) string {
	s := hex.EncodeToString(h[:])
	return filepath.Join(c.dir, s[:2], s+".zst")
}

// Has reports whether the blob is stored.
func (c *Store[H]) Has(h H) (bool, error) {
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
func (c *Store[H]) Put(data []byte) (H, error) {
	h := c.sum(data)
	if ok, err := c.Has(h); err != nil || ok {
		return h, err
	}
	enc, _, err := codecs()
	if err != nil {
		return h, err
	}
	return h, WriteAtomic(c.blobPath(h), enc.EncodeAll(data, nil), 0o444)
}

// Get returns the blob addressed by h; a missing blob is fs.ErrNotExist.
// The bytes are checked against their address.
func (c *Store[H]) Get(h H) ([]byte, error) {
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
		return nil, fmt.Errorf("cas blob %x: %w", h[:], err)
	}
	if c.sum(data) != h {
		return nil, fmt.Errorf("cas blob %x is corrupt", h[:])
	}
	return data, nil
}

// WriteAtomic replaces path by data through a temporary file.
func WriteAtomic(path string, data []byte, perm os.FileMode) (err error) {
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
