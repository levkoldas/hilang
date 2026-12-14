package query

import (
	"bytes"
	"debug/elf"
	"errors"
	"os"
	"path/filepath"
	"sync"

	"hilang/internal/hash"
)

// ToolID identifies the running executable, for results a tool caches
// across processes: the hash of its Go build ID, which changes with every
// input of the build (sources, embedded files, toolchain, flags), or, for
// an executable without one, the hash of its bytes. It is computed once
// per process.
var ToolID = sync.OnceValues(func() (hash.Hash, error) {
	path, err := os.Executable()
	if err != nil {
		return hash.Hash{}, err
	}
	id, err := goBuildID(path)
	if err != nil {
		return hash.Hash{}, err
	}
	if id != nil {
		return hash.BytesParts([]byte("go-build-id"), id), nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return hash.Hash{}, err
	}
	return hash.BytesParts([]byte("executable"), data), nil
})

// goBuildID reads the Go build ID note (.note.go.buildid) of the ELF
// executable at path; it returns nil for an executable in another format
// or without the note.
func goBuildID(path string) ([]byte, error) {
	f, err := elf.Open(path)
	if err != nil {
		var format *elf.FormatError
		if errors.As(err, &format) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	s := f.Section(".note.go.buildid")
	if s == nil {
		return nil, nil
	}
	note, err := s.Data()
	if err != nil {
		return nil, err
	}
	// An ELF note: name size, descriptor size, type, then the name "Go"
	// padded to 4 bytes and the descriptor (the build ID).
	if len(note) < 16 {
		return nil, errors.New("query: truncated Go build ID note")
	}
	order := f.ByteOrder
	nameSize, descSize := order.Uint32(note[0:]), order.Uint32(note[4:])
	if nameSize != 4 || !bytes.Equal(note[12:16], []byte("Go\x00\x00")) || uint64(len(note)) < 16+uint64(descSize) {
		return nil, errors.New("query: malformed Go build ID note")
	}
	return note[16 : 16+descSize], nil
}

// ToolStore is the per-user store of results keyed by ToolID: the
// directory hilang under os.UserCacheDir ($XDG_CACHE_HOME or ~/.cache on
// Linux). A result there is a deterministic function of its key, which
// names the running compiler build (ToolKey), so a later process of the
// same build reuses it and another build never sees it. The store is nil
// when the user has no cache directory; results are then kept per process.
var ToolStore = sync.OnceValues(func() (*Store, error) {
	dir, err := os.UserCacheDir()
	if err != nil {
		return nil, nil
	}
	return NewStore(filepath.Join(dir, "hilang"))
})

// ToolKey is the ToolStore ref key of the result named by label and parts
// for the running compiler build.
func ToolKey(label string, parts ...[]byte) (hash.Hash, error) {
	tool, err := ToolID()
	if err != nil {
		return hash.Hash{}, err
	}
	return hash.BytesParts(append([][]byte{[]byte(label), tool[:]}, parts...)...), nil
}
