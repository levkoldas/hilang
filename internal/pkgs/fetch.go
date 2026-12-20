package pkgs

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"strings"
)

// maxArchive bounds a fetched package archive and its extracted tree.
const maxArchive = 1 << 30

// fetchArchive downloads an HTTP(S) archive, checks it against its pinned
// SHA-256 and extracts its regular files, keeping those under strip (a
// directory inside the archive) relative to it.
func fetchArchive(ctx context.Context, url, sha string, strip string) (map[string][]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetch %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("fetch %s: %s", url, resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxArchive+1))
	if err != nil {
		return nil, fmt.Errorf("fetch %s: %w", url, err)
	}
	if len(data) > maxArchive {
		return nil, fmt.Errorf("fetch %s: archive exceeds %d bytes", url, maxArchive)
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != sha {
		return nil, fmt.Errorf("archive %s has SHA-256 %s, but the manifest pins %s", url, got, sha)
	}
	files, err := extractArchive(data)
	if err != nil {
		return nil, fmt.Errorf("archive %s: %w", url, err)
	}
	return stripPrefix(files, strip)
}

// extractArchive reads a tar, gzip-compressed tar or zip archive (told
// apart by their magic numbers): its regular files by path. Links and
// device files are errors; directories are implied by the files.
func extractArchive(data []byte) (map[string][]byte, error) {
	files := map[string][]byte{}
	total := 0
	add := func(name string, r io.Reader) error {
		name = strings.TrimPrefix(path.Clean("/"+name), "/")
		if name == "" || !filepath.IsLocal(name) {
			return fmt.Errorf("entry %q is outside the archive", name)
		}
		if _, dup := files[name]; dup {
			return fmt.Errorf("entry %s appears twice", name)
		}
		b, err := io.ReadAll(io.LimitReader(r, int64(maxArchive-total)+1))
		if err != nil {
			return fmt.Errorf("entry %s: %w", name, err)
		}
		if total += len(b); total > maxArchive {
			return fmt.Errorf("extracted tree exceeds %d bytes", maxArchive)
		}
		files[name] = b
		return nil
	}
	if bytes.HasPrefix(data, []byte("PK\x03\x04")) {
		z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
		if err != nil {
			return nil, err
		}
		for _, f := range z.File {
			mode := f.Mode()
			if mode.IsDir() {
				continue
			}
			if !mode.IsRegular() {
				return nil, fmt.Errorf("entry %s is not a regular file", f.Name)
			}
			r, err := f.Open()
			if err != nil {
				return nil, err
			}
			err = add(f.Name, r)
			r.Close()
			if err != nil {
				return nil, err
			}
		}
		return files, nil
	}
	var r io.Reader = bytes.NewReader(data)
	if bytes.HasPrefix(data, []byte{0x1f, 0x8b}) {
		gz, err := gzip.NewReader(r)
		if err != nil {
			return nil, err
		}
		defer gz.Close()
		r = gz
	}
	tr := tar.NewReader(r)
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return files, nil
		}
		if err != nil {
			return nil, err
		}
		switch h.Typeflag {
		case tar.TypeDir, tar.TypeXGlobalHeader:
		case tar.TypeReg:
			if err := add(h.Name, tr); err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf("entry %s is not a regular file or directory", h.Name)
		}
	}
}

// stripPrefix keeps the files under directory prefix, relative to it;
// an empty prefix keeps every file.
func stripPrefix(files map[string][]byte, prefix string) (map[string][]byte, error) {
	if prefix == "" {
		return files, nil
	}
	dir := strings.Trim(filepath.ToSlash(prefix), "/") + "/"
	out := map[string][]byte{}
	for name, data := range files {
		if rest, ok := strings.CutPrefix(name, dir); ok {
			out[rest] = data
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("strip_prefix %s matches no file", prefix)
	}
	return out, nil
}

// fetchGit fetches commit from the git repository at url into a scratch
// repository and reads the commit's tree. The user's and the system's git
// configuration are ignored, and git never prompts.
func fetchGit(ctx context.Context, url, commit string) (map[string][]byte, error) {
	dir, err := os.MkdirTemp("", "hilang-git-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	env := append(os.Environ(), "GIT_TERMINAL_PROMPT=0", "GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL="+os.DevNull)
	git := func(stdout io.Writer, args ...string) error {
		cmd := exec.CommandContext(ctx, "git", append([]string{"-C", dir}, args...)...)
		var stderr bytes.Buffer
		cmd.Env, cmd.Stdout, cmd.Stderr = env, stdout, &stderr
		if err := cmd.Run(); err != nil {
			return fmt.Errorf("git %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(stderr.String()))
		}
		return nil
	}
	if err := git(nil, "init", "-q", "--bare"); err != nil {
		return nil, err
	}
	if err := git(nil, "fetch", "-q", "--depth=1", "--no-tags", url, commit); err != nil {
		return nil, err
	}
	var archive bytes.Buffer
	if err := git(&archive, "archive", "--format=tar", commit); err != nil {
		return nil, err
	}
	return extractArchive(archive.Bytes())
}
