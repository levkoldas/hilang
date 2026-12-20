package build

import (
	"encoding/json"

	"google.golang.org/protobuf/types/known/structpb"

	"fmt"
	"os"
	"path"
	"path/filepath"
	"sort"
)

// bind is a host path mounted read-only at Target in the sandbox.
type bind struct {
	Host   string `json:"host"`
	Target string `json:"target"`
}

// sandboxSpec is what the sandbox child sets up before exec.
type sandboxSpec struct {
	Root  string   `json:"root"`
	Binds []bind   `json:"binds"`
	Argv  []string `json:"argv"`
	Env   []string `json:"env"`
	// Dir is the working directory under /work.
	Dir string `json:"dir"`
}

// Enforcement records exactly what isolation an action ran under.
type Enforcement struct {
	Kind       string   `json:"kind"` // "linux-namespaces" or "none"
	Namespaces []string `json:"namespaces,omitempty"`
	Root       string   `json:"root,omitempty"`
	ReadOnly   []string `json:"readOnly,omitempty"`
	Network    string   `json:"network,omitempty"`
	Seccomp    string   `json:"seccomp,omitempty"`
	NoNewPrivs bool     `json:"noNewPrivs,omitempty"`
	Env        []string `json:"env"`
}

// toolchainDirs are the host directories mounted read-only so that
// commands and their shared libraries resolve; workspace files never are.
var toolchainDirs = []string{"/usr", "/bin", "/lib", "/lib64", "/sbin"}

// deviceFiles are the character devices actions may use.
var deviceFiles = []string{"/dev/null", "/dev/zero", "/dev/urandom"}

// prepareRoot creates a sandbox root holding inputs (relative path →
// bytes; executable ones mode 0555) and symlinks (relative path →
// target) under /work and returns it with the read-only binds: the
// toolchain directories that exist, the device files and extra. A symlink
// target must be relative and stay inside /work.
func prepareRoot(inputs map[string][]byte, executable map[string]bool, symlinks map[string]string, extra []bind) (string, []bind, error) {
	root, err := os.MkdirTemp("", "hilang-sandbox-")
	if err != nil {
		return "", nil, err
	}
	work := filepath.Join(root, "work")
	if err := os.MkdirAll(work, 0o755); err != nil {
		os.RemoveAll(root)
		return "", nil, err
	}
	names := make([]string, 0, len(inputs))
	for name := range inputs {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		dst, err := workspacePath(work, name)
		if err == nil {
			err = os.MkdirAll(filepath.Dir(dst), 0o755)
		}
		if err == nil {
			perm := os.FileMode(0o444)
			if executable[name] {
				perm = 0o555
			}
			err = os.WriteFile(dst, inputs[name], perm)
		}
		if err != nil {
			os.RemoveAll(root)
			return "", nil, fmt.Errorf("stage input %s: %w", name, err)
		}
	}
	for _, name := range sortedNames(symlinks) {
		target := symlinks[name]
		dst, err := workspacePath(work, name)
		if err == nil {
			err = checkSymlink(name, target)
		}
		if err == nil {
			err = os.MkdirAll(filepath.Dir(dst), 0o755)
		}
		if err == nil {
			err = os.Symlink(target, dst)
		}
		if err != nil {
			os.RemoveAll(root)
			return "", nil, fmt.Errorf("stage input symlink %s: %w", name, err)
		}
	}
	var binds []bind
	for _, d := range toolchainDirs {
		info, err := os.Lstat(d)
		switch {
		case err != nil:
		case info.IsDir():
			binds = append(binds, bind{Host: d, Target: d})
		case info.Mode()&os.ModeSymlink != 0:
			// Merged-/usr layouts: /bin -> usr/bin and the like.
			link, err := os.Readlink(d)
			if err == nil {
				err = os.Symlink(link, filepath.Join(root, d))
			}
			if err != nil {
				os.RemoveAll(root)
				return "", nil, err
			}
		}
	}
	for _, d := range deviceFiles {
		if _, err := os.Stat(d); err == nil {
			binds = append(binds, bind{Host: d, Target: d})
		}
	}
	return root, append(binds, extra...), nil
}

// checkSymlink refuses a symlink at name whose target is absolute or
// leaves the tree holding it.
func checkSymlink(name, target string) error {
	if target == "" || path.IsAbs(target) {
		return fmt.Errorf("target %q is not a relative path", target)
	}
	if !filepath.IsLocal(path.Join(path.Dir(filepath.ToSlash(name)), target)) {
		return fmt.Errorf("target %q leaves the input root", target)
	}
	return nil
}

// workspacePath joins a declared relative path under base, rejecting
// paths that escape it.
func workspacePath(base, rel string) (string, error) {
	if !filepath.IsLocal(rel) {
		return "", fmt.Errorf("path %q is not inside the workspace", rel)
	}
	return filepath.Join(base, rel), nil
}

// enforcementStruct carries an Enforcement in REAPI auxiliary metadata.
func enforcementStruct(e Enforcement) (*structpb.Struct, error) {
	var m map[string]any
	if err := json.Unmarshal(mustJSON(e), &m); err != nil {
		return nil, err
	}
	return structpb.NewStruct(m)
}

func enforcementFromStruct(s *structpb.Struct) (Enforcement, error) {
	var e Enforcement
	data, err := s.MarshalJSON()
	if err == nil {
		err = json.Unmarshal(data, &e)
	}
	return e, err
}
