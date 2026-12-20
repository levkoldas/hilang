package verify

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"

	"hilang/internal/blobstore"
)

// Evidence records hold the outcome of a suite too heavy for the
// conformance audit to rerun (`make test-perf`, `make test-ab`) with the
// content hash of the tree it ran on: the audit cites a record only while
// the tree is the one it was measured on.

// evidenceDir is where a module's evidence records live (under dist/,
// which the build owns and git ignores).
const evidenceDir = "dist/evidence"

// EvidenceRecord is the recorded outcome of a suite run on a tree.
type EvidenceRecord struct {
	Suite   string   `json:"suite"`
	Inputs  string   `json:"inputs"`
	Passed  bool     `json:"passed"`
	Cases   int      `json:"cases"`
	Skipped int      `json:"skipped"`
	Failed  []string `json:"failed,omitempty"`
	Summary string   `json:"summary"`
}

// treeInputRoots are the module files and directories whose contents
// determine what a recorded suite measures: the Go module (its compiler,
// tools and embedded data), the standard library, the build recipe, and
// the programs the suites compile.
var treeInputRoots = []string{"go.mod", "go.sum", "Makefile", "cmd", "internal", "pkg", "std", "testdata", "benchmarks"}

// generatedSuffixes name the build, test and tool outputs that land
// beside the inputs (the artifact patterns of .gitignore): none of them
// is an input.
var generatedSuffixes = []string{
	".exe", ".test", ".out", ".elf", ".o", ".obj", ".wasm", ".bin", ".hex", ".img",
	".hilib", ".testlog", ".manifest.json", ".log",
}

// TreeInputs is the content hash of the tree at root: every file under
// treeInputRoots, walked in lexical order, except hidden files and
// directories (tool caches such as .hicache), generated outputs, and
// documentation (*.md), which no build or suite reads. It reads only the
// file system, so a tree without version control (a release tarball, a
// copy) hashes the same as its checkout.
func TreeInputs(root string) (string, error) {
	h := sha256.New()
	for _, top := range treeInputRoots {
		err := filepath.WalkDir(filepath.Join(root, top), func(file string, d fs.DirEntry, err error) error {
			if err != nil {
				if errors.Is(err, fs.ErrNotExist) && file == filepath.Join(root, top) {
					return nil // the module has no such input
				}
				return err
			}
			name := d.Name()
			if d.IsDir() {
				if strings.HasPrefix(name, ".") {
					return filepath.SkipDir
				}
				return nil
			}
			if !d.Type().IsRegular() {
				return nil
			}
			rel, err := filepath.Rel(root, file)
			if err != nil {
				return err
			}
			rel = filepath.ToSlash(rel)
			if !treeInput(rel) {
				return nil
			}
			data, err := os.ReadFile(file)
			if err != nil {
				return err
			}
			fmt.Fprintf(h, "%s\x00%d\x00", rel, len(data))
			h.Write(data)
			return nil
		})
		if err != nil {
			return "", err
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// treeInput reports whether the file at rel (slash-separated, relative
// to the module root) is an input of the tree.
func treeInput(rel string) bool {
	name := path.Base(rel)
	if strings.HasPrefix(name, ".") || strings.HasSuffix(name, ".md") {
		return false
	}
	if strings.HasPrefix(name, "qemu_") && strings.HasSuffix(name, ".core") {
		return false
	}
	// A tool built inside its own directory: cmd/hitest/hitest.
	if dir := strings.Split(rel, "/"); len(dir) == 3 && dir[0] == "cmd" && strings.HasPrefix(dir[1], "hi") &&
		strings.HasPrefix(name, "hi") && !strings.Contains(name, ".") {
		return false
	}
	for _, s := range generatedSuffixes {
		if strings.HasSuffix(name, s) {
			return false
		}
	}
	return true
}

// EvidenceRun is a suite run whose outcome is recorded for the module
// whose benchmarks it runs.
type EvidenceRun struct {
	root, suite, inputs string
}

// StartEvidence starts recording suite run on benchDir. When benchDir is
// not the benchmarks directory of a Go module, the run is not evidence of
// a module's tree and the returned run is nil.
func StartEvidence(benchDir, suite string) (*EvidenceRun, error) {
	abs, err := filepath.Abs(benchDir)
	if err != nil {
		return nil, err
	}
	root := filepath.Dir(abs)
	if filepath.Base(abs) != "benchmarks" {
		return nil, nil
	}
	if _, err := os.Stat(filepath.Join(root, "go.mod")); errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}
	inputs, err := TreeInputs(root)
	if err != nil {
		return nil, err
	}
	return &EvidenceRun{root: root, suite: suite, inputs: inputs}, nil
}

// Finish records the run's cases, provided the tree did not change while
// the suite ran.
func (r *EvidenceRun) Finish(cases []Case) error {
	now, err := TreeInputs(r.root)
	if err != nil {
		return err
	}
	if now != r.inputs {
		return fmt.Errorf("the tree changed while the %s suite ran: its outcome is not recorded", r.suite)
	}
	rec := EvidenceRecord{Suite: r.suite, Inputs: r.inputs, Cases: len(cases)}
	for _, c := range cases {
		if c.Mode != r.suite {
			return fmt.Errorf("%s evidence includes a %q case", r.suite, c.Mode)
		}
		switch c.Status {
		case "fail":
			rec.Failed = append(rec.Failed, fmt.Sprintf("%s [%s]: %s", filepath.Base(c.Name), c.Target, c.Detail))
		case "skip":
			rec.Skipped++
		case "pass":
			if c.Target == "gate" {
				if rec.Summary != "" || strings.TrimSpace(c.Detail) == "" {
					return fmt.Errorf("%s evidence has a duplicate or empty gate", r.suite)
				}
				rec.Summary = c.Detail
			}
		default:
			return fmt.Errorf("%s evidence has unknown status %q", r.suite, c.Status)
		}
	}
	rec.Passed = len(rec.Failed) == 0
	if err := rec.validate(r.suite); err != nil {
		return err
	}
	b, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	return blobstore.WriteAtomic(filepath.Join(r.root, evidenceDir, r.suite+".json"), append(b, '\n'), 0o644)
}

func (rec *EvidenceRecord) validate(suite string) error {
	if rec.Suite != suite || rec.Inputs == "" || rec.Skipped < 0 || rec.Cases < 1 || rec.Cases < rec.Skipped || rec.Cases-rec.Skipped < len(rec.Failed) || rec.Passed != (len(rec.Failed) == 0) {
		return fmt.Errorf("%s evidence has inconsistent suite, inputs or case totals", suite)
	}
	if rec.Passed && (rec.Cases-rec.Skipped < 2 || strings.TrimSpace(rec.Summary) == "") {
		return fmt.Errorf("%s evidence lacks a measurement or passing gate", suite)
	}
	return nil
}

// readEvidence reads the record of suite in the module at root; ok is
// false when there is none.
func readEvidence(root, suite string) (rec EvidenceRecord, ok bool, err error) {
	b, err := os.ReadFile(filepath.Join(root, evidenceDir, suite+".json"))
	if errors.Is(err, fs.ErrNotExist) {
		return rec, false, nil
	}
	if err != nil {
		return rec, false, err
	}
	if err := json.Unmarshal(b, &rec); err != nil {
		return rec, false, fmt.Errorf("%s/%s.json: %w", evidenceDir, suite, err)
	}
	if err := rec.validate(suite); err != nil {
		return rec, false, fmt.Errorf("%s/%s.json: %w", evidenceDir, suite, err)
	}
	return rec, true, nil
}
