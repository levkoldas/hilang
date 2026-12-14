// Package verify contains deterministic reproducibility checks used by the
// acceptance suites and the hibuild release gate.
package verify

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"hilang/internal/hash"
)

// Result records a binary-identity comparison.
type Result struct {
	OK       bool
	Expected hash.Hash
	Actual   hash.Hash
	Message  string
}

// ByteIdentical reports whether two artifacts are byte-identical.
func ByteIdentical(expected, actual []byte) Result {
	e, a := hash.Bytes(expected), hash.Bytes(actual)
	if e != a {
		return Result{OK: false, Expected: e, Actual: a, Message: "artifact hashes differ"}
	}
	return Result{OK: true, Expected: e, Actual: a}
}

// Repro runs a deterministic producer n times and verifies byte identity.
func Repro(producer func() ([]byte, error), runs int) (Result, error) {
	if runs < 2 {
		runs = 2
	}
	var first []byte
	for i := range runs {
		artifact, err := producer()
		if err != nil {
			return Result{}, err
		}
		if i == 0 {
			first = artifact
			continue
		}
		r := ByteIdentical(first, artifact)
		if !r.OK {
			return r, nil
		}
	}
	r := ByteIdentical(first, first)
	r.Message = "byte-identical across runs"
	return r, nil
}

// ReproCase checks the §8.5 gate for p: builds at GOMAXPROCS 1 and 4, with
// a different environment and with the source at a different path, are
// byte-identical.
func ReproCase(p Program) []Case {
	c := Case{Name: p.Path, Mode: "repro", Status: "pass"}
	host, err := HostTriple()
	if err != nil {
		c.Status, c.Detail = "fail", err.Error()
		return []Case{c}
	}
	build := func(procs int, env map[string]string, path string) ([]byte, error) {
		old := runtime.GOMAXPROCS(procs)
		defer runtime.GOMAXPROCS(old)
		for k, v := range env {
			prev, had := os.LookupEnv(k)
			if err := os.Setenv(k, v); err != nil {
				return nil, err
			}
			defer func() {
				if had {
					os.Setenv(k, prev)
				} else {
					os.Unsetenv(k)
				}
			}()
		}
		q := p
		q.Path = path
		return q.Build(host, nil)
	}
	first, err := build(1, nil, p.Path)
	if err != nil {
		return skipOrFail(c, err)
	}
	variants := []struct {
		name  string
		procs int
		env   map[string]string
		path  string
	}{
		{"GOMAXPROCS=4", 4, nil, p.Path},
		{"environment", 2, map[string]string{"TZ": "Asia/Kathmandu", "LANG": "tr_TR.UTF-8", "TMPDIR": os.TempDir() + "/hilang-repro"}, p.Path},
		{"path", 1, nil, "/elsewhere/relocated/" + filepath.Base(p.Path)},
	}
	var details []string
	for _, v := range variants {
		out, err := build(v.procs, v.env, v.path)
		if err != nil {
			c.Status, c.Detail = "fail", v.name+": "+err.Error()
			return []Case{c}
		}
		if r := ByteIdentical(first, out); !r.OK {
			c.Status = "fail"
			details = append(details, fmt.Sprintf("%s: %s vs %s", v.name, r.Expected, r.Actual))
		}
	}
	c.Detail = "byte-identical across GOMAXPROCS, environment and path: " + hash.Bytes(first).String()[:16]
	if c.Status == "fail" {
		c.Detail = strings.Join(details, "; ")
	}
	return []Case{c}
}

// ReproMatrix checks §8.5 byte-identical reproducibility across GOMAXPROCS,
// environment, and relocated paths for every active target triple in targets
// (defaulting to CrossTargets: x86_64 Linux, freestanding x86_64, Wasm32,
// Wasm64, and eBPF).
func ReproMatrix(p Program, targets []string) []Case {
	if len(targets) == 0 {
		targets = CrossTargets
	}
	var cases []Case
	for _, triple := range targets {
		c := Case{Name: p.Path, Mode: "repro", Target: triple, Status: "pass"}
		build := func(procs int, env map[string]string, path string) ([]byte, error) {
			old := runtime.GOMAXPROCS(procs)
			defer runtime.GOMAXPROCS(old)
			for k, v := range env {
				prev, had := os.LookupEnv(k)
				if err := os.Setenv(k, v); err != nil {
					return nil, err
				}
				defer func() {
					if had {
						os.Setenv(k, prev)
					} else {
						os.Unsetenv(k)
					}
				}()
			}
			q := p
			q.Path = path
			return q.Build(triple, nil)
		}
		first, err := build(1, nil, p.Path)
		if err != nil {
			if isTargetLimitationError(triple, err) {
				c.Status, c.Detail = "skip", err.Error()
			} else {
				c.Status, c.Detail = "fail", err.Error()
			}
			cases = append(cases, c)
			continue
		}
		variants := []struct {
			name  string
			procs int
			env   map[string]string
			path  string
		}{
			{"GOMAXPROCS=4", 4, nil, p.Path},
			{"environment", 2, map[string]string{"TZ": "Asia/Kathmandu", "LANG": "tr_TR.UTF-8"}, p.Path},
			{"path", 1, nil, "/elsewhere/relocated/" + filepath.Base(p.Path)},
		}
		var diffs []string
		for _, v := range variants {
			out, err := build(v.procs, v.env, v.path)
			if err != nil {
				c.Status = "fail"
				diffs = append(diffs, v.name+": "+err.Error())
				continue
			}
			if r := ByteIdentical(first, out); !r.OK {
				c.Status = "fail"
				diffs = append(diffs, fmt.Sprintf("%s: %s vs %s", v.name, r.Expected, r.Actual))
			}
		}
		if c.Status == "pass" {
			c.Detail = "byte-identical: " + hash.Bytes(first).String()[:16]
		} else {
			c.Detail = strings.Join(diffs, "; ")
		}
		cases = append(cases, c)
	}
	return cases
}
