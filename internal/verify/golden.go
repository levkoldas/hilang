package verify

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"
)

// GoldenPath is the sidecar holding a program's expected outcome.
func GoldenPath(source string) string { return strings.TrimSuffix(source, ".hi") + ".golden" }

// golden is the sidecar format: the expected exit status and stdout.
type golden struct {
	Exit   int    `json:"exit"`
	Stdout string `json:"stdout"`
}

// Golden runs p natively (an eBPF-only program in the eBPF VM) and
// compares its exit status and stdout with its sidecar. Programs without
// a sidecar are not golden tests unless update is set, which (re)writes
// the sidecar from the run instead.
func Golden(p Program, update bool) []Case {
	c := Case{Name: p.Path, Mode: "golden"}
	path := GoldenPath(p.Path)
	want, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) && !update {
		return nil
	}
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		c.Status, c.Detail = "fail", err.Error()
		return []Case{c}
	}
	got, err := p.Native()
	if bpfOnly(err) {
		c.Target = bpfTriple
		got, err = p.BPF()
	}
	if err != nil {
		return skipOrFail(c, err)
	}
	encoded, err := json.MarshalIndent(golden{Exit: got.Exit, Stdout: got.Stdout}, "", "  ")
	if err != nil {
		c.Status, c.Detail = "fail", err.Error()
		return []Case{c}
	}
	encoded = append(encoded, '\n')
	switch {
	case update:
		if bytes.Equal(want, encoded) {
			c.Status, c.Detail = "pass", "unchanged"
		} else if err := os.WriteFile(path, encoded, 0o644); err != nil {
			c.Status, c.Detail = "fail", err.Error()
		} else {
			c.Status, c.Detail = "pass", "updated "+path
		}
	case bytes.Equal(want, encoded):
		c.Status, c.Detail = "pass", describe(got)
	default:
		var w golden
		if err := json.Unmarshal(want, &w); err != nil {
			c.Status, c.Detail = "fail", fmt.Sprintf("%s: %v", path, err)
		} else {
			c.Status, c.Detail = "fail", fmt.Sprintf("%s, golden %s", describe(got), describe(Outcome{Exit: w.Exit, Stdout: w.Stdout}))
		}
	}
	return []Case{c}
}

// readGolden is the outcome the sidecar of source declares.
func readGolden(source string) (Outcome, error) {
	path := GoldenPath(source)
	b, err := os.ReadFile(path)
	if err != nil {
		return Outcome{}, err
	}
	var g golden
	if err := json.Unmarshal(b, &g); err != nil {
		return Outcome{}, fmt.Errorf("%s: %w", path, err)
	}
	return Outcome{Exit: g.Exit, Stdout: g.Stdout}, nil
}
