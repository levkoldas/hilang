package domains

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
)

// External is what an external validator (spirv-val, p4test, ProVerif)
// did with an artifact. A validator that is not installed is Skipped: the
// artifact then carries only the in-house validation, and the manifest
// records that the external one did not run.
type External struct {
	Tool   string
	Status string // Passed, Failed or Skipped
	Detail string
}

// External statuses.
const (
	Passed  = "passed"
	Failed  = "failed"
	Skipped = "skipped"
)

// Record is the manifest form of the outcome.
func (e External) Record() map[string]any {
	r := map[string]any{"tool": e.Tool, "status": e.Status}
	if e.Detail != "" {
		r["detail"] = e.Detail
	}
	return r
}

// RunExternal runs tool from the PATH on data, written to a file named
// name in a fresh directory, with args before the file's path. It returns
// the combined output; Status is Skipped when the tool is not installed,
// Failed when it exits with an error (err then says why) and Passed
// otherwise.
func RunExternal(tool, name string, data []byte, args ...string) (External, []byte, error) {
	path, err := exec.LookPath(tool)
	if err != nil {
		return External{Tool: tool, Status: Skipped, Detail: tool + " is not on the PATH"}, nil, nil
	}
	dir, err := os.MkdirTemp("", "hilang-"+tool)
	if err != nil {
		return External{}, nil, err
	}
	defer os.RemoveAll(dir)
	file := filepath.Join(dir, name)
	if err := os.WriteFile(file, data, 0o600); err != nil {
		return External{}, nil, err
	}
	out, err := exec.Command(path, append(args, file)...).CombinedOutput()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		return External{Tool: tool, Status: Failed, Detail: exit.Error()}, out, fmt.Errorf("%s rejects the artifact: %v\n%s", tool, err, out)
	}
	if err != nil {
		return External{}, out, err
	}
	return External{Tool: tool, Status: Passed}, out, nil
}
