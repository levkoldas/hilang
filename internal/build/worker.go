package build

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"sync"

	"hilang/internal/codegen"
	"hilang/internal/compiler"
)

// WorkerRequest is one compilation sent to a persistent `hic --worker`.
// Every input arrives in the request: the worker reads no workspace file.
type WorkerRequest struct {
	Source     []byte `json:"source"`
	SourcePath string `json:"sourcePath"`
	// Modules are the importable sources by path relative to the module
	// root (a/b.hi is module a::b).
	Modules map[string][]byte `json:"modules"`
	// Packages are the module sources of the packages the source may
	// import: package name → path under the package root (geom/a.hi is
	// module geom::a) → bytes.
	Packages  map[string]map[string][]byte `json:"packages,omitempty"`
	Target    string                       `json:"target"`
	TargetCPU string                       `json:"targetCpu"`
	Emit      string                       `json:"emit"`
	Opt       int                          `json:"opt"`
	Solver    string                       `json:"solver"`
	// Provenance is the build provenance statement (JSON) to embed in
	// the artifact's manifest.
	Provenance []byte `json:"provenance,omitempty"`
	// Link are the C objects and archives the executable links
	// (compiler.Options.Link), by workspace path and contents.
	Link []codegen.Foreign `json:"link,omitempty"`
}

// WorkerResponse is the worker's answer to one request.
type WorkerResponse struct {
	Output       []byte               `json:"output"`
	Obligations  int                  `json:"obligations"`
	ProofsErased int                  `json:"proofsErased"`
	Passes       compiler.PassSummary `json:"passes"`
	Diagnostics  []string             `json:"diagnostics"`
	// Solvers are the decision procedures that discharged obligations.
	Solvers []string `json:"solvers"`
	Error   string   `json:"error,omitempty"`
}

// maxFrame bounds one worker message.
const maxFrame = 1 << 28

// ReadFrame reads one length-prefixed (4-byte big-endian) JSON message.
// It returns io.EOF when the stream ends cleanly before a frame.
func ReadFrame(r io.Reader, v any) error {
	var length uint32
	if err := binary.Read(r, binary.BigEndian, &length); err != nil {
		return err
	}
	if length > maxFrame {
		return fmt.Errorf("worker frame of %d bytes exceeds %d", length, maxFrame)
	}
	buf := make([]byte, length)
	if _, err := io.ReadFull(r, buf); err != nil {
		return fmt.Errorf("worker frame: %w", err)
	}
	return json.Unmarshal(buf, v)
}

// WriteFrame writes one length-prefixed JSON message.
func WriteFrame(w io.Writer, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if len(b) > maxFrame {
		return fmt.Errorf("worker frame of %d bytes exceeds %d", len(b), maxFrame)
	}
	if err := binary.Write(w, binary.BigEndian, uint32(len(b))); err != nil {
		return err
	}
	_, err = w.Write(b)
	return err
}

// worker is one running persistent `hic --worker` process.
type worker struct {
	mu     sync.Mutex
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout io.ReadCloser
	// enforced describes the sandbox the worker runs in.
	enforced Enforcement
	cleanup  func() error
}

// compile sends one request and waits for its response.
func (w *worker) compile(req WorkerRequest) (WorkerResponse, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	var resp WorkerResponse
	if err := WriteFrame(w.stdin, req); err != nil {
		return resp, fmt.Errorf("worker request: %w", err)
	}
	if err := ReadFrame(w.stdout, &resp); err != nil {
		if errors.Is(err, io.EOF) {
			return resp, errors.New("worker exited before responding")
		}
		return resp, fmt.Errorf("worker response: %w", err)
	}
	return resp, nil
}

// stop closes the worker's input and waits for it to exit.
func (w *worker) stop() error {
	errs := []error{w.stdin.Close()}
	if _, err := io.Copy(io.Discard, w.stdout); err != nil {
		errs = append(errs, err)
	}
	errs = append(errs, w.cmd.Wait())
	if w.cleanup != nil {
		errs = append(errs, w.cleanup())
	}
	return errors.Join(errs...)
}
