//go:build !linux

package build

import (
	"errors"
	"io"
	"os/exec"
)

func startSandboxed(spec sandboxSpec, stdin io.Reader, stdout, stderr io.Writer) (*exec.Cmd, Enforcement, error) {
	return nil, Enforcement{}, errors.New("sandbox: namespaces are only available on Linux; use --sandbox none")
}
