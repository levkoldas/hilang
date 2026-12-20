// Package solver runs external SMT solvers (Z3, cvc5) over SMT-LIB2
// scripts (core.SMTLIB renders a proof obligation as one). A solver answer
// is never trusted as a proof (choices.md C4): the compiler uses it to
// confirm the kernel's replayed certificates, and the smt tactic uses its
// unsat core to focus the in-process certificate search and its model to
// report a counterexample.
package solver

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"time"
)

// DefaultTimeout is the deterministic per-obligation solver timeout (§11).
const DefaultTimeout = 5 * time.Second

// Answer is one external solver's decision of a script.
type Answer struct {
	Solver string
	Status string   // sat, unsat or unknown
	Core   []string // unsat: the named assertions of an unsatisfiable core
	Model  string   // sat: the solver's model
}

// Available returns the name of the first installed solver in preference order.
func Available(names ...string) string {
	for _, name := range names {
		if _, err := exec.LookPath(name); err == nil {
			return name
		}
	}
	return ""
}

func argsFor(name string) []string {
	switch name {
	case "cvc5":
		return []string{"--lang=smt2", "-"}
	default:
		return []string{"-smt2", "-in"}
	}
}

// Decide runs a solver on a script that ends with (check-sat) and, by its
// answer, reads the model of a sat script or, with core, the unsat core of
// the script's named assertions.
func Decide(name, script string, core bool) (Answer, error) {
	ctx, cancel := context.WithTimeout(context.Background(), DefaultTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, argsFor(name)...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return Answer{}, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return Answer{}, errors.Join(err, stdin.Close())
	}
	if err := cmd.Start(); err != nil {
		return Answer{}, err
	}
	_, sendErr := io.WriteString(stdin, script)
	if sendErr == nil && !strings.HasSuffix(script, "\n") {
		_, sendErr = io.WriteString(stdin, "\n")
	}
	r := bufio.NewReader(stdout)
	status, readErr := r.ReadString('\n')
	a := Answer{Solver: name, Status: strings.TrimSpace(status)}
	var query string
	switch a.Status {
	case "unsat":
		if core {
			query = "(get-unsat-core)\n"
		}
	case "sat":
		query = "(get-model)\n"
	}
	if sendErr == nil && query != "" {
		_, sendErr = io.WriteString(stdin, query)
	}
	closeErr := stdin.Close()
	var body strings.Builder
	_, copyErr := io.Copy(&body, r)
	waitErr := cmd.Wait()
	if ctx.Err() != nil {
		return Answer{}, fmt.Errorf("%s: %w", name, ctx.Err())
	}
	if err := errors.Join(waitErr, sendErr, readErr, closeErr, copyErr); err != nil {
		return Answer{}, fmt.Errorf("%s: %w: %s", name, err, strings.TrimSpace(stderr.String()+"\n"+status+body.String()))
	}
	payload := strings.TrimSpace(body.String())
	if a.Status != "sat" && a.Status != "unsat" && a.Status != "unknown" {
		return Answer{}, fmt.Errorf("%s: invalid check-sat response: %s", name, strings.TrimSpace(status+payload))
	}
	if query == "" {
		if payload != "" {
			return Answer{}, fmt.Errorf("%s: unexpected output after %s: %s", name, a.Status, payload)
		}
		return a, nil
	}
	if !strings.HasPrefix(payload, "(") || !strings.HasSuffix(payload, ")") || strings.Contains(payload, "(error ") {
		return Answer{}, fmt.Errorf("%s: invalid response to %s: %q", name, strings.TrimSpace(query), payload)
	}
	if a.Status == "sat" {
		a.Model = payload
	} else {
		a.Core = strings.Fields(payload[1 : len(payload)-1])
	}
	return a, nil
}
