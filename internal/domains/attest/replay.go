package attest

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
)

// Recording is a std::replay recording.
type Recording struct {
	Decl   *core.Decl
	Inputs []int64
	fails  domains.Value
	ev     *domains.Evaluator
}

// Recordings reads the module's std::replay recordings.
func Recordings(v *domains.View) ([]Recording, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Recording
	for _, g := range typed.Globals(v, "std::replay::Recording") {
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, g.Decl.Span, "%s: a recording must be a constant", g.Decl.Name)
		}
		in, err := r.Field(g.Value, "inputs", g.Decl.Span)
		if err != nil {
			return nil, err
		}
		xs, err := r.Ints(in, g.Decl.Span, "inputs")
		if err != nil {
			return nil, err
		}
		f, err := r.Field(g.Value, "fails", g.Decl.Span)
		if err != nil {
			return nil, err
		}
		out = append(out, Recording{Decl: g.Decl, Inputs: xs, fails: f, ev: v.Evaluator()})
	}
	return out, nil
}

// failsOn runs the program's failure predicate on inputs.
func (r Recording) failsOn(xs []int64) (bool, error) {
	b, ok := r.ev.Apply(r.fails, domains.IntList(xs))
	if !ok || b.Kind != domains.VBool {
		return false, domains.Diagnostic(DiagCode, r.Decl.Span, "%s: the failure predicate does not evaluate on %v", r.Decl.Name, xs)
	}
	return b.Bool, nil
}

// Minimize replays the recording — twice, which must agree, so the
// predicate is deterministic on it — and reduces a failing run to a
// 1-minimal reproducer with ddmin (Zeller & Hildebrandt, TSE 2002):
// removing any single remaining input stops the failure.
func (r Recording) Minimize() ([]int64, error) {
	a, err := r.failsOn(r.Inputs)
	if err != nil {
		return nil, err
	}
	b, err := r.failsOn(slices.Clone(r.Inputs))
	if err != nil {
		return nil, err
	}
	if a != b {
		return nil, domains.Diagnostic(DiagCode, r.Decl.Span, "%s: the replay is not deterministic", r.Decl.Name)
	}
	if !a {
		return nil, domains.Diagnostic(DiagCode, r.Decl.Span, "%s: the recorded run does not fail, so there is nothing to reproduce", r.Decl.Name)
	}
	c := slices.Clone(r.Inputs)
	n := 2
	for len(c) >= 2 {
		chunk := (len(c) + n - 1) / n
		reduced := false
		for i := 0; i < len(c); i += chunk {
			end := min(i+chunk, len(c))
			subset := slices.Clone(c[i:end])
			complement := append(slices.Clone(c[:i]), c[end:]...)
			if f, err := r.failsOn(subset); err != nil {
				return nil, err
			} else if f {
				c, n, reduced = subset, 2, true
				break
			}
			if len(complement) == 0 {
				continue
			}
			if f, err := r.failsOn(complement); err != nil {
				return nil, err
			} else if f {
				c, n, reduced = complement, max(n-1, 2), true
				break
			}
		}
		if !reduced {
			if n >= len(c) {
				break
			}
			n = min(2*n, len(c))
		}
	}
	for i := range c {
		rest := append(slices.Clone(c[:i]), c[i+1:]...)
		if f, err := r.failsOn(rest); err != nil {
			return nil, err
		} else if f {
			return nil, fmt.Errorf("attest: %s: the reproducer is not 1-minimal", r.Decl.Name)
		}
	}
	return c, nil
}

// Splice adds the reproducer `<recording>_reproducer : List Int` to md,
// so a test or the debugger replays the failure with the program's own
// predicate.
func (r Recording) Splice(md *core.ModuleData, repro []int64) ([]string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s_replay where\n  @[open] import std::list\n\n", r.Decl.Name)
	list := "Nil"
	for i := len(repro) - 1; i >= 0; i-- {
		x := fmt.Sprint(repro[i])
		if repro[i] < 0 {
			x = "(" + x + ")"
		}
		list = "Cons " + x + " (" + list + ")"
	}
	fmt.Fprintf(&b, "  /// The 1-minimal reproducer of %s.\n  total fn %s_reproducer : List Int = %s\n", r.Decl.Name, r.Decl.Name, list)
	gen, err := splice.Elaborate(b.String())
	if err != nil {
		return nil, err
	}
	return splice.Add(md, gen, r.Decl.Span)
}
