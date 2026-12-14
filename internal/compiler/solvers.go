package compiler

import (
	"fmt"
	"os/exec"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/solver"
)

// crossCheck submits every proof obligation, with the hypotheses it was
// proved under, to the external solvers --solver selects (choices.md C4).
// The kernel's replayed certificates already admitted each obligation, so
// the in-process decision is "valid": a solver that finds the negated
// obligation satisfiable contradicts it and is a hard error carrying the
// solver's model, as is one solver refuting what the other cannot. An
// absent solver is a warning; an "unknown" answer is reported.
func crossCheck(choice string, strict bool, obligations []core.Obligation) ([]string, error) {
	if choice == "kernel" {
		diags := []string{infoLine("I.SOLVER",
			"per-obligation solver decisions",
			fact("method", "kernel"),
			fact("obligations", strconv.Itoa(len(obligations))),
			fact("checked", strconv.Itoa(len(obligations))),
			fact("unsat", strconv.Itoa(len(obligations))),
			fact("sat", "0"),
			fact("unknown", "0"),
			fact("unsupported", "0"))}
		return diags, nil
	}
	names := []string{choice}
	if choice == "both" {
		names = []string{"z3", "cvc5"}
	}
	var diags, installed []string
	for _, name := range names {
		if _, err := exec.LookPath(name); err != nil {
			if strict && len(obligations) > 0 {
				return diags, fmt.Errorf("strict mode requires requested solver %s, which is not installed (pass --solver=kernel to use the in-process kernel prover alone)", name)
			}
			diags = append(diags, warningLine("W.SOLVER",
				name+" unavailable; obligations rest on the kernel's replayed certificates alone",
				fact("solver", name), fact("fallback", "kernel")))
			continue
		}
		installed = append(installed, name)
	}
	checked, unsat, unknown, unsupported := 0, 0, 0, 0
	for _, o := range obligations {
		if len(installed) == 0 {
			break
		}
		script, err := solver.Script(o.Goal, o.Assumptions)
		if err != nil {
			unsupported++
			if strict {
				return diags, fmt.Errorf("strict mode: obligation %d (%s) is outside SMT-LIB translation: %w", o.ID, o.Kind, err)
			}
			diags = append(diags, warningLine("W.SOLVER.UNSUPPORTED",
				fmt.Sprintf("obligation %d (%s) is outside SMT-LIB translation: %v", o.ID, o.Kind, err),
				fact("goal", o.Goal)))
			continue
		}
		answers := make([]string, 0, len(installed))
		for _, name := range installed {
			r, err := solver.Check(name, script)
			if err != nil {
				return diags, fmt.Errorf("obligation %d (%s: %s): %w", o.ID, o.Kind, o.Goal, err)
			}
			if r.Status == "sat" {
				model, merr := solver.Model(name, script)
				if merr != nil {
					model = "unavailable: " + merr.Error()
				}
				return diags, fmt.Errorf("%s refutes obligation %d (%s: %s under %s), which the kernel's certificate proves; counterexample model: %s",
					name, o.ID, o.Kind, o.Goal, hypotheses(o.Assumptions), model)
			}
			answers = append(answers, r.Status)
		}
		checked++
		agreed := true
		for _, a := range answers {
			agreed = agreed && a == "unsat"
		}
		if agreed {
			unsat++
			continue
		}
		unknown++
		if strict {
			return diags, fmt.Errorf("strict mode: obligation %d (%s: %s) not confirmed by %s (%s)",
				o.ID, o.Kind, o.Goal, strings.Join(installed, ", "), strings.Join(answers, ", "))
		}
		diags = append(diags, warningLine("W.SOLVER.UNKNOWN",
			fmt.Sprintf("obligation %d (%s: %s) is not confirmed: %s answered %s", o.ID, o.Kind, o.Goal,
				strings.Join(installed, ", "), strings.Join(answers, ", ")),
			fact("goal", o.Goal)))
	}
	method := "kernel"
	if len(installed) > 0 {
		method = strings.Join(installed, "+")
	}
	diags = append(diags, infoLine("I.SOLVER",
		"per-obligation solver decisions",
		fact("method", method),
		fact("obligations", strconv.Itoa(len(obligations))),
		fact("checked", strconv.Itoa(checked)),
		fact("unsat", strconv.Itoa(unsat)),
		fact("sat", "0"),
		fact("unknown", strconv.Itoa(unknown)),
		fact("unsupported", strconv.Itoa(unsupported))))
	return diags, nil
}

func hypotheses(hs []string) string {
	if len(hs) == 0 {
		return "no hypotheses"
	}
	return strings.Join(hs, "; ")
}
