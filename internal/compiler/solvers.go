package compiler

import (
	"fmt"
	"maps"
	"os/exec"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/ir"
	"hilang/internal/solver"
)

// crossCheck submits every proof obligation, with the hypotheses it was
// proved under, to the external solvers chosen for it: those of the
// `solver` contract of the function whose body states it, otherwise
// those --solver selects (choices.md C4).
func crossCheck(choice string, strict bool, md core.ModuleData) ([]string, error) {
	groups := map[string][]core.Obligation{}
	for _, o := range md.Obligations {
		c := obligationSolver(md.Decls, o.Span, choice)
		groups[c] = append(groups[c], o)
	}
	if len(groups) == 0 {
		groups[choice] = nil
	}
	choices := slices.Sorted(maps.Keys(groups))
	var diags []string
	for _, c := range choices {
		d, err := crossCheckWith(c, strict, groups[c])
		diags = append(diags, d...)
		if err != nil {
			return diags, err
		}
	}
	return diags, nil
}

// obligationSolver is the solver choice of the innermost declaration
// with a solver contract whose source contains span; otherwise choice.
func obligationSolver(decls []core.Decl, span ir.Span, choice string) string {
	var best *core.Decl
	for i := range decls {
		d := &decls[i]
		if d.Solver == "" || d.Span.File != span.File || d.Span.Lo > span.Lo || span.Hi > d.Span.Hi {
			continue
		}
		if best == nil || d.Span.Hi-d.Span.Lo < best.Span.Hi-best.Span.Lo {
			best = d
		}
	}
	if best == nil {
		return choice
	}
	return best.Solver
}

// crossCheckWith checks obligations with the solvers choice names. The
// kernel's replayed certificates already admitted each obligation, so
// the in-process decision is "valid": a solver that finds the negated
// obligation satisfiable contradicts it and is a hard error carrying the
// solver's model, as is one solver refuting what the other cannot. An
// absent solver is a warning; an "unknown" answer is reported. The
// I.SOLVER line counts the kernel's certificates (certified) apart from
// the external decisions (checked, unsat, unknown): with --solver=kernel
// no external solver decides anything.
func crossCheckWith(choice string, strict bool, obligations []core.Obligation) ([]string, error) {
	report := func(method string, checked, unsat, unknown int) string {
		return infoLine("I.SOLVER",
			"per-obligation solver decisions",
			fact("method", method),
			fact("obligations", strconv.Itoa(len(obligations))),
			fact("certified", strconv.Itoa(len(obligations))),
			fact("checked", strconv.Itoa(checked)),
			fact("unsat", strconv.Itoa(unsat)),
			fact("sat", "0"),
			fact("unknown", strconv.Itoa(unknown)))
	}
	if choice == "kernel" {
		return []string{report("kernel", 0, 0, 0)}, nil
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
	checked, unsat, unknown := 0, 0, 0
	for _, o := range obligations {
		if len(installed) == 0 {
			break
		}
		script, err := core.SMTLIB(o.Goal, o.Assumptions)
		if err != nil {
			return diags, fmt.Errorf("obligation %d (%s): %w", o.ID, o.Kind, err)
		}
		answers := make([]string, 0, len(installed))
		for _, name := range installed {
			a, err := solver.Decide(name, script, false)
			if err != nil {
				return diags, fmt.Errorf("obligation %d (%s: %s): %w", o.ID, o.Kind, o.Goal, err)
			}
			if a.Status == "sat" {
				return diags, fmt.Errorf("%s refutes obligation %d (%s: %s under %s), which the kernel's certificate proves; counterexample model: %s",
					name, o.ID, o.Kind, o.Goal, hypotheses(o.Assumptions), a.Model)
			}
			answers = append(answers, a.Status)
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
	return append(diags, report(method, checked, unsat, unknown)), nil
}

func hypotheses(hs []string) string {
	if len(hs) == 0 {
		return "no hypotheses"
	}
	return strings.Join(hs, "; ")
}
