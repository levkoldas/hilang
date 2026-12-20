package core

import (
	"slices"
	"strconv"

	"hilang/internal/syntax"
)

// contractSolvers are the solver policies a `solver` contract may name
// (the compiler's --solver choices).
var contractSolvers = []string{"z3", "cvc5", "both", "kernel"}

// elabContracts records what a declaration's contracts tell the kernel:
// its termination metric (`decreases` and `termination_by` are the same
// contract, in F*'s and Lean's spelling), its decreasing_by script (run
// once the module is elaborated: certifyTermination) and its solver policy.
// Contracts on what the body does (effect exclusions, resource bounds)
// are checked on admission (resources.go).
func (e *elaborator) elabContracts(d *Decl, sd *syntax.Decl) error {
	var metric *Contract
	for i, c := range d.Contracts {
		switch c.Kind {
		case "ensures":
			if d.Body == nil && IsForeign(d) {
				return typeError(c.Span, "foreign function %s: an ensures clause would be an unchecked assumption about C code; refine its C result in a HILANG wrapper", d.Name)
			}
			if d.Body == nil {
				return typeError(c.Span, "ensures needs a body to verify it against")
			}
		case "decreases", "termination_by":
			if metric != nil {
				if metric.Term.String() != c.Term.String() {
					return typeError(c.Span, "%s %s conflicts with %s %s", c.Kind, c.Term, metric.Kind, metric.Term)
				}
				continue
			}
			metric, d.Metric = c, c.Term
		case "decreasing_by":
			if _, dup := e.decreasingBy[d.Name]; dup {
				return typeError(c.Span, "%s has more than one decreasing_by", d.Name)
			}
			if e.decreasingBy == nil {
				e.decreasingBy = map[string][]syntax.Tactic{}
			}
			e.decreasingBy[d.Name] = sd.Contracts[i].Tactics
		case "proof_budget":
			if _, err := strconv.ParseUint(c.Text, 10, 64); err != nil {
				return typeError(c.Span, "proof_budget takes a natural number, not %q", c.Text)
			}
		case "solver":
			if !slices.Contains(contractSolvers, c.Text) {
				return typeError(c.Span, "solver %q is not one of %v", c.Text, contractSolvers)
			}
			if d.Solver != "" {
				return typeError(c.Span, "%s has more than one solver contract", d.Name)
			}
			d.Solver = c.Text
		}
	}
	return nil
}
