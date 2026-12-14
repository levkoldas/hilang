package passes

import (
	"slices"
	"strconv"

	"hilang/internal/domains"
	"hilang/internal/domains/synth"
	"hilang/internal/hash"
)

// The verified-synthesis passes (§48.2) read the module's std::synth
// problems. The three synthesizers each handle one kind of problem —
// sketches, component compositions, grammar enumeration — and add the
// synthesized function with its kernel-proved example theorems.
var synthDomain = domainTable{
	location: "internal/domains/synth",
	subject:  "std::synth problem",
	passes: map[string]domainPass{
		"example-refine-elab": {class: Report, run: eachProblem(func(p synth.Problem) (any, error) {
			return refinements(p, p.Examples), nil
		})},
		"interactive-intent-refine": {class: Report, run: eachProblem(func(p synth.Problem) (any, error) {
			return refinements(p, p.Feedback), nil
		})},
		"sygu-grammar-check": {class: Check, run: eachProblem(func(p synth.Problem) (any, error) {
			if err := p.CheckGrammar(); err != nil {
				return nil, err
			}
			return map[string]any{"arity": uint64(p.Arity), "sketch": p.Sketch != nil, "candidates": uint64(len(p.Candidates))}, nil
		})},
		"hole-constraint-solve":  {class: Transform, run: synthesize(synth.BySketch)},
		"component-sketch-synth": {class: Transform, run: synthesize(synth.ByComponents)},
		"live-bidir-synth":       {class: Transform, run: synthesize(synth.ByEnumeration)},
		"type-example-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := synth.Extract(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, p := range ps {
				r, err := p.VerifyDefinition(v)
				if err != nil {
					return domainOutcome{}, true, err
				}
				record[p.Decl.Name] = r
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"inductive-deductive-verify": {class: Report, run: eachProblem(func(p synth.Problem) (any, error) {
			admitted, refused := []string{}, []string{}
			for _, c := range p.Candidates {
				if synth.Counterexample(c.Expr, p.Spec()) == nil {
					admitted = append(admitted, c.Expr.String())
				} else {
					refused = append(refused, c.Expr.String())
				}
			}
			return map[string]any{"admitted": admitted, "refused": refused}, nil
		})},
		"synthesis-soundness-check": {class: Report, run: eachProblem(func(p synth.Problem) (any, error) {
			e, err := p.Synthesize()
			if err != nil {
				return nil, domains.Diagnostic(synth.DiagCode, p.Span(), "%v", err)
			}
			code := p.Source(e)
			var theorems []string
			for i := range p.Spec() {
				theorems = append(theorems, p.Name+"_example"+strconv.Itoa(i+1))
			}
			return map[string]any{"theorem": "every example of " + p.Decl.Name + " is a kernel-proved theorem of " + p.Name,
				"spec": refinements(p, p.Spec()), "code": e.String(), "theorems": theorems, "digest": hash.Bytes([]byte(code)).String()}, nil
		})},
	},
}

func refinements(p synth.Problem, exs []synth.Example) []string {
	out := make([]string, len(exs))
	for i, ex := range exs {
		out[i] = p.Refinement(ex)
	}
	return out
}

// eachProblem runs fn on every synthesis problem and records the results
// by problem; its manifest fields are the record.
func eachProblem(fn func(synth.Problem) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ps, err := synth.Extract(v)
		if err != nil || len(ps) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := map[string]any{}
		for _, p := range ps {
			r, err := fn(p)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record[p.Decl.Name] = r
		}
		return domainOutcome{artifact: record, fields: record}, true, nil
	}
}

// synthesize splices the function of every problem of kind k the module
// does not define yet.
func synthesize(k synth.Kind) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ps, err := synth.Extract(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		md := *v.Data
		md.Decls = slices.Clone(v.Data.Decls)
		record := map[string]any{}
		for _, p := range ps {
			if p.Defined(v) || p.Kind() != k {
				continue
			}
			if err := p.CheckGrammar(); err != nil {
				return domainOutcome{}, true, err
			}
			e, err := p.Synthesize()
			if err != nil {
				return domainOutcome{}, true, domains.Diagnostic(synth.DiagCode, p.Span(), "%v", err)
			}
			names, err := p.Splice(&md, e)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record[p.Decl.Name] = map[string]any{"function": p.Name, "body": e.String(), "declarations": names}
		}
		if len(record) == 0 {
			return domainOutcome{}, false, nil
		}
		return domainOutcome{artifact: record, module: &md}, true, nil
	}
}
