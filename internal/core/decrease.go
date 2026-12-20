package core

import (
	"fmt"

	"hilang/internal/hash"
)

// decreaseGoal is one obligation of a termination proof: at a recursive
// call, a component of the caller's metric is non-negative, or the
// callee's metric is lexicographically smaller.
type decreaseGoal struct {
	formula *Formula
	ctx     *pctx // the caller's context and the call's path condition
	call    recCall
	metric  *Term
}

// decreaseProofs proves decrease goals. A function with a decreasing_by
// script has its goals proved by the script's tactics while it is
// elaborated (byScript), each proof checked by the kernel and kept as the
// function's DecreaseProof (found); on admission the kernel checks that
// DecreaseProof proves the goals it derives, in order. The goals of the
// other functions are certified by the arithmetic prover.
type decreaseProofs struct {
	env *proofEnv
	// scripts names the functions with a decreasing_by script, whose
	// tactics byScript runs (proveByScript). Only elaboration sets them:
	// admission runs no tactic.
	scripts  map[string]bool
	byScript func(d *Decl, goals []decreaseGoal, source hash.Hash) error
	found    map[string]*Proof
	// propose finds and records the measures of a recursion group none of
	// whose members records one (proposeMeasures); only certification
	// sets it. Admission rejects such a group.
	propose func(k *kenv, d *Decl, group []*Decl, calls [][]recCall, ctxs []*pctx, source hash.Hash, dp *decreaseProofs) (map[string]measure, error)
}

// decreaseFailure reports the decrease goal g of a call failing.
func decreaseFailure(g decreaseGoal, err error) error {
	return fmt.Errorf("the call %s does not decrease %s: %s fails: %w", g.call, g.metric, g.formula, err)
}

// scripted reports whether d's decrease is proved by a script.
func (dp *decreaseProofs) scripted(d *Decl) bool {
	return d.DecreaseProof != nil || dp != nil && dp.scripts[d.Name]
}

// unused rejects a decreasing_by script left with nothing to prove.
func (dp *decreaseProofs) unused(d *Decl, why string) error {
	if !dp.scripted(d) {
		return nil
	}
	return typeError(d.Span, "decreasing_by of %s proves nothing: %s %s", d.Name, d.Name, why)
}

func (dp *decreaseProofs) prove(d *Decl, goals []decreaseGoal, source hash.Hash) error {
	switch {
	case d.DecreaseProof != nil:
		p := d.DecreaseProof
		if p.Kind != PDecrease || len(p.Args) != len(goals) {
			return fmt.Errorf("the decrease proof of %s proves %d goals, not its %d decrease goals", d.Name, len(p.Args), len(goals))
		}
		for i, g := range goals {
			if err := dp.env.check(p.Args[i], g.formula, g.ctx, 0); err != nil {
				return decreaseFailure(g, err)
			}
		}
		return nil
	case dp != nil && dp.scripts[d.Name]:
		return dp.byScript(d, goals, source)
	}
	for _, g := range goals {
		if err := dp.env.k.oracle.certified(g.formula.String(), g.ctx.hyps, nil); err != nil {
			return decreaseFailure(g, err)
		}
	}
	return nil
}
