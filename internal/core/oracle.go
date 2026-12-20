package core

import (
	"fmt"

	"hilang/internal/core/track"
	"hilang/internal/hash"
)

// oracle answers the arithmetic questions checking asks — does a goal
// follow from hypotheses? — from the module's proved obligations: one
// whose certificate checkCertificates replayed and which proves the goal
// under hypotheses among the question's settles it (covered). Admission
// never searches: a question no obligation settles is answered no where
// checking decides it (simplification, an absurd case), and fails where
// checking requires it (a decrease goal, a resource bound).
//
// Certification (certify_admission.go) runs the same checks with search
// set: it proves a question no obligation settles and records the
// certificate as a new obligation of the module, so admission later
// settles it from the record. Outside admission (elaboration, tactics,
// the passes) search proves without recording.
type oracle struct {
	proved *track.Table[[]*Obligation]
	// search proves goal from hyps (and the 64-bit range of the atoms in
	// ints); explain asks for the reason of a failure, which a decision
	// does not need. Admission never sets it.
	search func(goal string, hyps, ints []string, explain bool) error
	// settled, when set, collects the questions settled from records (a
	// theorem's check, whose memo must find them settled again).
	settled *[]question
}

// question is one question an oracle settled.
type question struct {
	goal       string
	hyps, ints []string
}

// certified reports why goal is not settled from hyps and the range of
// ints, or nil when it is.
func (o *oracle) certified(goal string, hyps, ints []string) error {
	return o.settle(goal, hyps, ints, true)
}

// proves reports whether goal is settled from hyps.
func (o *oracle) proves(goal string, hyps []string) bool {
	return o.settle(goal, hyps, nil, false) == nil
}

func (o *oracle) settle(goal string, hyps, ints []string, explain bool) error {
	if o == nil {
		return fmt.Errorf("no certificate proves %s", goal)
	}
	if o.proved != nil && covered(o.proved, goal, hyps, ints) {
		if o.settled != nil {
			*o.settled = append(*o.settled, question{goal, hyps, ints})
		}
		return nil
	}
	if o.search != nil {
		return o.search(goal, hyps, ints, explain)
	}
	return fmt.Errorf("no certificate of the module proves %s under its hypotheses", goal)
}

// settles reports whether o's records settle every question of qs: a
// theorem's memo entry stands only where the module still records what
// its check read.
func (o *oracle) settles(qs []question) bool {
	for _, q := range qs {
		if o.proved == nil || !covered(o.proved, q.goal, q.hyps, q.ints) {
			return false
		}
	}
	return true
}

// covered reports whether a proved obligation proves goal under
// hypotheses among hyps and the range facts of ints.
func covered(proved *track.Table[[]*Obligation], goal string, hyps, ints []string) bool {
	obligations := proved.At(goal)
	if len(obligations) == 0 {
		return false
	}
	allowed := make(map[string]bool, len(hyps)+2*len(ints))
	for _, h := range hyps {
		allowed[h] = true
	}
	for _, h := range rangeFacts(ints) {
		allowed[h] = true
	}
	for _, o := range obligations {
		ok := true
		for _, a := range o.Assumptions {
			if !allowed[a] {
				ok = false
				break
			}
		}
		if ok {
			return true
		}
	}
	return false
}

// certification is what a certifying run of the checks adds to
// admission's (certifyAdmission): the oracle's search, and the measure
// search for a recursive function without a recorded measure. Admission
// runs with none.
type certification struct {
	search  func(goal string, hyps, ints []string, explain bool) error
	propose func(k *kenv, d *Decl, group []*Decl, calls [][]recCall, ctxs []*pctx, source hash.Hash, dp *decreaseProofs) (map[string]measure, error)
}
