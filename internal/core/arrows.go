package core

import (
	"strconv"

	"hilang/internal/syntax"
)

// effectfulRowLabels are the labels of the default row of an effectful
// arrow `A => B` (specification §1.5, the default chosen in §9): the
// arrow is `A ! {io, state<World> | ρ} B`.
var effectfulRowLabels = []string{"io", "state<World>"}

// arrowRow is the latent row of an elaborated arrow type: none for `->`;
// for `=>`, the default effectful row with a row variable of its own, so
// that the arrow is effect polymorphic beyond its default labels.
func (e *elaborator) arrowRow(t *syntax.TypeExpr, pi *Term) Row {
	if t.Kind != syntax.TypeArrow || t.Name != syntax.EffectfulArrow {
		return Row{}
	}
	return e.expandRow(Row{Labels: effectfulRowLabels, Tail: "ρ⇒" + strconv.FormatUint(uint64(pi.ID), 10)})
}
