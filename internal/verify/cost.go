package verify

import (
	"fmt"

	"hilang/internal/compiler"
	"hilang/internal/syntax"
)

// costFuel bounds a cost measurement.
const costFuel = 1_000_000_000

// Cost compares a program entry's declared cost grade (`[N]`, IR blocks
// executed) with what the reference interpreter measures for the run.
func Cost(p Program) []Case {
	f, err := parse(p.Src)
	if err != nil {
		return []Case{{Name: p.Path, Mode: "cost", Status: "fail", Detail: err.Error()}}
	}
	e := entryDecl(f)
	if e == nil {
		return nil
	}
	// `fn main : Int [N]` grades the result type; `! row [N]` the decl.
	g := e.Grade
	if g == nil && e.Result != nil {
		g = e.Result.Grade
	}
	if g == nil || g.Kind != syntax.GradeInt {
		return nil
	}
	c := Case{Name: p.Path + ":" + e.Name, Mode: "cost"}
	o := p.Opt
	o.SourcePath = p.Path
	res, rep, err := compiler.Interpret(p.Src, o, nil, costFuel, nil)
	switch {
	case err != nil:
		c.Status, c.Detail = "fail", err.Error()+": "+firstError(rep.Diagnostics)
	case uint64(res.Steps) > g.Value:
		c.Status, c.Detail = "fail", fmt.Sprintf("measured %d blocks, declared %d", res.Steps, g.Value)
	default:
		c.Status, c.Detail = "pass", fmt.Sprintf("measured %d blocks within the declared %d", res.Steps, g.Value)
	}
	return []Case{c}
}
