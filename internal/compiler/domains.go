package compiler

import (
	"hilang/internal/ir"
	"hilang/internal/pass"
	"hilang/internal/passes"
)

// emitDomain writes a domain artifact (passes.DomainEmits) from the
// module's typed domain view. The emitters of the domain tables validate
// every artifact before returning it: constraint systems against a
// witness, RTL by simulation against the design's dataflow, OpenQASM by
// reading it back.
func emitDomain(ctx *pass.Context, emit string, m ir.Module) ([]byte, error) {
	v, err := ctx.DomainView(m.Data)
	if err != nil {
		return nil, err
	}
	return passes.EmitDomain(emit, v)
}
