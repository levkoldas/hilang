package datalayout

import (
	"fmt"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/linmem"
	"hilang/internal/domains/rewrite"
	"hilang/internal/ir"
)

// Placement is one allocation scope numa-place put on a node.
type Placement struct {
	Decl string
	Node int64
	// Scope is "region" (a region the function creates) or "call" (the
	// function's own allocations, when it creates no region).
	Scope string
	// Bytes is the scope's footprint bound: the arena bytes placed.
	Bytes int64
}

// maxNode is the highest node a 64-bit mask names.
const maxNode = 63

// PlaceNUMA is numa-place (IMPLEMENTATION.md §13.3) for functions marked
// @[numa(node)]: every region the function creates, or, when it creates
// none, the function's own allocations, is placed on the node. The arena
// is a bump allocator, so a scope's memory is the footprint-grade bound
// of its body starting at the arena pointer where it begins; the scope
// gets `numa_bind node bytes` first, which on Linux binds those pages to
// the node (mbind, moving pages already touched) and elsewhere does
// nothing. A scope whose footprint has no static bound is rejected: the
// pass must know the bytes it places. Placement changes no value, so the
// kernel re-admits the rewrite.
func PlaceNUMA(v *domains.View) (*core.ModuleData, []Placement, error) {
	var report []Placement
	var out *core.ModuleData
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		args, ok := attr(d, "numa")
		if !ok {
			continue
		}
		if len(args) != 1 {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[numa(node)] takes one node number", d.Name)
		}
		node, err := strconv.ParseInt(args[0], 10, 64)
		if err != nil || node < 0 || node > maxNode {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: NUMA node %q is not a node number 0–%d", d.Name, args[0], maxNode)
		}
		if d.Kind != "fn" || d.Body == nil {
			return nil, nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[numa(node)] applies to functions", d.Name)
		}
		var ferr error
		place := func(scope string, body *core.Term) *core.Term {
			bytes, why, err := linmem.TermBytes(v, body)
			switch {
			case err != nil:
				ferr = err
				return body
			case bytes == linmem.Unbounded:
				ferr = domains.Diagnostic(DiagCode, body.Span, "%s: the %s placed on node %d has no static footprint (%s)", d.Name, scope, node, why)
				return body
			}
			report = append(report, Placement{Decl: d.Name, Node: node, Scope: scope, Bytes: bytes})
			if bytes == 0 {
				return body // nothing allocated: nothing to place
			}
			return rewrite.Let(fmt.Sprintf("numa$%d", len(report)), numaBind(node, bytes, body.Span), body)
		}
		regions := false
		body := rewrite.Term(d.Body, func(t *core.Term) (*core.Term, bool) {
			if t.Kind != core.KNewRegion || len(t.Args) != 1 {
				return nil, false
			}
			regions = true
			r := *t
			r.Args = []*core.Term{place("region", t.Args[0])}
			return &r, true
		})
		if !regions {
			body = place("call", d.Body)
		}
		if ferr != nil {
			return nil, nil, ferr
		}
		if out == nil {
			md := *v.Data
			md.Decls = append([]core.Decl(nil), v.Data.Decls...)
			out = &md
		}
		out.Decls[i].Body = body
	}
	return out, report, nil
}

func numaBind(node, bytes int64, span ir.Span) *core.Term {
	t := rewrite.App(rewrite.Var("numa_bind", nil, span), rewrite.Con("Unit"), span, rewrite.Int(node, span), rewrite.Int(bytes, span))
	t.Effect = core.Row{Labels: []string{"alloc"}}
	return t
}
