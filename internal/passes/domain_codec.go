package passes

import (
	"strconv"

	"hilang/internal/domains"
	"hilang/internal/domains/codec"
	"hilang/internal/domains/persist"
)

// The compressed-data passes (§34.3) read the program's std::codec
// columns (`store xs` of a constant list) and Codec instances; the
// persistent-data passes read the std::persistent Measured instances, the
// Persistent nodes the program builds and its `Persist` histories.
var codecDomain = domainTable{
	location: "internal/domains/codec",
	subject:  "std::codec column or Codec instance, or std::persistent Measured instance, Persistent node or Persist operation",
	effects:  nil,
	passes: map[string]domainPass{
		"codec-law-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			insts, err := codec.Instances(v)
			if err != nil || len(insts) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, i := range insts {
				record[i.Decl.Name] = i.Proved
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"roundtrip-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			cols, err := codec.Columns(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			cases, err := codec.VerifyRoundTrip(v, codec.FuzzInputs(cols, 24))
			if err != nil || len(cases) == 0 {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: cases}, true, nil
		}},
		"compressed-op-verify": {class: Check, run: eachColumn(func(v *domains.View, c codec.Column) (any, error) {
			n, err := codec.VerifyOps(v, c)
			return map[string]any{"checks": uint64(n)}, err
		})},
		"codec-select": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			md, record, err := codec.SelectCodecs(v)
			if err != nil || len(record) == 0 {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"predicate-pushdown-lower": {class: Transform, run: pushdown("std::codec::countBelow")},
		"compressed-store-lower":   {class: Transform, run: pushdown("std::list::sum")},
		"simd-unpack-schedule": {class: Report, run: eachColumnReport(func(v *domains.View, c codec.Column) (map[string]any, error) {
			e, err := codec.Encode("delta", c.Values)
			if err != nil {
				return nil, err
			}
			// The deltas are bit-packed (frame of reference) and unpacked
			// 64 at a time into 8-lane vectors.
			packed, err := codec.Encode("for", e.Values)
			if err != nil {
				return nil, err
			}
			lanes, err := codec.UnpackSchedule(packed.Width)
			if err != nil {
				return nil, domains.Diagnostic(codec.DiagCode, c.Span, "%v", err)
			}
			return map[string]any{"width": uint64(packed.Width), "lanes": uint64(len(lanes))}, nil
		})},
		"compressed-layout-grade": {class: Report, run: eachColumnReport(func(v *domains.View, c codec.Column) (map[string]any, error) {
			best, sizes, err := codec.Select(c.Values)
			if err != nil {
				return nil, domains.Diagnostic(codec.DiagCode, c.Span, "%v", err)
			}
			out := map[string]any{"best": best, "raw_bytes": uint64(8 * len(c.Values))}
			for name, n := range sizes {
				out[name+"_bytes"] = uint64(n)
			}
			return out, nil
		})},
		"measure-index-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			insts, err := persist.Measures(v)
			if err != nil || len(insts) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, i := range insts {
				record[i.Decl.Name] = i.Proved
			}
			gs, err := persist.Extract(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			for _, g := range gs {
				if _, err := g.RunVector(); err != nil {
					return domainOutcome{}, true, err
				}
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"finger-tree-invariant-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			nodes, err := persist.CheckCaches(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			gs, err := persist.Extract(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			steps := 0
			for _, g := range gs {
				n, err := g.RunFinger()
				if err != nil {
					return domainOutcome{}, true, err
				}
				steps += n
			}
			if nodes == 0 && steps == 0 {
				return domainOutcome{}, false, nil
			}
			return domainOutcome{artifact: map[string]any{"cached_nodes": uint64(nodes), "finger_steps": uint64(steps)}}, true, nil
		}},
		"structural-sharing-verify": {class: Check, run: eachHistory(func(g persist.Program) (any, error) {
			r, err := g.RunVector()
			return map[string]any{"versions": uint64(r.Versions)}, err
		})},
		"transient-batch-verify": {class: Check, run: eachHistory(func(g persist.Program) (any, error) {
			r, err := g.RunVector()
			return map[string]any{"copied": uint64(r.Copied)}, err
		})},
		"ghost-ownership-check": {class: Check, run: eachHistory(func(g persist.Program) (any, error) {
			n, err := g.CheckGhost()
			return map[string]any{"mutations": uint64(n)}, err
		})},
		"durable-linearizability-check": {class: Check, run: eachHistory(func(g persist.Program) (any, error) {
			n, err := g.CheckDurable()
			return map[string]any{"completed": uint64(n)}, err
		})},
		"persistent-vector-lower": {class: Report, run: historyReport(func(g persist.Program) (map[string]any, error) {
			r, err := g.RunVector()
			return map[string]any{"size": uint64(r.Size), "branching": uint64(32), "contents": int64s(r.Contents)}, err
		})},
		"path-copy-grade": {class: Report, run: historyReport(func(g persist.Program) (map[string]any, error) {
			r, err := g.RunVector()
			return map[string]any{"copied": uint64(r.Copied), "updates": uint64(r.Updates), "sharing_permille": uint64(r.Sharing)}, err
		})},
	},
}

func int64s(xs []int64) []any {
	out := make([]any, len(xs))
	for i, x := range xs {
		out[i] = x
	}
	return out
}

func eachColumn(fn func(*domains.View, codec.Column) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		cols, err := codec.Columns(v)
		if err != nil || len(cols) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(cols))
		for _, c := range cols {
			r, err := fn(v, c)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": c.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func eachColumnReport(fn func(*domains.View, codec.Column) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		cols, err := codec.Columns(v)
		if err != nil || len(cols) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(cols))
		fields := map[string]any{}
		for i, c := range cols {
			r, err := fn(v, c)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": c.Decl, "result": r})
			fields[columnKey(c, i)] = r
		}
		return domainOutcome{artifact: record, fields: fields}, true, nil
	}
}

func columnKey(c codec.Column, i int) string { return c.Decl + "#" + strconv.Itoa(i) }

func pushdown(outer string) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		md, n, err := codec.Pushdown(v, outer)
		if err != nil || n == 0 {
			return domainOutcome{}, err != nil, err
		}
		return domainOutcome{artifact: map[string]any{"rewritten": uint64(n)}, module: &md}, true, nil
	}
}

func eachHistory(fn func(persist.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := persist.Extract(v)
		if err != nil || len(gs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(gs))
		for _, g := range gs {
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": g.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func historyReport(fn func(persist.Program) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := persist.Extract(v)
		if err != nil || len(gs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(gs))
		fields := map[string]any{}
		for _, g := range gs {
			r, err := fn(g)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": g.Decl, "result": r})
			fields[g.Decl] = r
		}
		return domainOutcome{artifact: record, fields: fields}, true, nil
	}
}
