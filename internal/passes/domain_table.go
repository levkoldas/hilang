package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/table"
)

// The table passes (§21.5, §17.9 query-typecheck) read the program's
// constant std::table tables and its std::table queries.
var tableDomain = domainTable{
	location: "internal/domains/table",
	subject:  "std::table table or query",
	passes: map[string]domainPass{
		"table-schema-infer": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ts, err := table.Tables(v)
			if err != nil || len(ts) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, t := range ts {
				cols, err := table.Infer(t)
				if err != nil {
					return domainOutcome{}, true, err
				}
				record[t.Decl] = columnsRecord(cols)
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"table-op-typecheck": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			qs, err := table.Queries(v)
			if err != nil || len(qs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := make([]any, 0, len(qs))
			for _, q := range qs {
				record = append(record, map[string]any{"decl": q.Decl, "op": q.Op, "rows": uint64(q.Schema.Rows), "columns": columnsRecord(q.Schema.Columns)})
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"query-typecheck": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			qs, err := table.Queries(v)
			if err != nil || len(qs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			n, err := table.Validate(v, qs)
			return domainOutcome{artifact: map[string]any{"queries": uint64(len(qs)), "values_checked": uint64(n)}}, true, err
		}},
		"dataframe-fuse": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			md, fused, err := table.Fuse(v)
			if err != nil || len(fused) == 0 {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: map[string]any{"fused": fused}, module: &md}, true, nil
		}},
	},
}

func columnsRecord(cols []table.Column) []any {
	out := make([]any, 0, len(cols))
	for _, c := range cols {
		out = append(out, map[string]any{"name": c.Name, "min": c.Min, "max": c.Max, "unique": c.Unique, "key": c.Key})
	}
	return out
}
