package passes

import (
	"math"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/federated"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
)

// The federated passes (§32.3) read the std::federated protocols the
// module's functions perform.
var federatedDomain = domainTable{
	location: "internal/domains/federated",
	subject:  "std::federated protocol (operations of Federated)",
	effects:  []string{"Federated"},
	passes: map[string]domainPass{
		"federated-round-check": {class: Check, run: eachFederated(func(f federated.Program) (any, error) {
			n, err := f.CheckRounds()
			return map[string]any{"rounds": uint64(n)}, err
		})},
		"shared-state-factor-check": {class: Check, run: eachFederated(func(f federated.Program) (any, error) {
			return map[string]any{"phases": uint64(len(f.Phases))}, f.CheckFactorization()
		})},
		"aggregation-mergeability": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := federated.Extract(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			r, err := federated.Mergeability(v, ps)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: r}, true, nil
		}},
		"ddp-account": {class: Check, run: eachFederated(func(f federated.Program) (any, error) {
			p, err := f.Account()
			return map[string]any{"epsilon_milli": uint64(math.Ceil(p.Epsilon * 1000)), "order_milli": uint64(p.Alpha * 1000)}, err
		})},
		"byzantine-filter-verify": {class: Check, run: eachAggregate(federated.CheckByzantine)},
		"verifiable-agg-check":    {class: Check, run: eachAggregate(federated.CheckVerifiable)},
		"dropout-robust-check":    {class: Check, run: eachAggregate(federated.CheckDropouts)},
		"secagg-lower": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := federated.Extract(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			out := *v.Data
			out.Decls = append([]core.Decl(nil), v.Data.Decls...)
			var record []any
			done := map[string]bool{}
			for _, f := range ps {
				for _, p := range f.Phases {
					if p.Op != "upload" || p.Round.Threshold == 0 {
						continue
					}
					key := f.Decl + "|" + p.Value.String()
					if done[key] {
						continue
					}
					done[key] = true
					name := domains.FreshName(&out, f.Decl+"_mask")
					src, err := federated.SecureSum(v, name, p.Round, p.Span)
					if err != nil {
						return domainOutcome{}, true, err
					}
					gen, err := splice.Elaborate(src)
					if err != nil {
						return domainOutcome{}, true, domains.Diagnostic(federated.DiagCode, p.Span, "%v", err)
					}
					if _, err := splice.Add(&out, gen, p.Span); err != nil {
						return domainOutcome{}, true, err
					}
					record = append(record, map[string]any{"protocol": f.Decl, "clients": uint64(p.Round.Clients),
						"pairs": uint64(p.Round.Clients * (p.Round.Clients - 1) / 2), "threshold": uint64(p.Round.Threshold), "function": typed.Decl(&out, name).Name})
				}
			}
			if len(record) == 0 {
				return domainOutcome{}, false, nil
			}
			return domainOutcome{artifact: record, module: &out}, true, nil
		}},
	},
}

func eachFederated(fn func(federated.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ps, err := federated.Extract(v)
		if err != nil || len(ps) == 0 {
			return domainOutcome{}, err != nil, err
		}
		out := map[string]any{}
		for _, f := range ps {
			r, err := fn(f)
			if err != nil {
				return domainOutcome{}, true, err
			}
			out[f.Decl] = r
		}
		return domainOutcome{artifact: out}, true, nil
	}
}

// eachAggregate checks the configuration of every round at its
// aggregation.
func eachAggregate(check func(federated.Phase) error) domainRun {
	return eachFederated(func(f federated.Program) (any, error) {
		n := 0
		for _, p := range f.Phases {
			if p.Op != "aggregate" {
				continue
			}
			if err := check(p); err != nil {
				return nil, err
			}
			n++
		}
		return map[string]any{"rounds": uint64(n)}, nil
	})
}
