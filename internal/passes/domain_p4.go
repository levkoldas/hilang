package passes

import (
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/mech"
	"hilang/internal/domains/p4"
	"hilang/internal/domains/splice"
	"hilang/internal/hash"
)

func p4Decl(g p4.Program) string     { return g.Decl }
func mechDecl(m *mech.Market) string { return m.Decl }

// switchP4 compiles a verified pipeline to P4₁₆ and validates the source
// (p4test when installed, recorded in the outcome).
func switchP4(g p4.Program) (string, int, domains.External, error) {
	n, err := g.CheckSwitch()
	if err != nil {
		return "", 0, domains.External{}, err
	}
	src, err := g.P4()
	if err != nil {
		return "", 0, domains.External{}, domains.Diagnostic(p4.DiagCode, g.Span, "%v", err)
	}
	ext, err := p4.ValidateP4(src)
	if err != nil {
		return "", 0, domains.External{}, domains.Diagnostic(p4.DiagCode, g.Span, "%s: the generated P4 is invalid: %v", g.Decl, err)
	}
	return src, n, ext, nil
}

// The switch (§28.4 p4) and mechanism (§28.4 mech) passes read the std::p4
// P4 and std::mech Market operations.
var p4Domain = domainTable{
	location: "internal/domains/p4",
	effects:  []string{"P4", "Market"},
	passes: map[string]domainPass{
		"p4-parse-verify": {class: Check, run: eachOf(p4.Extract, p4Decl, func(_ *domains.View, g p4.Program) (any, error) {
			names := sortedParsers(g)
			for _, n := range names {
				if err := g.CheckParserTermination(n); err != nil {
					return nil, err
				}
			}
			out := map[string]any{"parsers": names}
			// Every parser must agree with the switch's (the first).
			for _, n := range names[min(1, len(names)):] {
				k, err := g.ParsersEquivalent(names[0], n)
				if err != nil {
					return nil, err
				}
				out["equivalent_on_packets"] = uint64(k)
			}
			return out, nil
		})},
		"match-action-verify": {class: Check, run: eachOf(p4.Extract, p4Decl, func(_ *domains.View, g p4.Program) (any, error) {
			n, err := g.CheckPolicies()
			return map[string]any{"packets": uint64(n)}, err
		})},
		"stateful-packet-verify": {class: Check, run: eachOf(p4.Extract, p4Decl, func(_ *domains.View, g p4.Program) (any, error) {
			n, err := g.CheckStateful()
			return map[string]any{"register_states": uint64(n)}, err
		})},
		"whole-switch-verify": {class: Check, run: eachOf(p4.Extract, p4Decl, func(_ *domains.View, g p4.Program) (any, error) {
			src, n, ext, err := switchP4(g)
			return map[string]any{"cases": uint64(n), "p4_digest": hash.Bytes([]byte(src)).String(), "external": ext.Record()}, err
		})},
		"ic-refinement-check": {class: Check, run: eachOf(mech.Extract, mechDecl, func(_ *domains.View, m *mech.Market) (any, error) {
			n, err := m.CheckIC()
			return map[string]any{"deviations_checked": uint64(n)}, err
		})},
		"monotonicity-infer": {class: Check, run: eachOf(mech.Extract, mechDecl, func(_ *domains.View, m *mech.Market) (any, error) {
			n, err := m.CheckMonotone()
			return map[string]any{"thresholds": uint64(n)}, err
		})},
		"payment-synth": {class: Transform, run: paymentSynth},
		"tie-break-verify": {class: Check, run: eachOf(mech.Extract, mechDecl, func(_ *domains.View, m *mech.Market) (any, error) {
			n, err := m.CheckTies()
			return map[string]any{"ties": uint64(n)}, err
		})},
	},
	emitters: map[string]domainEmitter{
		// The switch's pipeline in P4₁₆ for v1model, emitted only once the
		// whole-switch theorem holds and validated (p4test when installed).
		"p4": func(v *domains.View) ([]byte, error) {
			gs, err := p4.Extract(v)
			if err != nil {
				return nil, err
			}
			if err := single("p4", "std::p4 pipeline", len(gs)); err != nil {
				return nil, err
			}
			src, _, _, err := switchP4(gs[0])
			return []byte(src), err
		},
	},
}

func sortedParsers(g p4.Program) []string {
	out := make([]string, 0, len(g.Parsers))
	for n := range g.Parsers {
		out = append(out, n)
	}
	slices.Sort(out)
	return out
}

// paymentSynth adds each mechanism's critical-value payment to the module
// as HILANG code (mech.Market.PaymentSource), after checking the generated
// function, evaluated on every profile, against the critical values the
// analysis proves truthful and individually rational.
func paymentSynth(v *domains.View) (domainOutcome, bool, error) {
	ms, err := mech.Extract(v)
	if err != nil || len(ms) == 0 {
		return domainOutcome{}, err != nil, err
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	record := make([]any, 0, len(ms))
	for _, m := range ms {
		src, name := m.PaymentSource()
		gen, err := splice.Elaborate(src)
		if err != nil {
			return domainOutcome{}, true, err
		}
		names, err := splice.Add(&out, gen, m.Span)
		if err != nil {
			return domainOutcome{}, true, err
		}
		gv := domains.Load(&out)
		ev := gv.Evaluator()
		pay := func(bids []int, i int) (int, error) {
			call := &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: name}, {Kind: core.KVar, Name: "allocate"}, mech.IntList(gv, bids),
				{Kind: core.KLit, Name: "int", Text: strconv.Itoa(i)}}}
			got, ok := ev.Eval(call, map[string]domains.Value{"allocate": m.Rule})
			if !ok {
				return 0, domains.Diagnostic(mech.DiagCode, m.Span, "%s: the synthesized payment does not evaluate on %v", m.Decl, bids)
			}
			return int(got.Int), nil
		}
		n, err := m.SynthesizePayments(pay)
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": m.Decl, "functions": names, "result": map[string]any{"deviations_checked": uint64(n)}})
	}
	return domainOutcome{artifact: record, module: &out}, true, nil
}
