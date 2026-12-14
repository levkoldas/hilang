package toolkit

import (
	"hilang/internal/domains"
	"hilang/internal/domains/codec"
	"hilang/internal/domains/online"
	"hilang/internal/domains/persist"
	"hilang/internal/domains/temporal"
)

// The data-type tools (hicodec, hipersistent, hionline) read the same
// typed domain view as the compiler's §30.4, §33.4 and §34.3 passes.

// checkCodec checks every std::codec Codec instance's proved round trip
// and runs its encode and decode on generated and the program's columns.
func checkCodec(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"codecs": 0, "columns": 0, "roundtrips": 0}}
	eachView(in, &r, "E.CODEC.ELABORATE", func(src Source, v *domains.View) {
		insts, err := codec.Instances(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.CODEC.LAW", err))
			return
		}
		r.Metrics["codecs"] += len(insts)
		cols, err := codec.Columns(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.CODEC.COLUMN", err))
			return
		}
		r.Metrics["columns"] += len(cols)
		cases, err := codec.VerifyRoundTrip(v, codec.FuzzInputs(cols, 24))
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.CODEC.ROUNDTRIP", err))
			return
		}
		for _, n := range cases {
			r.Metrics["roundtrips"] += n
		}
	})
	return r, domainExitCode(r)
}

// checkPersistent checks the Measured instances' laws, the Persistent
// nodes' cached measures, the Persist histories and the bitemporal
// histories.
func checkPersistent(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"measures": 0, "histories": 0, "bitemporal": 0}}
	eachView(in, &r, "E.PERSIST.ELABORATE", func(src Source, v *domains.View) {
		insts, err := persist.Measures(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.PERSIST.LAW", err))
		}
		r.Metrics["measures"] += len(insts)
		if _, err := persist.CheckCaches(v); err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.PERSIST.MEASURE", err))
		}
		gs, err := persist.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.PERSIST.HISTORY", err))
		}
		for _, g := range gs {
			r.Metrics["histories"]++
			for _, check := range []func() error{
				func() error { _, err := g.RunVector(); return err },
				func() error { _, err := g.RunFinger(); return err },
				func() error { _, err := g.CheckGhost(); return err },
				func() error { _, err := g.CheckDurable(); return err },
			} {
				if err := check(); err != nil {
					r.Findings = append(r.Findings, domainFindingOf(src, g.Decl, "E.PERSIST.HISTORY", err))
				}
			}
		}
		hs, err := temporal.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.PERSIST.TIME", err))
		}
		for _, h := range hs {
			r.Metrics["bitemporal"]++
			if err := h.CheckKeys(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, h.Decl, "E.PERSIST.TIME", err))
			} else if _, err := h.CheckNonOverlap(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, h.Decl, "E.PERSIST.TIME", err))
			}
		}
	})
	return r, domainExitCode(r)
}

// checkOnline checks every std::online pager's claimed competitive ratio
// against Belady's optimum on its requests.
func checkOnline(in domainInput) (domainReport, int) {
	r := domainReport{Metrics: map[string]int{"algorithms": 0, "ratios": 0}}
	eachView(in, &r, "E.ONLINE.ELABORATE", func(src Source, v *domains.View) {
		ps, err := online.Extract(v)
		if err != nil {
			r.Findings = append(r.Findings, domainFindingOf(src, "-", "E.ONLINE.PAGER", err))
			return
		}
		for _, p := range ps {
			r.Metrics["algorithms"]++
			if _, _, err := p.CheckCompetitive(); err != nil {
				r.Findings = append(r.Findings, domainFindingOf(src, p.Decl, "E.ONLINE.RATIO", err))
				continue
			}
			r.Metrics["ratios"]++
		}
	})
	return r, domainExitCode(r)
}
