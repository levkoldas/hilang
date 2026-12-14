package passes

import (
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/datalayout"
	"hilang/internal/domains/linmem"
	"hilang/internal/domains/netio"
)

// linmemDomain is §13.2's footprint grade; the section's other passes are
// the CORE mid-end's and the backend's (registry.go).
var linmemDomain = domainTable{
	location: "internal/domains/linmem",
	subject:  "function for this pass",
	passes: map[string]domainPass{
		"footprint-grade": {class: Check, run: checkRecord(linmem.Grades)},
	},
}

// layoutDomain is §13.3: attribute-driven layout rewrites of CORE.
var layoutDomain = domainTable{
	location: "internal/domains/datalayout",
	subject:  "declaration with a layout, prefetch or numa attribute for this pass",
	passes: map[string]domainPass{
		"field-hotness":  {class: Transform, run: layoutTransform(datalayout.HotFields)},
		"aos-to-soa":     {class: Transform, run: layoutTransform(datalayout.ToSoA)},
		"tagged-repr":    {class: Transform, run: layoutTransform(datalayout.Tag)},
		"prefetch-place": {class: Transform, run: layoutTransform(datalayout.PlacePrefetch)},
		"numa-place":     {class: Transform, run: layoutTransform(datalayout.PlaceNUMA)},
	},
}

// layoutTransform runs a rewrite that returns the new module (nil: nothing
// to do) and its record.
func layoutTransform[T any](rw func(*domains.View) (*core.ModuleData, []T, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		md, rec, err := rw(v)
		if err != nil || md == nil {
			return domainOutcome{}, err != nil, err
		}
		return domainOutcome{artifact: rec, module: md}, true, nil
	}
}

// netioDomain is §13.5's I/O lowering over std::io's Io effect.
var netioDomain = domainTable{
	location: "internal/domains/netio",
	subject:  "write of a concatenated buffer or @[poll] read for this pass",
	passes: map[string]domainPass{
		"zero-copy-lower": {class: Transform, run: layoutTransform(netio.ZeroCopy)},
		"poll-vs-intr":    {class: Transform, run: layoutTransform(netio.PollReads)},
	},
}
