// Package datalayout implements the data-layout passes of §13.3 as CORE
// rewrites the kernel re-admits, driven by attributes on data and
// structure declarations and on functions:
//
//	@[layout(soa)]          aos-to-soa: arrays of the structure become one
//	                        array per field
//	@[layout(tagged)]       tagged-repr: the cheapest proved word
//	                        representation (packed fields, a sentinel)
//	@[hot_fields(f, …)]     field-hotness: the hot fields first, so a scan
//	                        of them touches the record's first cache line
//	@[prefetch], @[prefetch(d)]
//	                        prefetch-place: a loop's gathers and long
//	                        strides get prefetch hints (d iterations
//	                        ahead, or the cost model's distance)
//	@[numa(node)]           numa-place: a function's regions (or its own
//	                        allocations) are placed on a NUMA node
package datalayout

import (
	"hilang/internal/core"
	"hilang/internal/domains"
)

// DiagCode is the diagnostic code of the data-layout passes.
const DiagCode = "domain-layout"

func attr(d *core.Decl, name string) ([]string, bool) {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return domains.AttributeArgs(a), true
		}
	}
	return nil, false
}
