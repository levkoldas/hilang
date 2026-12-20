package backend

import (
	"slices"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// SchedRegion is one region the list scheduler (schedule.go) reorders: a
// barrier-free run of instructions of a block of the out-of-SSA program,
// before register allocation, with its dependence graph, the target's
// latencies and the order the list scheduler chooses. It lets the
// combinatorial scheduler (internal/domains/combsched) solve the same
// problem exactly and compare.
type SchedRegion struct {
	Function, Block string
	Insts           []Inst
	// Succ[i] are the instructions that must follow i (register RAW, WAR
	// and WAW dependences and the order of effects).
	Succ [][]int
	// Latency[i] is the result latency of instruction i in cycles.
	Latency []int
	// Defs[i] is the register instruction i defines (-1: none) and
	// Uses[i] the registers it reads.
	Defs []int
	Uses [][]int
	// List is the list scheduler's order; Limit the number of live values
	// it keeps below the register file.
	List  []int
	Limit int
}

// SchedulingRegions compiles md through Emit's pipeline up to the list
// scheduler and returns every region it would reorder, with its order,
// and the report of the compilation.
func SchedulingRegions(md core.ModuleData, o Options, engine *query.Engine) ([]SchedRegion, Report, error) {
	m, report, err := Lower(md, hash.Bytes(core.Encode(md)), o, engine)
	if err != nil {
		return nil, report, err
	}
	if err := lowerFromSSA(m, &report); err != nil {
		return nil, report, err
	}
	limit := scheduleLimit(regFileOf(m))
	var out []SchedRegion
	for _, fn := range m.Functions {
		for _, b := range fn.Blocks {
			forEachRegion(b.Insts, func(region []Inst) {
				insts := slices.Clone(region)
				succ, preds, ok := scheduleDeps(insts)
				if !ok {
					return
				}
				r := SchedRegion{Function: fn.Name, Block: b.Label, Insts: insts, Limit: limit,
					Succ: make([][]int, len(insts)), Latency: make([]int, len(insts)),
					Defs: make([]int, len(insts)), Uses: make([][]int, len(insts))}
				for i := range insts {
					for _, s := range succ[i] {
						r.Succ[i] = append(r.Succ[i], int(s))
					}
					r.Latency[i] = latency(insts[i].Op, m.Target)
					r.Defs[i] = -1
					if insts[i].Dst.Kind == VReg {
						r.Defs[i] = insts[i].Dst.ID
					}
					forEachUse(&insts[i], func(v *Value) {
						if v.Kind == VReg && !slices.Contains(r.Uses[i], v.ID) {
							r.Uses[i] = append(r.Uses[i], v.ID)
						}
					})
				}
				r.List = listOrder(insts, succ, preds, m.Target, limit)
				out = append(out, r)
			})
		}
	}
	return out, report, nil
}
