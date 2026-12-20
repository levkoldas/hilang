package backend

import (
	"fmt"
	"slices"
)

// The deterministic-reclamation checks of §30.3 over the final MIR (the
// optimized SSA every code generator starts from). Memory is reclaimed in
// exactly four ways: OpFreeTop releases a linear array at its last use,
// OpRegionExit resets a region's arena, an evacuation (hi%region%K,
// evacuate.go) resets it past the copy of the region's result, and
// process exit. Each check is a validation stage of its own; a failure
// rejects the compilation.
//
//	reclaim-drop      every array is released at most once on every path
//	                  (no double drop); with the regions stage's rule 3 (no
//	                  use after a release) each drop dominates no live use
//	reclaim-region    every region is entered and reset exactly once on
//	                  every path that returns, with no reset of a region
//	                  that is not open; every allocation made while a region
//	                  is open is covered by that region's reset. Paths with
//	                  different open regions join only where what follows
//	                  touches no region or allocation and ends the process
//	                  (a function's shared overflow exit)
//	reclaim-align     drops and resets agree: no array allocated inside a
//	                  region is released after the region was reset (it
//	                  would be reclaimed twice)
//	reclaim-implicit  no implicit reclamation exists: every call targets a
//	                  function of the module or a declared external, and
//	                  the only memory operations are allocation, loads and
//	                  stores, region marks and resets and array releases —
//	                  no refcount, barrier, finalizer or collector entry
const (
	stageReclaimDrop     = "reclaim-drop"
	stageReclaimRegion   = "reclaim-region"
	stageReclaimAlign    = "reclaim-align"
	stageReclaimImplicit = "reclaim-implicit"
)

// reclaimStages are the reclamation checks' validation stages.
var reclaimStages = []string{stageReclaimDrop, stageReclaimRegion, stageReclaimAlign, stageReclaimImplicit}

// reclaimState is the dataflow fact at a program point.
type reclaimState struct {
	open  []int        // open region tokens, innermost last
	freed map[int]bool // allocation origins released on some path
	// mixed is set when paths with different open regions join: only code
	// that touches no region or allocation and ends the process (a shared
	// trap exit) may follow.
	mixed *regionConflict
}

// regionConflict is the first join of paths with different open regions.
type regionConflict struct {
	at   int
	a, b []int
}

func (s reclaimState) clone() reclaimState {
	f := make(map[int]bool, len(s.freed))
	for k := range s.freed {
		f[k] = true
	}
	return reclaimState{open: slices.Clone(s.open), freed: f, mixed: s.mixed}
}

// ReclaimCounts are what the reclamation checks verified.
type ReclaimCounts struct {
	Drops, Regions, Allocations, Calls int
}

// verifyReclaim runs the four checks on every function of m.
func verifyReclaim(m *Module, sums map[string]*modRef) (ReclaimCounts, error) {
	var total ReclaimCounts
	defined := map[string]bool{}
	for i := range m.Functions {
		defined[m.Functions[i].Name] = true
	}
	for i := range m.Functions {
		c, err := verifyFunctionReclaim(&m.Functions[i], defined, m.External, sums)
		if err != nil {
			return total, err
		}
		total.Drops += c.Drops
		total.Regions += c.Regions
		total.Allocations += c.Allocations
		total.Calls += c.Calls
	}
	return total, nil
}

func verifyFunctionReclaim(fn *Function, defined map[string]bool, external map[string]Signature, sums map[string]*modRef) (ReclaimCounts, error) {
	var counts ReclaimCounts
	fail := func(stage string, b int, format string, args ...any) error {
		return fmt.Errorf("backend: %s: %s/%s: %s", stage, fn.Name, fn.Blocks[b].Label, fmt.Sprintf(format, args...))
	}
	// reclaim-implicit is a scan.
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			inst := &fn.Blocks[bi].Insts[ii]
			if inst.Op == OpCall {
				counts.Calls++
				if !defined[inst.Target] {
					if _, ok := external[inst.Target]; !ok {
						return counts, fail(stageReclaimImplicit, bi, "call of %s, which is neither a function of the module nor a declared external", inst.Target)
					}
				}
			}
			if inst.Op == OpAlloc {
				counts.Allocations++
			}
		}
	}
	if len(fn.Blocks) == 0 {
		return counts, nil
	}
	o := originsOf(fn, sums)
	single := func(v Value) (int, bool) {
		k, n := -1, 0
		o.of(v).forEach(func(x int) {
			k = x
			n++
		})
		return k, n == 1 && k != originUnknown
	}
	c := reachableCFG(fn)
	allocRegion := map[int]int{} // allocation origin → innermost open region token, -1 for none
	in := make([]*reclaimState, len(fn.Blocks))
	in[0] = &reclaimState{freed: map[int]bool{}}
	work := []int{0}
	queued := make([]bool, len(fn.Blocks))
	queued[0] = true
	visits := make([]int, len(fn.Blocks))
	for len(work) > 0 {
		b := work[0]
		work = work[1:]
		queued[b] = false
		if visits[b]++; visits[b] > 4*len(fn.Blocks)+8 {
			return counts, fail(stageReclaimRegion, b, "the region analysis does not converge")
		}
		s := in[b].clone()
		blk := &fn.Blocks[b]
		mixed := func() error {
			m := s.mixed
			return fail(stageReclaimRegion, m.at, "paths reach it with different open regions %v and %v: a region is not reset exactly once on every path", tokens(m.a), tokens(m.b))
		}
		for ii := range blk.Insts {
			inst := &blk.Insts[ii]
			token, exit := regionExitToken(inst)
			if s.mixed != nil && (exit || inst.Op == OpRegionEnter || inst.Op == OpAlloc || inst.Op == OpFreeTop) {
				return counts, mixed()
			}
			if exit {
				// A reset, or an evacuation, which resets the region past
				// the copy of its result.
				at := slices.Index(s.open, token.ID)
				if at < 0 {
					return counts, fail(stageReclaimRegion, b, "reset of region v%d, which is not open (reset twice or never entered)", token.ID)
				}
				if at != len(s.open)-1 {
					return counts, fail(stageReclaimRegion, b, "region v%d is reset while the inner region v%d is open", token.ID, s.open[len(s.open)-1])
				}
				s.open = s.open[:at]
				// Arrays allocated in it are reclaimed by the reset.
				for k, r := range allocRegion {
					if r == token.ID {
						s.freed[k] = true
					}
				}
				continue
			}
			switch inst.Op {
			case OpRegionEnter:
				if slices.Contains(s.open, inst.Dst.ID) {
					return counts, fail(stageReclaimRegion, b, "region v%d is entered again before its reset", inst.Dst.ID)
				}
				s.open = append(s.open, inst.Dst.ID)
			case OpAlloc:
				if k, ok := o.allocs[inst.Dst.ID]; ok {
					delete(s.freed, k) // a new object
					r := -1
					if len(s.open) > 0 {
						r = s.open[len(s.open)-1]
					}
					if prev, seen := allocRegion[k]; seen && prev != r {
						r = -2 // allocated under different regions on different paths
					}
					allocRegion[k] = r
				}
			case OpFreeTop:
				k, ok := single(inst.A)
				if !ok {
					break
				}
				if s.freed[k] {
					if r := allocRegion[k]; r >= 0 && !slices.Contains(s.open, r) {
						return counts, fail(stageReclaimAlign, b, "array v%d is released after its region v%d was reset: it would be reclaimed twice", inst.A.ID, r)
					}
					return counts, fail(stageReclaimDrop, b, "array v%d is released twice on a path", inst.A.ID)
				}
				s.freed[k] = true
			}
		}
		switch blk.Term.Kind {
		case TermReturn:
			if s.mixed != nil {
				return counts, mixed()
			}
			if len(s.open) > 0 {
				return counts, fail(stageReclaimRegion, b, "returns with region v%d not reset", s.open[len(s.open)-1])
			}
		case TermExit:
			// The process ends: the operating system reclaims everything.
		}
		for _, succ := range c.succ[b] {
			if in[succ] == nil {
				ns := s.clone()
				in[succ] = &ns
			} else {
				prev := in[succ]
				grew := false
				switch {
				case prev.mixed != nil:
				case s.mixed != nil:
					prev.mixed, grew = s.mixed, true
				case !slices.Equal(prev.open, s.open):
					// Legal only where every path from here ends the
					// process without touching a region (checked as
					// the mixed state propagates).
					prev.mixed, grew = &regionConflict{at: succ, a: slices.Clone(prev.open), b: slices.Clone(s.open)}, true
				}
				for k := range s.freed {
					if !prev.freed[k] {
						prev.freed[k] = true
						grew = true
					}
				}
				if !grew {
					continue
				}
			}
			if !queued[succ] {
				queued[succ] = true
				work = append(work, succ)
			}
		}
	}
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			switch fn.Blocks[bi].Insts[ii].Op {
			case OpFreeTop:
				counts.Drops++
			case OpRegionEnter:
				counts.Regions++
			}
		}
	}
	return counts, nil
}

func tokens(open []int) []string {
	out := make([]string, len(open))
	for i, t := range open {
		out[i] = fmt.Sprintf("v%d", t)
	}
	return out
}
