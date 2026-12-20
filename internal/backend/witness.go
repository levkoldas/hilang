package backend

import (
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"hilang/internal/bv"
	"hilang/internal/hash"
	"hilang/internal/vg"
)

// Witness-guided translation validation (credible compilation: Rinard,
// "Credible Compilation", 1999; Namjoshi and Zuck, "Witnessing Program
// Transformations", SAS 2013). A pass records, while it rewrites a
// function, the correspondence it makes (witnessLog): which blocks of its
// output copy which blocks of its input, which input registers its output
// holds in which operands, and, for inlining, which calls it expanded with
// which names. From that record buildSimWitness makes a simulation
// witness: synchronization points pairing an after block with a before
// block, at least one on every cycle of after, and the relation between
// their registers there. checkSimulation then checks the witness
// locally: from every synchronization point it runs every path of after
// to the next point (or to an exit) symbolically, as value-graph terms
// over symbols for the related registers and the world; runs before
// alongside on the path the after path's conditions select; and proves
// each relation re-established (or the outcomes equal) at the end, one
// small loop-free obligation at a time. The checker is sound whatever
// the witness says: a wrong correspondence only fails an obligation, and
// the change is refused (or left to the value-graph search).
//
// Soundness. Suppose every check passes. Run after and before on one
// input. Whenever after enters a synchronization point a (through an
// edge, its phis evaluated) with before at its partner b, the related
// registers hold equal values and the worlds are equal: at the entries
// trivially, and from one point to the next because after follows one of
// the enumerated paths (its branch conditions hold), before then follows
// the one leaf of its path tree whose conditions hold (branches decided
// by the path's facts, others split on both outcomes), and the
// obligations of that leaf hold under those conditions. Each after
// segment ends at a synchronization point or an exit and each before
// segment executes at least one block, so a terminating run of after
// ends like before's and a diverging one diverges in before too, with
// the same effects up to every point. A point's ownership facts are part
// of the relation: each path into the point shows the named register's
// block allocated by the function, handed to no effect, held by no cell
// and reachable from no other live register (simCheck.owned), so from the
// point on every address of the block derives from that register, and an
// access through any other value leaves the block's words as they were.
// Obligations are proved by vg.Prove,
// whose rules are sound for any values of the symbols (param and world0
// leaves standing for values that existed when the segment began).

// relWitness: a witness-guided simulation proof (witness.go); the payload
// is the two texts, the callees an inlining expanded, the call summaries
// and the witness (encodeWitnessPayload).
const relWitness = "witness-simulation"

// witnessLog is what a pass records about its rewrite while a stage runs
// it (Function.witness): the correspondence of its output to its input.
type witnessLog struct {
	// labels maps an after label to the before label of the block it
	// copies or renames.
	labels map[string]string
	// subst maps a before register to the after operand holding its
	// value wherever both are live (substitution.apply records it).
	subst map[int]Value
	// blockMaps maps an after label to maps[i], the registers of a copy
	// (a peeled iteration) by before register.
	blockMaps map[string]int
	maps      []map[int]Value
	// sites are the calls an inliner expanded, in order; top is the
	// highest register their expansions (spliceCall) define. The
	// expansion copies the parameters into registers the inlined code
	// substitutes away, so the next site's registers start above top.
	sites []inlineSite
	top   int
}

// inlineSite is one expanded call: the call is the ordinal-th call of the
// block labelled block, the callee's blocks are named labels (in the
// callee's order), the continuation cont, and the callee's registers move
// up by base (spliceCall).
type inlineSite struct {
	block   string
	ordinal int
	callee  string
	base    int
	cont    string
	labels  []string
}

// witnessSubst records the substitution s a pass applies to fn.
func (fn *Function) witnessSubst(s substitution) {
	w := fn.witness
	if w == nil {
		return
	}
	if w.subst == nil {
		w.subst = map[int]Value{}
	}
	for r, v := range s {
		if v.Kind != VReg || v.ID != r {
			w.subst[r] = v
		}
	}
}

// witnessCopy records that block after of fn copies before block before,
// holding before register r in m[r] (nil: the registers are kept).
func (fn *Function) witnessCopy(after, before string, m map[int]Value) {
	w := fn.witness
	if w == nil {
		return
	}
	if w.labels == nil {
		w.labels = map[string]string{}
	}
	w.labels[after] = before
	if m == nil {
		return
	}
	if w.blockMaps == nil {
		w.blockMaps = map[string]int{}
	}
	if len(w.maps) == 0 || !maps.Equal(w.maps[len(w.maps)-1], m) {
		w.maps = append(w.maps, m)
	}
	w.blockMaps[after] = len(w.maps) - 1
}

// witnessSite records an expanded call.
func (fn *Function) witnessSite(s inlineSite) {
	if fn.witness != nil {
		fn.witness.sites = append(fn.witness.sites, s)
	}
}

// startWitness starts recording fn's next rewrite; takeWitness ends it.
func (fn *Function) startWitness() { fn.witness = &witnessLog{} }

func (fn *Function) takeWitness() *witnessLog {
	w := fn.witness
	fn.witness = nil
	return w
}

// simSync pairs after block after with before block before; m indexes
// the witness's maps (−1: none). own lists before registers that hold, at
// the point, a block the function owns (simCheck.owned): one it
// allocated, whose address no effect received, no cell holds and no other
// live register of either side holds a value computed from; a register
// not live there is ignored, like a memory fact.
type simSync struct {
	after, before string
	m             int
	mem           []simMem
	own           []int
}

// simMem is a fact about memory at a synchronization point: the word
// index of the block at base (operands of before) holds value (an
// operand of after). A fact whose registers are not live there is
// ignored, at the point's start and at the ends of paths into it alike.
type simMem struct {
	base, index, value Value
}

// simWitness is a checked witness: the calls to expand in before first,
// the synchronization points besides the entries, and the relation: at a
// point (a, b) before register r corresponds to the first of maps[m][r],
// global[r] and r itself that is an immediate or a register live at a.
type simWitness struct {
	sites  []inlineSite
	syncs  []simSync
	global map[int]Value
	maps   []map[int]Value
}

// simJoinPaths is the number of paths from synchronization points into a
// join above which buildSimWitness makes the join a synchronization point.
const simJoinPaths = 24

// buildSimWitness makes the witness of log for before (with log's calls
// expanded) and after: the loop headers of after, the blocks whose partner
// is a loop header of before, and joins many paths reach synchronize.
func buildSimWitness(before, after *Function, log *witnessLog) (*simWitness, bool) {
	ca, cb := analyzeCFG(after), analyzeCFG(before)
	partner := func(bi int) (int, bool) {
		l := after.Blocks[bi].Label
		if m, ok := log.labels[l]; ok {
			l = m
		}
		p, ok := cb.index[l]
		return p, ok && cb.reachable(p)
	}
	headerB := make([]bool, len(before.Blocks))
	for _, l := range cb.loops {
		headerB[l.header] = true
	}
	sync := make([]bool, len(after.Blocks))
	for _, l := range ca.loops {
		sync[l.header] = true
	}
	for _, bi := range ca.rpo[1:] {
		if p, ok := partner(bi); ok && headerB[p] {
			sync[bi] = true
		}
	}
	count := make([]int, len(after.Blocks))
	for i, bi := range ca.rpo {
		if i == 0 {
			count[bi] = 1
			continue
		}
		n := 0
		for _, p := range ca.pred[bi] {
			if !ca.reachable(p) || ca.order[p] >= ca.order[bi] {
				continue
			}
			if sync[p] || p == ca.rpo[0] {
				n++
			} else {
				n += count[p]
			}
		}
		n = min(n, 1<<30)
		// A join ending the function gains nothing as a point.
		if k := after.Blocks[bi].Term.Kind; !sync[bi] && n > simJoinPaths && len(ca.pred[bi]) > 1 && k != TermReturn && k != TermExit {
			if _, ok := partner(bi); ok {
				sync[bi] = true
			}
		}
		count[bi] = n
	}
	w := &simWitness{sites: log.sites}
	resolve := func(v Value) Value {
		for range 64 {
			if v.Kind != VReg {
				break
			}
			n, ok := log.subst[v.ID]
			if !ok || n == v {
				break
			}
			v = n
		}
		return v
	}
	// Candidate memory facts (refineFacts keeps those that hold): a
	// load of before that after replaced by a value (a copy, a
	// substitution) read a word holding that value, which may still
	// hold it at the points.
	defA := map[int]*Inst{}
	for bi := range after.Blocks {
		for ii := range after.Blocks[bi].Insts {
			if in := &after.Blocks[bi].Insts[ii]; in.Dst.Kind == VReg {
				defA[in.Dst.ID] = in
			}
		}
	}
	var facts []simMem
	for _, b := range cb.rpo {
		for _, in := range before.Blocks[b].Insts {
			if in.Op != OpLoad || in.Dst.Kind != VReg {
				continue
			}
			x := resolve(in.Dst)
			if d := defA[in.Dst.ID]; d != nil && d.Op == OpMov {
				x = resolve(d.A)
			}
			if x != in.Dst && (x.Kind == VReg || x.Kind == Immediate) {
				if f := (simMem{base: in.A, index: in.B, value: x}); !slices.Contains(facts, f) {
					facts = append(facts, f)
				}
			}
		}
	}
	// Candidate ownership facts: the blocks the memory facts read, which
	// a loop's stores through other addresses then provably keep, and
	// the registers their addresses come from (phis, copies, constant
	// offsets), which carry the ownership to the points before.
	defB := map[int]*Inst{}
	for bi := range before.Blocks {
		for ii := range before.Blocks[bi].Insts {
			if in := &before.Blocks[bi].Insts[ii]; in.Dst.Kind == VReg {
				defB[in.Dst.ID] = in
			}
		}
	}
	var own []int
	addOwn := func(v Value) {
		if v.Kind == VReg && !slices.Contains(own, v.ID) {
			own = append(own, v.ID)
		}
	}
	for _, f := range facts {
		addOwn(f.base)
	}
	for i := 0; i < len(own); i++ {
		switch d := defB[own[i]]; {
		case d == nil:
		case d.Op == OpPhi:
			for _, a := range d.Phi {
				addOwn(a.Value)
			}
		case d.Op == OpMov, d.Op == OpAdd && d.B.Kind == Immediate:
			addOwn(d.A)
		}
	}
	used := map[int]int{}
	for _, bi := range ca.rpo[1:] {
		if !sync[bi] {
			continue
		}
		p, ok := partner(bi)
		if !ok {
			return nil, false
		}
		s := simSync{after: after.Blocks[bi].Label, before: before.Blocks[p].Label, m: -1, mem: facts, own: own}
		if mi, ok := log.blockMaps[s.after]; ok {
			k, seen := used[mi]
			if !seen {
				m := make(map[int]Value, len(log.maps[mi]))
				for r, v := range log.maps[mi] {
					m[r] = resolve(v)
				}
				k = len(w.maps)
				w.maps = append(w.maps, m)
				used[mi] = k
			}
			s.m = k
		}
		w.syncs = append(w.syncs, s)
	}
	top := maxVReg(before)
	for r := range log.subst {
		if v := resolve(regValue(r)); r <= top && (v.Kind != VReg || v.ID != r) {
			if w.global == nil {
				w.global = map[int]Value{}
			}
			w.global[r] = v
		}
	}
	return w, true
}

// expandSites expands sites in a copy of fn, in order, with the callees'
// bodies: the reference semantics of the calls (spliceCall), named as the
// witness says once the names are checked fresh.
func expandSites(fn *Function, sites []inlineSite, callees map[string]*Function) (*Function, error) {
	out := cloneFunction(fn)
	for _, s := range sites {
		callee := callees[s.callee]
		if callee == nil || len(callee.Blocks) == 0 || len(s.labels) != len(callee.Blocks) {
			return nil, fmt.Errorf("backend: witness: no body for %q", s.callee)
		}
		for ci := range callee.Blocks {
			if slices.Contains(successorLabels(&callee.Blocks[ci].Term), callee.Blocks[0].Label) {
				return nil, errors.New("backend: witness: callee entry is a branch target")
			}
		}
		bi := slices.IndexFunc(out.Blocks, func(b Block) bool { return b.Label == s.block })
		if bi < 0 {
			return nil, fmt.Errorf("backend: witness: no block %q", s.block)
		}
		call, n := -1, 0
		for ii := range out.Blocks[bi].Insts {
			if out.Blocks[bi].Insts[ii].Op != OpCall {
				continue
			}
			if n == s.ordinal {
				call = ii
				break
			}
			n++
		}
		if call < 0 || out.Blocks[bi].Insts[call].Target != s.callee {
			return nil, fmt.Errorf("backend: witness: no call of %q in %q", s.callee, s.block)
		}
		used := labelSet(out)
		fresh := map[string]bool{s.cont: true}
		if used[s.cont] {
			return nil, errors.New("backend: witness: continuation label in use")
		}
		for _, l := range s.labels {
			if used[l] || fresh[l] {
				return nil, errors.New("backend: witness: callee label in use")
			}
			fresh[l] = true
		}
		if s.base <= maxVReg(out) {
			return nil, errors.New("backend: witness: callee registers overlap")
		}
		spliceCall(out, bi, call, callee, s.labels, s.cont, s.base)
	}
	return out, nil
}

// Symbols of a synchronization point's graph: after's live registers,
// before's unrelated ones, and registers read without a definition.
const (
	simSymAfter  = 1 << 40
	simSymBefore = 1 << 41
	simSymFreshA = 1 << 42
	simSymFreshB = 1 << 43
)

// simStart is one side's registers at a synchronization point, and the
// base of the symbols of registers it reads without a definition.
type simStart struct {
	m     map[int]int32
	fresh uint64
}

// Bounds of one check: paths of after per synchronization point, blocks
// of a before path, blocks evaluated in all, nodes of a point's graph.
const (
	simMaxPaths  = 4096
	simMaxWork   = 1 << 17
	simMaxNodes  = 1 << 20
	simMaxBefore = 64
)

type simSide struct {
	fn   *Function
	cfg  *cfgInfo
	live []bitset // registers live after the phis, per block
	regs int
}

type simCheck struct {
	a, b    simSide // after, before
	calls   callSummaries
	w       *simWitness
	syncB   []int      // per after block: its partner, −1 when no point
	syncMap []int      // per after block: index of its map, −1 none
	syncMem [][]simMem // per after block: its point's memory facts
	syncOwn [][]int    // per after block: its point's ownership facts
	infer   bool       // collect failed memory facts (simulate)
	failed  []simFailed
	work    int

	// Per synchronization point.
	g         *vg.Graph
	ba, bb    *vgBuilder
	sa, sb    simStart
	world     int32
	proved    map[[2]int32]bool
	canonMemo map[int32]int32
	sealed    map[[2]int32]bool // sealedTo by (world, pointer)
	// own holds the symbols of the before registers the point's
	// ownership facts name: blocks the segment owns from its start.
	own       map[int32]bool
	eraseMemo map[int32]int32 // erased
	// factWorld is the world at the point, factLoads the words its memory
	// facts give by (base, index) node: every fact holds in it.
	factWorld     int32
	factLoads     map[[2]int32]int32
	paths         int
	aSync, bStart int
}

// simState is one side's symbolic state on a path.
type simState struct {
	blk, prev int
	cur       map[int]int32
	repl      map[int32]int32 // the path's facts: node → equal node
	facts     []simFact       // the conditions the path assumed
	split     int32           // the last condition it split on, plus one (refusal reasons)
	memo      map[int32]int32 // known's substitutions under repl
	steps     int
}

// simEnd is where a path of after ends: at synchronization point target
// (entered from block from) or, exit, at a return (kind 0) or exit (1).
type simEnd struct {
	exit         bool
	kind         uint64
	value, world int32
	target, from int
	st           *simState
}

// checkSimulation checks that after simulates before under w: every path
// of after between synchronization points is matched by before as the
// package comment describes. before has w's calls expanded already.
func checkSimulation(before, after *Function, w *simWitness, calls callSummaries) error {
	_, err := simulate(before, after, w, calls, false)
	return err
}

// simFailed is a memory fact (own −1) or the ownership fact of before
// register own of the point of after block point that a path into it
// does not re-establish.
type simFailed struct {
	point int
	fact  simMem
	own   int
}

// simulate is checkSimulation; with infer, the memory facts paths do not
// re-establish are returned instead of failing the check (refineFacts).
func simulate(before, after *Function, w *simWitness, calls callSummaries, infer bool) ([]simFailed, error) {
	if !before.Signature().Equal(after.Signature()) {
		return nil, errors.New("backend: witness: signatures differ")
	}
	if len(before.Blocks) == 0 || len(after.Blocks) == 0 {
		return nil, errors.New("backend: witness: empty function")
	}
	k := &simCheck{calls: calls, w: w, infer: infer}
	for i, fn := range [2]*Function{after, before} {
		if !virtualOnly(fn) {
			return nil, errors.New("backend: witness: allocated code")
		}
		c := analyzeCFG(fn)
		for _, p := range c.rpo {
			for _, h := range c.succ[p] {
				if c.order[h] <= c.order[p] && !c.dominates(h, p) {
					return nil, errors.New("backend: witness: irreducible control flow")
				}
			}
		}
		if len(c.pred[0]) > 0 {
			return nil, errors.New("backend: witness: entry block is a branch target")
		}
		s := simSide{fn: fn, cfg: c, regs: maxVReg(fn) + 1}
		s.live = simLiveness(fn, c, s.regs)
		if i == 0 {
			k.a = s
		} else {
			k.b = s
		}
	}
	k.syncB = make([]int, len(after.Blocks))
	k.syncMap = make([]int, len(after.Blocks))
	k.syncMem = make([][]simMem, len(after.Blocks))
	k.syncOwn = make([][]int, len(after.Blocks))
	for i := range k.syncB {
		k.syncB[i], k.syncMap[i] = -1, -1
	}
	k.syncB[0] = 0
	for _, s := range w.syncs {
		ai, ok1 := k.a.cfg.index[s.after]
		bi, ok2 := k.b.cfg.index[s.before]
		// The entries are paired already; no path establishes facts there.
		if !ok1 || !ok2 || s.m >= len(w.maps) || s.m < -1 || ai == 0 || bi == 0 || k.syncB[ai] >= 0 {
			return nil, errors.New("backend: witness: bad synchronization point")
		}
		k.syncB[ai], k.syncMap[ai], k.syncMem[ai], k.syncOwn[ai] = bi, s.m, s.mem, s.own
	}
	for ai, bi := range k.syncB {
		if bi < 0 || !k.a.cfg.reachable(ai) {
			continue
		}
		if err := k.point(ai, bi); err != nil {
			return nil, fmt.Errorf("backend: witness: %s: from %q: %w", after.Name, after.Blocks[ai].Label, err)
		}
	}
	return k.failed, nil
}

// simRefineRounds bounds refineFacts' rounds.
const simRefineRounds = 8

// refineFacts drops from w the memory and ownership facts some path into
// their point does not re-establish, until every path re-establishes the rest (the
// greatest set of candidate facts that is inductive, as Houdini infers
// invariants: Flanagan and Leino, FME 2001), and then w passes
// checkSimulation. Dropping a fact only weakens what its point assumes,
// so an obligation other than a fact's that fails fails for good.
func refineFacts(before, after *Function, w *simWitness, calls callSummaries) error {
	for range simRefineRounds {
		failed, err := simulate(before, after, w, calls, true)
		if err != nil || len(failed) == 0 {
			return err
		}
		for i := range w.syncs {
			s := &w.syncs[i]
			s.mem = slices.DeleteFunc(slices.Clone(s.mem), func(f simMem) bool {
				return slices.ContainsFunc(failed, func(x simFailed) bool {
					return x.own < 0 && x.fact == f && after.Blocks[x.point].Label == s.after
				})
			})
			s.own = slices.DeleteFunc(slices.Clone(s.own), func(r int) bool {
				return slices.ContainsFunc(failed, func(x simFailed) bool { return x.own == r && after.Blocks[x.point].Label == s.after })
			})
		}
	}
	return errors.New("backend: witness: memory facts do not settle")
}

// virtualOnly reports whether fn has no stack slots (it is not allocated).
func virtualOnly(fn *Function) bool {
	ok := true
	check := func(v *Value) {
		if v.Kind == StackSlot {
			ok = false
		}
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			check(&b.Insts[ii].Dst)
			forEachUse(&b.Insts[ii], check)
		}
		forEachTermUse(&b.Term, check)
	}
	return ok
}

// simLiveness returns, per reachable block, the registers live after its
// phis: the phis' results it or a successor reads and the registers live
// into it.
func simLiveness(fn *Function, c *cfgInfo, regs int) []bitset {
	n := len(fn.Blocks)
	ue, defs, phis, live := make([]bitset, n), make([]bitset, n), make([]bitset, n), make([]bitset, n)
	for _, bi := range c.rpo {
		u, d, p := newBitset(regs), newBitset(regs), newBitset(regs)
		use := func(v *Value) {
			if v.Kind == VReg && !d.has(v.ID) {
				u.set(v.ID)
			}
		}
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			in := &b.Insts[ii]
			if in.Op == OpPhi {
				if in.Dst.Kind == VReg {
					p.set(in.Dst.ID)
				}
				continue
			}
			forEachUse(in, use)
			if in.Dst.Kind == VReg {
				d.set(in.Dst.ID)
			}
		}
		forEachTermUse(&b.Term, use)
		ue[bi], defs[bi], phis[bi], live[bi] = u, d, p, slices.Clone(u)
	}
	out := newBitset(regs)
	for changed := true; changed; {
		changed = false
		for i := len(c.rpo) - 1; i >= 0; i-- {
			bi := c.rpo[i]
			clear(out)
			for _, s := range c.succ[bi] {
				if !c.reachable(s) {
					continue
				}
				for w := range out {
					out[w] |= live[s][w] &^ phis[s][w]
				}
				sb := &fn.Blocks[s]
				for ii := range phiCount(sb) {
					if v, ok := phiInput(&sb.Insts[ii], fn.Blocks[bi].Label); ok && v.Kind == VReg {
						out.set(v.ID)
					}
				}
			}
			l := live[bi]
			for w := range l {
				if nw := ue[bi][w] | out[w]&^defs[bi][w]; nw != l[w] {
					l[w] = nw
					changed = true
				}
			}
		}
	}
	return live
}

// partner is the after operand related to before register r at the
// synchronization point of after block ai.
func (k *simCheck) partner(ai, r int) (Value, bool) {
	var cands [3]Value
	n := 0
	if m := k.syncMap[ai]; m >= 0 {
		if v, ok := k.w.maps[m][r]; ok {
			cands[n] = v
			n++
		}
	}
	if v, ok := k.w.global[r]; ok {
		cands[n] = v
		n++
	}
	cands[n] = regValue(r)
	n++
	for _, v := range cands[:n] {
		switch {
		case v.Kind == Immediate:
			return v, true
		case v.Kind == VReg && v.ID < k.a.regs && k.a.live[ai].has(v.ID):
			return v, true
		}
	}
	return Value{}, false
}

func (k *simCheck) konst(v uint64) int32 { return k.g.Add(vg.Node{Op: "const", Imm: v}) }

// memFacts are the memory facts of the point of after block ai (partner
// bi) whose operands are immediates or registers live there.
func (k *simCheck) memFacts(ai, bi int) []simMem {
	usable := func(s *simSide, blk int, v Value) bool {
		return v.Kind == Immediate || (v.Kind == VReg && v.ID < s.regs && s.live[blk].has(v.ID))
	}
	var out []simMem
	for _, f := range k.syncMem[ai] {
		if usable(&k.b, bi, f.base) && usable(&k.b, bi, f.index) && usable(&k.a, ai, f.value) {
			out = append(out, f)
		}
	}
	return out
}

// ownFacts are the ownership facts of the point of after block ai
// (partner bi) whose registers are live there.
func (k *simCheck) ownFacts(ai, bi int) []int {
	var out []int
	for _, r := range k.syncOwn[ai] {
		if r < k.b.regs && k.b.live[bi].has(r) {
			out = append(out, r)
		}
	}
	return out
}

// point checks every path of after from synchronization point ai, whose
// partner is before block bi.
func (k *simCheck) point(ai, bi int) error {
	k.g = &vg.Graph{}
	k.ba = &vgBuilder{g: k.g, fn: k.a.fn, cfg: k.a.cfg, calls: k.calls}
	k.bb = &vgBuilder{g: k.g, fn: k.b.fn, cfg: k.b.cfg, calls: k.calls}
	k.world = k.g.Add(vg.Node{Op: "world0", Imm: 1})
	k.sa = simStart{m: map[int]int32{worldReg: k.world, memoryReg: k.world}, fresh: simSymFreshA}
	k.sb = simStart{m: map[int]int32{worldReg: k.world, memoryReg: k.world}, fresh: simSymFreshB}
	k.proved = map[[2]int32]bool{}
	k.canonMemo = map[int32]int32{}
	k.sealed = map[[2]int32]bool{}
	k.eraseMemo = map[int32]int32{}
	k.paths, k.aSync, k.bStart = 0, ai, bi
	for r := range k.a.regs {
		if k.a.live[ai].has(r) {
			k.sa.m[r] = k.g.Add(vg.Node{Op: "param", Imm: simSymAfter | uint64(r)})
		}
	}
	for r := range k.b.regs {
		if !k.b.live[bi].has(r) {
			continue
		}
		x, ok := k.partner(ai, r)
		switch {
		case !ok:
			k.sb.m[r] = k.g.Add(vg.Node{Op: "param", Imm: simSymBefore | uint64(r)})
		case x.Kind == Immediate:
			k.sb.m[r] = k.konst(x.Imm)
		default:
			k.sb.m[r] = k.sa.m[x.ID]
		}
	}
	k.own = map[int32]bool{}
	for _, r := range k.ownFacts(ai, bi) {
		if s := k.sb.m[r]; k.g.Nodes[s].Op == "param" {
			k.own[s] = true
		}
	}
	// The world at the point is any world its memory facts hold in: one
	// that stores each fact's value over an arbitrary world.
	operand := func(s *simStart, v Value) int32 {
		if v.Kind == Immediate {
			return k.konst(v.Imm)
		}
		return s.m[v.ID]
	}
	w := k.world
	k.factLoads = map[[2]int32]int32{}
	for _, f := range k.memFacts(ai, bi) {
		base, index, value := operand(&k.sb, f.base), operand(&k.sb, f.index), operand(&k.sa, f.value)
		st := k.g.Add(vg.Node{Op: OpStore.String(), Kids: []int32{w, base, index, value, k.g.Add(vg.Node{Op: "none"})}})
		w = k.g.Add(vg.Node{Op: "proj", Imm: 1, Kids: []int32{st}})
		if _, dup := k.factLoads[[2]int32{base, index}]; !dup {
			k.factLoads[[2]int32{base, index}] = value
		}
	}
	k.factWorld = w
	// At the point the memory is the world: no effect has run since.
	k.sa.m[worldReg], k.sb.m[worldReg] = w, w
	k.sa.m[memoryReg], k.sb.m[memoryReg] = w, w
	stack := []*simState{{blk: ai, prev: -1, cur: map[int]int32{}, repl: map[int32]int32{}}}
	for len(stack) > 0 {
		st := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if err := k.eval(&k.a, k.ba, &k.sa, st); err != nil {
			return err
		}
		t := &k.a.fn.Blocks[st.blk].Term
		var targets []string
		switch t.Kind {
		case TermReturn, TermExit:
			kind := uint64(0)
			if t.Kind == TermExit {
				kind = 1
			}
			end := simEnd{exit: true, kind: kind, value: k.operand(k.ba, &k.sa, st, t.Value), world: k.read(&k.sa, st, worldReg), st: st}
			if err := k.before(&end); err != nil {
				return err
			}
			continue
		case TermBranch:
			targets = []string{t.Then}
		case TermIf:
			c := k.ba.cond(t.Cmp, t.A, t.B, func(v Value) int32 { return k.operand(k.ba, &k.sa, st, v) })
			if k.ba.failed {
				return errors.New("unsupported condition")
			}
			then, els := k.fork(st, c)
			if then != nil {
				if err := k.advanceAfter(then, t.Then, &stack); err != nil {
					return err
				}
			}
			if els != nil {
				if err := k.advanceAfter(els, t.Else, &stack); err != nil {
					return err
				}
			}
			continue
		}
		for _, l := range targets {
			if err := k.advanceAfter(st, l, &stack); err != nil {
				return err
			}
		}
	}
	return nil
}

// fork splits st on condition c: the states taking the branch and not
// (nil when the path's facts rule one out). Their blk is the block whose
// terminator branched, recorded in prev by the caller.
func (k *simCheck) fork(st *simState, c int32) (then, els *simState) {
	// A condition is a value: the allocations it does not need, which
	// one side may make and the other not, are erased, so that both
	// sides' conditions are one node.
	c = k.erased(k.canon(c))
	v, ok := k.evalConst(c, st.repl, map[int32]simConst{})
	decided := false
	if !ok {
		v, ok = k.decide(st, c)
		decided = ok
	}
	if !ok {
		v, ok = k.decideRange(st, c)
		decided = ok
	}
	if decided && !k.assume(st, c, v) {
		// What the path's facts imply joins them: the other side, which
		// builds the condition anew under more facts, finds it decided
		// (evalConst) where a proof over the facts may no longer reach.
		// An implied fact contradicting them makes the path infeasible.
		return nil, nil
	}
	if ok {
		if v != 0 {
			return st, nil
		}
		return nil, st
	}
	other := &simState{blk: st.blk, prev: st.prev, cur: maps.Clone(st.cur), repl: maps.Clone(st.repl),
		facts: slices.Clip(st.facts), steps: st.steps}
	if k.assume(st, c, 1) {
		then = st
	}
	if k.assume(other, c, 0) {
		els = other
	}
	st.split, other.split = c+1, c+1
	return then, els
}

// simFact is a condition a path assumed and its value.
type simFact struct {
	cond int32
	v    uint64
}

// assume adds the fact that c is v to st, reporting false when the
// path's facts then contradict one another (the path is infeasible).
func (k *simCheck) assume(st *simState, c int32, v uint64) bool {
	if !k.addFact(st.repl, c, v) {
		return false
	}
	st.memo = nil
	st.facts = append(st.facts, simFact{c, v})
	if !k.rekey(st.repl) {
		return false
	}
	memo := map[int32]simConst{}
	for _, f := range st.facts {
		// The atom's operands, evaluated under the facts, may decide
		// the atom against what the path assumed of it.
		a, neg := k.atom(f.cond)
		want := f.v
		if neg {
			want = 1 - want
		}
		n := &k.g.Nodes[a]
		if len(n.Kids) != 2 || n.Imm != 0 || n.Text != "" {
			continue
		}
		x, ok1 := k.evalConst(n.Kids[0], st.repl, memo)
		y, ok2 := k.evalConst(n.Kids[1], st.repl, memo)
		if ok1 && ok2 {
			if r, ok := bv.EvalOp(n.Op, x, y); ok && r != want {
				return false
			}
		}
	}
	return true
}

// rekey adds to the path's facts repl each term they replace, with the
// facts substituted in its operands: a term replaced before a later fact
// decided a choice in it is met in that choice's arm from then on (as
// when one side's value is a select the other side branches on). It
// reports false when two replacements of one term contradict (the path
// is infeasible).
func (k *simCheck) rekey(repl map[int32]int32) bool {
	memo := map[int32]int32{}
	for _, key := range slices.Sorted(maps.Keys(repl)) {
		if len(k.g.Nodes[key].Kids) == 0 {
			continue
		}
		nk := k.canon(k.substBelow(key, repl, memo))
		if nk == key {
			continue
		}
		val := repl[key]
		if n := &k.g.Nodes[nk]; n.Op == "const" {
			if v := &k.g.Nodes[val]; v.Op == "const" && v.Imm != n.Imm {
				return false
			}
			continue
		}
		old, ok := repl[nk]
		if !ok {
			repl[nk] = val
			continue
		}
		if a, b := &k.g.Nodes[old], &k.g.Nodes[val]; a.Op == "const" && b.Op == "const" && a.Imm != b.Imm {
			return false
		}
	}
	return true
}

// simDecideTries bounds the earlier conditions decide compares one with.
const simDecideTries = 8

// decide finds the value of 0/1 condition c on st's path when it is,
// proved by vg.Prove, a condition the path assumed or its negation.
func (k *simCheck) decide(st *simState, c int32) (uint64, bool) {
	c0, neg := k.atom(c)
	op := k.g.Nodes[c0].Op
	if op != "seteq" && op != "setlt" {
		return 0, false
	}
	// The conditions compare with the path's facts substituted below
	// their roots: one side's values may be choices the facts decide.
	memo := map[int32]int32{}
	below := func(x int32) int32 { return k.substBelow(x, st.repl, memo) }
	cs := below(c0)
	tries := 0
	for i := len(st.facts) - 1; i >= 0 && tries < simDecideTries; i-- {
		f0, fneg := k.atom(st.facts[i].cond)
		if f0 == c0 || k.g.Nodes[f0].Op != op {
			continue
		}
		tries++
		if fs := below(f0); fs == cs || k.proveEq(cs, fs) {
			v := st.facts[i].v
			if neg != fneg {
				v = 1 - v
			}
			return v, true
		}
	}
	return 0, false
}

// substBelow is condition x with the path's facts repl substituted in
// its operands but not at its root, which repl decides as a whole when x
// is a condition the path assumed.
func (k *simCheck) substBelow(x int32, repl, memo map[int32]int32) int32 {
	n := k.g.Nodes[x]
	kids := make([]int32, len(n.Kids))
	for i, kid := range n.Kids {
		kids[i] = k.subst(kid, repl, memo)
	}
	return k.g.Add(vg.Node{Op: n.Op, Imm: n.Imm, Text: n.Text, Kids: kids})
}

// atom strips the negations (x ⊕ 1) off 0/1 condition c.
func (k *simCheck) atom(c int32) (int32, bool) {
	neg := false
	for {
		n := &k.g.Nodes[c]
		if n.Op != "xor" || len(n.Kids) != 2 || k.g.Nodes[n.Kids[1]].Op != "const" || k.g.Nodes[n.Kids[1]].Imm != 1 {
			return c, neg
		}
		c, neg = n.Kids[0], !neg
	}
}

// advanceAfter moves st along the edge into label: the path ends at a
// synchronization point, else continues.
func (k *simCheck) advanceAfter(st *simState, label string, stack *[]*simState) error {
	from := st.blk
	ti, ok := k.a.cfg.index[label]
	if !ok {
		return fmt.Errorf("no block %q", label)
	}
	if k.syncB[ti] >= 0 && ti != 0 {
		k.paths++
		if k.paths > simMaxPaths {
			return errors.New("too many paths")
		}
		end := simEnd{target: ti, from: from, st: st}
		return k.before(&end)
	}
	if st.steps >= len(k.a.fn.Blocks) {
		return errors.New("a cycle has no synchronization point")
	}
	*stack = append(*stack, &simState{blk: ti, prev: from, cur: st.cur, repl: st.repl, facts: st.facts, split: st.split, memo: st.memo, steps: st.steps + 1})
	return nil
}

// read is register r of st, a start symbol, or a fresh symbol.
func (k *simCheck) read(start *simStart, st *simState, r int) int32 {
	v, ok := st.cur[r]
	if !ok {
		if v, ok = start.m[r]; !ok {
			v = k.g.Add(vg.Node{Op: "param", Imm: start.fresh | uint64(r)})
		}
		st.cur[r] = v
	}
	return k.known(st, v)
}

// known is v in canonical form with st's facts substituted, so that the
// terms a path builds from it are those the facts decide.
func (k *simCheck) known(st *simState, v int32) int32 {
	if len(st.repl) == 0 {
		return k.canon(v)
	}
	if st.memo == nil {
		st.memo = map[int32]int32{}
	}
	return k.subst(v, st.repl, st.memo)
}

func (k *simCheck) operand(b *vgBuilder, start *simStart, st *simState, v Value) int32 {
	switch v.Kind {
	case Immediate:
		return b.konst(v.Imm)
	case VReg:
		return k.read(start, st, v.ID)
	}
	return b.konst(0)
}

// eval evaluates block st.blk of side s, entered from st.prev (−1: the
// path starts there, its phis are inputs), into st.cur. Since states
// share cur along a path until a fork clones it, a block's phis read a
// snapshot taken before any is written.
func (k *simCheck) eval(s *simSide, b *vgBuilder, start *simStart, st *simState) error {
	k.work++
	if k.work > simMaxWork || len(k.g.Nodes) > simMaxNodes {
		return errors.New("budget exhausted")
	}
	// The path's earlier states keep the map they share: cur is copied
	// before this block writes it, and the phis read the copy's source.
	snap := st.cur
	st.cur = maps.Clone(snap)
	blk := &s.fn.Blocks[st.blk]
	prevLabel := ""
	if st.prev >= 0 {
		prevLabel = s.fn.Blocks[st.prev].Label
	}
	bad := false
	b.evaluate(st.blk, st.cur, func(r int) int32 { return k.read(start, st, r) }, func(in *Inst) int32 {
		if st.prev < 0 {
			return k.read(start, st, in.Dst.ID)
		}
		v, ok := phiInput(in, prevLabel)
		if !ok {
			bad = true
			return b.konst(0)
		}
		switch v.Kind {
		case Immediate:
			return b.konst(v.Imm)
		case VReg:
			if x, ok := snap[v.ID]; ok {
				return k.known(st, x)
			}
			return k.known(st, k.read(start, &simState{cur: snap}, v.ID))
		}
		bad = true
		return b.konst(0)
	})
	if bad || b.failed {
		return fmt.Errorf("cannot evaluate %q", blk.Label)
	}
	return nil
}

// before runs before from the point's partner along the paths end's
// facts select and checks that each reaches the matching end with the
// relation re-established.
func (k *simCheck) before(end *simEnd) error {
	target := -1
	if !end.exit {
		target = k.syncB[end.target]
	}
	stack := []*simState{{blk: k.bStart, prev: -1, cur: map[int]int32{}, repl: maps.Clone(end.st.repl), facts: slices.Clip(end.st.facts)}}
	for len(stack) > 0 {
		st := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if err := k.eval(&k.b, k.bb, &k.sb, st); err != nil {
			return err
		}
		t := &k.b.fn.Blocks[st.blk].Term
		advance := func(st *simState, label string) error {
			ti, ok := k.b.cfg.index[label]
			if !ok {
				return fmt.Errorf("no block %q", label)
			}
			if ti == target {
				return k.syncObligations(end, st, ti)
			}
			if st.steps >= simMaxBefore+len(k.b.fn.Blocks) {
				return fmt.Errorf("before does not reach %q%s", k.a.fn.Blocks[end.target].Label, k.splitReason(st))
			}
			stack = append(stack, &simState{blk: ti, prev: st.blk, cur: st.cur, repl: st.repl, facts: st.facts, split: st.split, memo: st.memo, steps: st.steps + 1})
			return nil
		}
		switch t.Kind {
		case TermReturn, TermExit:
			kind := uint64(0)
			if t.Kind == TermExit {
				kind = 1
			}
			if !end.exit || kind != end.kind {
				return fmt.Errorf("before ends at %q, after does not%s", k.b.fn.Blocks[st.blk].Label, k.splitReason(st))
			}
			value := k.operand(k.bb, &k.sb, st, t.Value)
			world := k.read(&k.sb, st, worldReg)
			if err := k.oblige([][2]int32{{end.value, value}, {end.world, world}}, st.repl); err != nil {
				return err
			}
		case TermBranch:
			if err := advance(st, t.Then); err != nil {
				return err
			}
		case TermIf:
			c := k.bb.cond(t.Cmp, t.A, t.B, func(v Value) int32 { return k.operand(k.bb, &k.sb, st, v) })
			if k.bb.failed {
				return errors.New("unsupported condition")
			}
			then, els := k.fork(st, c)
			for _, x := range [2]struct {
				st    *simState
				label string
			}{{then, t.Then}, {els, t.Else}} {
				if x.st == nil {
					continue
				}
				if err := advance(x.st, x.label); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// syncObligations checks the relation at the end of a path pair: after
// enters end.target from end.from, before enters bt from st.blk.
func (k *simCheck) syncObligations(end *simEnd, st *simState, bt int) error {
	at := end.target
	phis := func(s *simSide, start *simStart, cur *simState, blk, from int) (map[int]int32, error) {
		b := &s.fn.Blocks[blk]
		out := map[int]int32{}
		for ii := range phiCount(b) {
			in := &b.Insts[ii]
			v, ok := phiInput(in, s.fn.Blocks[from].Label)
			if !ok || in.Dst.Kind != VReg {
				return nil, fmt.Errorf("phi of %q has no operand", b.Label)
			}
			switch v.Kind {
			case Immediate:
				out[in.Dst.ID] = k.konst(v.Imm)
			case VReg:
				out[in.Dst.ID] = k.read(start, cur, v.ID)
			default:
				return nil, errors.New("bad phi operand")
			}
		}
		return out, nil
	}
	pa, err := phis(&k.a, &k.sa, end.st, at, end.from)
	if err != nil {
		return err
	}
	pb, err := phis(&k.b, &k.sb, st, bt, st.blk)
	if err != nil {
		return err
	}
	readA := func(r int) int32 {
		if v, ok := pa[r]; ok {
			return v
		}
		return k.read(&k.sa, end.st, r)
	}
	readB := func(r int) int32 {
		if v, ok := pb[r]; ok {
			return v
		}
		return k.read(&k.sb, st, r)
	}
	// A live register of after the relation leaves unrelated is a root
	// on both sides (oblige): the next point starts both sides in one
	// world, and after may read the blocks it reaches there, so the
	// worlds must agree on them too. A live register of before alone is
	// no root: the blocks only it reaches are before's own (as those of
	// a replaced aggregate), which after cannot reach (memory safety);
	// the worlds may differ on them, since the one world the next point
	// starts both sides in can be before's, in which after runs as in
	// its own up to those blocks, and what before reads of them there is
	// a symbol or, through a memory fact, proved at the paths' ends.
	pairs := [][2]int32{{k.read(&k.sa, end.st, worldReg), k.read(&k.sb, st, worldReg)}}
	related := map[int]bool{}
	for r := range k.b.regs {
		if !k.b.live[bt].has(r) {
			continue
		}
		x, ok := k.partner(at, r)
		if !ok {
			continue
		}
		var xa int32
		if x.Kind == VReg {
			related[x.ID] = true
			xa = readA(x.ID)
		} else {
			xa = k.konst(x.Imm)
		}
		pairs = append(pairs, [2]int32{xa, readB(r)})
	}
	for r := range k.a.regs {
		if k.a.live[at].has(r) && !related[r] {
			xa := readA(r)
			pairs = append(pairs, [2]int32{xa, xa})
		}
	}
	// The point's memory facts hold in before's world.
	value := func(s *simStart, phis map[int]int32, cur *simState, v Value) int32 {
		if v.Kind == Immediate {
			return k.konst(v.Imm)
		}
		if x, ok := phis[v.ID]; ok {
			return x
		}
		return k.read(s, cur, v.ID)
	}
	wb := k.read(&k.sb, st, worldReg)
	wa := k.read(&k.sa, end.st, worldReg)
	for _, r := range k.ownFacts(at, bt) {
		if k.owned(r, readB(r), at, bt, readA, readB, wa, wb) {
			continue
		}
		if !k.infer {
			return fmt.Errorf("register %d does not keep its block%s", r, k.splitReason(st))
		}
		if !slices.Contains(k.failed, simFailed{at, simMem{}, r}) {
			k.failed = append(k.failed, simFailed{at, simMem{}, r})
		}
	}
	for _, f := range k.memFacts(at, bt) {
		load := k.g.Add(vg.Node{Op: OpLoad.String(), Kids: []int32{wb, value(&k.sb, pb, st, f.base), value(&k.sb, pb, st, f.index)}})
		pair := [2]int32{value(&k.sa, pa, end.st, f.value), load}
		if !k.infer {
			pairs = append(pairs, pair)
		} else if k.oblige([][2]int32{pair}, st.repl) != nil {
			if !slices.Contains(k.failed, simFailed{at, f, -1}) {
				k.failed = append(k.failed, simFailed{at, f, -1})
			}
		}
	}
	return k.oblige(pairs, st.repl)
}

// simConst memoizes evalConst.
type simConst struct {
	v  uint64
	ok bool
}

// evalConst evaluates node x when the path's facts make it constant.
func (k *simCheck) evalConst(x int32, repl map[int32]int32, memo map[int32]simConst) (uint64, bool) {
	if c, ok := memo[x]; ok {
		return c.v, c.ok
	}
	memo[x] = simConst{}
	var c simConst
	n := &k.g.Nodes[x]
	r, replaced := repl[x]
	switch {
	case replaced && r != x:
		c.v, c.ok = k.evalConst(r, repl, memo)
	case n.Op == "const":
		c = simConst{n.Imm, true}
	case n.Op == "gamma" && n.Text == "" && len(n.Kids) == 3:
		if cond, ok := k.evalConst(n.Kids[0], repl, memo); ok {
			arm := n.Kids[2]
			if cond != 0 {
				arm = n.Kids[1]
			}
			c.v, c.ok = k.evalConst(arm, repl, memo)
		}
	case n.Imm == 0 && n.Text == "" && (len(n.Kids) == 1 || len(n.Kids) == 2):
		u, ok1 := k.evalConst(n.Kids[0], repl, memo)
		v, ok2 := uint64(0), true
		if len(n.Kids) == 2 {
			v, ok2 = k.evalConst(n.Kids[1], repl, memo)
		}
		switch {
		case ok1 && ok2:
			c.v, c.ok = bv.EvalOp(n.Op, u, v)
		case len(n.Kids) == 2 && (n.Op == "and" || n.Op == "mul") && ((ok1 && u == 0) || (ok2 && v == 0)):
			c = simConst{0, true}
		}
	}
	memo[x] = c
	return c.v, c.ok
}

// addFact records that 0/1 condition c is v on the path, with what
// follows: a negation's operand is the other value, an equality with a
// constant replaces its other side. It reports false when the facts
// contradict (the path is infeasible).
func (k *simCheck) addFact(repl map[int32]int32, c int32, v uint64) bool {
	if old, ok := repl[c]; ok {
		if n := &k.g.Nodes[old]; n.Op == "const" {
			return n.Imm == v
		}
	}
	repl[c] = k.konst(v)
	n := k.g.Nodes[c]
	isConst := func(x int32) bool { return k.g.Nodes[x].Op == "const" }
	switch {
	case n.Op == "xor" && len(n.Kids) == 2 && isConst(n.Kids[1]) && k.g.Nodes[n.Kids[1]].Imm == 1:
		return k.addFact(repl, n.Kids[0], 1-v)
	case n.Op == "seteq" && len(n.Kids) == 2 && v == 1:
		x, y := n.Kids[0], n.Kids[1]
		if isConst(x) {
			x, y = y, x
		}
		if isConst(y) && !isConst(x) {
			if old, ok := repl[x]; ok && old != y && isConst(old) {
				return false
			}
			repl[x] = y
		}
	}
	return true
}

// canon is x in the canonical form both sides share whatever operands
// held constants: operations on constants folded, x − c as x + (−c) (the
// builder reads an immediate operand so, and one side may hold c in a
// register). Memoized per synchronization point.
func (k *simCheck) canon(x int32) int32 { return k.rebuild(x, nil, k.canonMemo) }

// subst is canonical x with the path's facts substituted: equal to x
// wherever the path runs.
func (k *simCheck) subst(x int32, repl map[int32]int32, memo map[int32]int32) int32 {
	return k.rebuild(x, repl, memo)
}

func (k *simCheck) rebuild(x int32, repl map[int32]int32, memo map[int32]int32) int32 {
	if r, ok := memo[x]; ok {
		return r
	}
	if r, ok := repl[x]; ok && r != x {
		memo[x] = r
		return r
	}
	if x == k.factWorld {
		// The world at the point: substituting the path's facts into
		// the values its memory facts store would build an equal world
		// that forward no longer recognizes as the point's.
		memo[x] = x
		return x
	}
	n := k.g.Nodes[x]
	r := x
	if len(n.Kids) > 0 {
		var kids []int32
		for i, kid := range n.Kids {
			s := k.rebuild(kid, repl, memo)
			if s != kid && kids == nil {
				kids = slices.Clone(n.Kids)
			}
			if kids != nil {
				kids[i] = s
			}
		}
		op := n.Op
		pure := n.Imm == 0 && n.Text == ""
		if op == "sub" && pure && len(n.Kids) == 2 {
			last := n.Kids[1]
			if kids != nil {
				last = kids[1]
			}
			if c := &k.g.Nodes[last]; c.Op == "const" {
				if kids == nil {
					kids = slices.Clone(n.Kids)
				}
				op, kids[1] = "add", k.konst(-c.Imm)
			}
		}
		if kids != nil {
			r = k.g.Add(vg.Node{Op: op, Imm: n.Imm, Text: n.Text, Kids: kids})
		}
		if v, ok := k.fold(r); ok {
			r = k.konst(v)
		} else if v, ok := k.offsetCompare(r); ok {
			r = k.konst(v)
		} else if m := &k.g.Nodes[r]; m.Op == "gamma" && len(m.Kids) == 3 && k.g.Nodes[m.Kids[0]].Op == "const" {
			// A choice on a decided condition is the arm it chooses.
			r = m.Kids[2]
			if k.g.Nodes[m.Kids[0]].Imm != 0 {
				r = m.Kids[1]
			}
		} else if v, ok := k.forward(r); ok {
			// A memory fact's value is a symbol of the point, which the
			// path's facts may decide.
			r = k.rebuild(v, repl, memo)
		}
	}
	memo[x] = r
	return r
}

// checkedOffset reports that x is the result of a checked addition of
// constant d to y: where it is a value, the addition did not overflow,
// so x = y + d exactly.
func (k *simCheck) checkedOffset(x int32) (y int32, d int64, ok bool) {
	p := &k.g.Nodes[x]
	if p.Op != "proj" || p.Imm != 0 || len(p.Kids) != 1 {
		return 0, 0, false
	}
	a := &k.g.Nodes[p.Kids[0]]
	if a.Op != "addck" || a.Imm != 0 || a.Text != "" || len(a.Kids) < 3 {
		return 0, 0, false
	}
	for i, j := 1, 2; i <= 2; i, j = i+1, j-1 {
		if c := &k.g.Nodes[a.Kids[j]]; c.Op == "const" {
			return a.Kids[i], int64(c.Imm), true
		}
	}
	return 0, 0, false
}

// offsetCompare decides setlt(y, y + d) and setlt(y + d, y) where y + d
// is a checked addition (checkedOffset): d > 0 and d < 0 respectively.
func (k *simCheck) offsetCompare(x int32) (uint64, bool) {
	n := &k.g.Nodes[x]
	if n.Op != "setlt" || n.Imm != 0 || n.Text != "" || len(n.Kids) != 2 {
		return 0, false
	}
	b2i := func(b bool) uint64 {
		if b {
			return 1
		}
		return 0
	}
	if y, d, ok := k.checkedOffset(n.Kids[1]); ok && y == n.Kids[0] {
		return b2i(d > 0), true
	}
	if y, d, ok := k.checkedOffset(n.Kids[0]); ok && y == n.Kids[1] {
		return b2i(d < 0), true
	}
	return 0, false
}

// forward is the value word load x reads when a store over its world
// wrote that word (same base and index), past effects that leave the word
// (stores of the same base at other constant indices, ...); else, when it
// passes any, the load of the word from the earliest world it reaches, so
// that loads of one word across such effects are one node.
func (k *simCheck) forward(x int32) (int32, bool) {
	n := &k.g.Nodes[x]
	if n.Op != "load" || n.Imm != 0 || n.Text != "" || len(n.Kids) != 3 {
		return 0, false
	}
	base, index := n.Kids[1], n.Kids[2]
	stop := func(w int32) (int32, bool) {
		if w == n.Kids[0] {
			return 0, false
		}
		return k.g.Add(vg.Node{Op: "load", Kids: []int32{w, base, index}}), true
	}
	for w := n.Kids[0]; ; {
		if w == k.factWorld {
			// Else the facts' stores below are walked like any.
			if v, ok := k.factLoads[[2]int32{base, index}]; ok {
				return v, true
			}
		}
		p := &k.g.Nodes[w]
		if p.Op != "proj" || p.Imm != 1 || len(p.Kids) != 1 {
			return stop(w)
		}
		s := &k.g.Nodes[p.Kids[0]]
		switch s.Op {
		case "addck", "subck", "mulck", "div", "mod":
			// A checked operation or a division returns or traps:
			// it writes no memory (vg's memoryNeutral).
			if len(s.Kids) >= 3 {
				w = s.Kids[0]
				continue
			}
		case "alloc":
			// An allocation writes only its new block.
			if len(s.Kids) >= 1 {
				w = s.Kids[0]
				continue
			}
		case "call":
			// A call whose summary writes no block (bit 63: the
			// summary's blocks; none listed).
			if len(s.Kids) >= 1 && s.Imm&(1<<63) != 0 && s.Imm&(1<<62-1) == 0 {
				w = s.Kids[0]
				continue
			}
		case "atomic":
			// A program's atomic access (vg's passesAtomic: the
			// runtime's are Imm 1) writes at most its own word, none
			// for a get, and publishes no other thread's write of a
			// word a plain load reads, unless that is a data symbol:
			// the load's base with its constant displacements taken
			// off (vg's wordAddress) is no data symbol's address.
			if s.Imm != 0 || len(s.Kids) < 7 {
				break
			}
			if root, _, ok := k.wordAt(base, k.konst(0)); ok && k.g.Nodes[root].Op != "dataaddr" &&
				(s.Text == "get" || k.sameWord(s.Kids[5], s.Kids[6], base, index) == wordsDistinct) {
				w = s.Kids[0]
				continue
			}
		case "vector":
			// A vector store (world, destination, source, value, count)
			// writes count words from its destination (vg's
			// forwardVector): another block's words and its block's
			// words outside the range keep their values; a filled word
			// is the value. A reduction or fold stores nothing
			// (vectorStores).
			if s.Imm != 0 || len(s.Kids) < 5 {
				break
			}
			if strings.HasPrefix(s.Text, "reduce-") || strings.HasPrefix(s.Text, "fold-") {
				w = s.Kids[0]
				continue
			}
			lr, lo, lok := k.wordAt(base, index)
			dr, do, dok := k.wordAt(s.Kids[1], k.konst(0))
			cnt := &k.g.Nodes[s.Kids[4]]
			if lok && dok && lr == dr && cnt.Op == "const" && cnt.Imm < 1<<60 {
				if lo < do || lo >= do+int64(cnt.Imm) {
					w = s.Kids[0]
					continue
				}
				if s.Text == "fill:" && len(s.Kids) == 5 {
					return s.Kids[3], true
				}
				break
			}
			if k.distinctBlocks(s.Kids[1], base) || dok && lok && k.distinctBlocks(dr, lr) {
				w = s.Kids[0]
				continue
			}
		case "store":
			if len(s.Kids) != 5 || s.Imm != 0 || s.Text != "" || k.g.Nodes[s.Kids[4]].Op != "none" {
				break
			}
			switch k.sameWord(s.Kids[1], s.Kids[2], base, index) {
			case wordsSame:
				return s.Kids[3], true
			case wordsDistinct:
				w = s.Kids[0]
				continue
			}
		}
		if k.passesSealed(w, base, index) {
			w = s.Kids[0]
			continue
		}
		return stop(w)
	}
}

// passesSealed reports whether a load of the word at (base, index) reads
// the same over effect e as before it because the word is of a block
// allocated in the segment that no effect up to e received (sealedTo)
// and e does not access through an address derived from it: vg's
// sealedBlock and outsideBlock. Memory safety (an access stays within
// the block its address derives from) keeps every other access out of
// the block. Arena resets and releases, and byte stores, which vg keeps
// too, are not passed. world is the world after e.
func (k *simCheck) passesSealed(world, base, index int32) bool {
	n := &k.g.Nodes[k.g.Nodes[world].Kids[0]]
	if len(n.Kids) == 0 || !k.isWorld(n.Kids[0]) {
		return false
	}
	switch n.Op {
	case "storeb", "heapreset", "regionexit", "freetop", "heapmark", "regionenter":
		return false
	}
	root := base
	if r, _, ok := k.wordAt(base, index); ok {
		root = r
	}
	if !k.freshPointer(root) {
		return false
	}
	if !k.sealedTo(world, root) {
		return false
	}
	// sealedTo checked e's operands but its addresses.
	switch n.Op {
	case "store":
		return len(n.Kids) == 5 && !k.mentions(n.Kids[1], root)
	case "atomic":
		return len(n.Kids) >= 7 && !k.mentions(n.Kids[5], root)
	case "vector":
		return len(n.Kids) >= 5 && !k.mentions(n.Kids[1], root)
	}
	return true
}

// freshPointer reports whether x is the pointer of an allocation of the
// segment or of a block it owns from its start (simCheck.own).
func (k *simCheck) freshPointer(x int32) bool {
	return k.allocOf(x) >= 0 || k.own[x]
}

// allocOf is the allocation whose pointer x is, or −1.
func (k *simCheck) allocOf(x int32) int32 {
	n := &k.g.Nodes[x]
	if n.Op == "proj" && n.Imm == 0 && len(n.Kids) == 1 && k.g.Nodes[n.Kids[0]].Op == "alloc" {
		return n.Kids[0]
	}
	return -1
}

// kept reports whether world w is reached from the allocation of pointer
// ptr (freshPointer), or from the point when the allocation is not on
// the way, by effects that received no value derived from ptr but as an
// address they access (sealedTo) and released no arena memory, which a
// later allocation could hand out again at an address another register
// holds.
func (k *simCheck) kept(w, ptr int32) bool {
	alloc := k.allocOf(ptr)
	for x := w; x != k.world; {
		p := &k.g.Nodes[x]
		if p.Op != "proj" || p.Imm != 1 || len(p.Kids) != 1 {
			return false
		}
		e := p.Kids[0]
		if e == alloc {
			return true
		}
		n := &k.g.Nodes[e]
		switch n.Op {
		case "heapreset", "regionexit", "freetop":
			return false
		}
		if len(n.Kids) == 0 || !k.isWorld(n.Kids[0]) || !k.receivesOnlyAddress(n, ptr) {
			return false
		}
		x = n.Kids[0]
	}
	return true
}

// owned reports whether before register r, holding vb at the end of a
// path into a point (after enters at, before bt; readA, readB and wa, wb
// the two sides' registers and worlds there), keeps the point's
// ownership fact: vb is the pointer of a block the segment allocated or
// owns from its start, neither side's path passed it to an effect or
// released arena memory (kept), and no live register at the point holds
// a value computed from it but r and its partner in after, which the
// relation makes equal to it. With no cell holding it (the stores kept
// passes wrote none, and none held it at the start), every address of
// the block at the point is r's: an access through another register's
// value, or one computed from it, is outside the block (memory safety).
func (k *simCheck) owned(r int, vb int32, at, bt int, readA, readB func(int) int32, wa, wb int32) bool {
	// An address a constant number of words into the block (past an
	// array's header) is the block's too: the next point's symbol for r
	// is the root its accesses then address from.
	if root, _, ok := k.wordAt(vb, k.konst(0)); ok {
		vb = root
	}
	if !k.freshPointer(vb) || !k.kept(wb, vb) || !k.kept(wa, vb) {
		return false
	}
	for r2 := range k.b.regs {
		if r2 != r && k.b.live[bt].has(r2) && k.mentions(readB(r2), vb) {
			return false
		}
	}
	// After's own pointer, its partner's value, is proved equal to vb
	// (oblige) but may be another node (an allocation of an operand
	// computed otherwise): the checks by node hold for it too.
	x, related := k.partner(at, r)
	va := vb
	if related && x.Kind == VReg {
		va = readA(x.ID)
		if root, _, ok := k.wordAt(va, k.konst(0)); ok {
			va = root
		}
		if va != vb && !k.kept(wa, va) {
			return false
		}
	}
	for r2 := range k.a.regs {
		if related && x.Kind == VReg && x.ID == r2 || !k.a.live[at].has(r2) {
			continue
		}
		if v := readA(r2); k.mentions(v, vb) || va != vb && k.mentions(v, va) {
			return false
		}
	}
	return true
}

// isWorld reports whether x is a world: the point's or one an effect
// leaves.
func (k *simCheck) isWorld(x int32) bool {
	n := &k.g.Nodes[x]
	return n.Op == "world0" || n.Op == "proj" && n.Imm == 1 && len(n.Kids) == 1
}

// sealedTo reports whether world w is reached from the allocation of
// pointer ptr (freshPointer), or from the point when ptr is a block owned
// from there, by effects that received no value derived
// from ptr but as an address they access: no call, system call, thread
// or other effect got it, no store wrote it into a cell. The block's
// address is then in no cell and no operand of an effect up to w, so
// only accesses through addresses computed from ptr reach the block.
func (k *simCheck) sealedTo(w, ptr int32) bool {
	key := [2]int32{w, ptr}
	if r, ok := k.sealed[key]; ok {
		return r
	}
	alloc := k.allocOf(ptr)
	r := false
	for x := w; ; {
		if done, ok := k.sealed[[2]int32{x, ptr}]; ok {
			r = done
			break
		}
		if x == k.world {
			// A block owned from the point: no cell held its address
			// and no effect had it there.
			r = k.own[ptr]
			break
		}
		p := &k.g.Nodes[x]
		if p.Op != "proj" || p.Imm != 1 || len(p.Kids) != 1 {
			break
		}
		e := p.Kids[0]
		if e == alloc {
			r = true
			break
		}
		n := &k.g.Nodes[e]
		if len(n.Kids) == 0 || !k.isWorld(n.Kids[0]) || !k.receivesOnlyAddress(n, ptr) {
			break
		}
		x = n.Kids[0]
	}
	k.sealed[key] = r
	return r
}

// receivesOnlyAddress reports whether effect n's operands but its world
// derive from ptr only where they are addresses it accesses
// (addressOperand).
func (k *simCheck) receivesOnlyAddress(n *vg.Node, ptr int32) bool {
	for i, kid := range n.Kids[1:] {
		if !k.addressOperand(n, i+1) && k.mentions(kid, ptr) {
			return false
		}
	}
	return true
}

// addressOperand reports whether operand j of effect n is an address it
// accesses: a store's, an atomic access's block, a vector instruction's
// destination and sources (its C operand is one when its program reads
// y = C[sy·j]).
func (k *simCheck) addressOperand(n *vg.Node, j int) bool {
	switch n.Op {
	case "store":
		return j == 1
	case "atomic":
		return j == 5
	case "vector":
		if j == 1 || j == 2 {
			return true
		}
		if j != 3 {
			return false
		}
		_, steps, _, err := decodeStridedProgram(n.Text)
		return err == nil && slices.ContainsFunc(steps, func(s vectorStep) bool { return s.a == "y" || s.b == "y" })
	}
	return false
}

// mentions reports whether value x is computed from ptr: whether ptr is
// reachable from x through operands other than worlds, loads and the
// addresses effects access (addressOperand). A value read from memory
// derives from ptr only when a cell holds it, which the worlds sealedTo
// and kept accept rule out, whatever address it is read from (the
// block's own words too).
func (k *simCheck) mentions(x, ptr int32) bool {
	seen := map[int32]bool{}
	stack := []int32{x}
	for len(stack) > 0 {
		y := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if y == ptr {
			return true
		}
		if seen[y] || k.isWorld(y) {
			continue
		}
		seen[y] = true
		n := &k.g.Nodes[y]
		if (n.Op == "load" || n.Op == OpLoadByte.String()) && len(n.Kids) == 3 && k.isWorld(n.Kids[0]) {
			continue
		}
		if len(n.Kids) > 0 && k.isWorld(n.Kids[0]) {
			for j, kid := range n.Kids[1:] {
				if !k.addressOperand(n, j+1) {
					stack = append(stack, kid)
				}
			}
			continue
		}
		stack = append(stack, n.Kids...)
	}
	return false
}

// Relations of two word addresses (sameWord).
const (
	wordsUnknown = iota
	wordsSame
	wordsDistinct
)

// wordAt is the word at word index index of address base as a root
// address and a constant word offset from it, base's constant multiples
// of 8 (either operand of an add, as vg's displacement) moved into the
// offset. Offsets stay below 2⁵⁹ in magnitude, so two of them differ in
// a word address (mod 2⁶⁴) exactly when they differ.
func (k *simCheck) wordAt(base, index int32) (root int32, off int64, ok bool) {
	const limit = 1 << 59
	i := &k.g.Nodes[index]
	if i.Op != "const" || int64(i.Imm) <= -limit || int64(i.Imm) >= limit {
		return 0, 0, false
	}
	root, off = base, int64(i.Imm)
	for range 64 {
		n := &k.g.Nodes[root]
		if n.Op != "add" || n.Imm != 0 || n.Text != "" || len(n.Kids) != 2 {
			return root, off, true
		}
		x, c := n.Kids[0], &k.g.Nodes[n.Kids[1]]
		if c.Op != "const" || int64(c.Imm)%8 != 0 {
			x, c = n.Kids[1], &k.g.Nodes[n.Kids[0]]
		}
		if c.Op != "const" || int64(c.Imm)%8 != 0 {
			return root, off, true
		}
		d := int64(c.Imm) / 8
		if d <= -limit || d >= limit || off+d <= -limit || off+d >= limit {
			return 0, 0, false
		}
		root, off = x, off+d
	}
	return 0, 0, false
}

// sameWord relates the words at (base, index) and (base2, index2):
// equal operands, or one root at equal or different word offsets, or
// distinct blocks.
func (k *simCheck) sameWord(base, index, base2, index2 int32) int {
	if base == base2 && index == index2 {
		return wordsSame
	}
	r, o, ok := k.wordAt(base, index)
	r2, o2, ok2 := k.wordAt(base2, index2)
	switch {
	case ok && ok2 && r == r2 && o == o2:
		return wordsSame
	case ok && ok2 && r == r2:
		return wordsDistinct
	case k.distinctBlocks(base, base2), ok && ok2 && k.distinctBlocks(r, r2):
		return wordsDistinct
	}
	return wordsUnknown
}

// distinctBlocks reports whether addresses x and y are of distinct
// blocks: distinct allocations of the segment, or one allocation of the
// segment and a parameter or symbol (a value from before it).
func (k *simCheck) distinctBlocks(x, y int32) bool {
	fresh := func(b int32) (int32, bool) {
		n := &k.g.Nodes[b]
		if n.Op == "proj" && n.Imm == 0 && len(n.Kids) == 1 && k.g.Nodes[n.Kids[0]].Op == "alloc" {
			return n.Kids[0], true
		}
		return 0, false
	}
	old := func(b int32) bool { return k.g.Nodes[b].Op == "param" }
	ax, fx := fresh(x)
	ay, fy := fresh(y)
	return (fx && fy && ax != ay) || (fx && old(y)) || (fy && old(x))
}

// fold evaluates x when its operands are constants (a value choice when
// its condition is).
func (k *simCheck) fold(x int32) (uint64, bool) {
	n := &k.g.Nodes[x]
	at := func(i int) (uint64, bool) {
		c := &k.g.Nodes[n.Kids[i]]
		return c.Imm, c.Op == "const"
	}
	switch {
	case n.Op == "gamma" && n.Text == "" && len(n.Kids) == 3:
		if c, ok := at(0); ok {
			arm := 2
			if c != 0 {
				arm = 1
			}
			return at(arm)
		}
	case n.Imm == 0 && n.Text == "" && (len(n.Kids) == 1 || len(n.Kids) == 2):
		u, ok := at(0)
		v := uint64(0)
		if ok && len(n.Kids) == 2 {
			v, ok = at(1)
		}
		if ok {
			return bv.EvalOp(n.Op, u, v)
		}
	}
	return 0, false
}

// oblige proves each pair equal under the path's facts: equal nodes,
// equal after substituting the facts, equal constants, or by vg.Prove
// on the pair's subgraph.
//
// The pairs are proved together: vg.Prove's dead allocation erasure
// (vg/erase.go) equates worlds only modulo the blocks its roots do not
// reach, so a world proved equal alone could differ in a block a
// register of the pair list points into. The roots are tuples (chains of
// outcome nodes) of every pair's side.
func (k *simCheck) oblige(pairs [][2]int32, repl map[int32]int32) error {
	memo := map[int32]int32{}
	xs := make([]int32, len(pairs))
	ys := make([]int32, len(pairs))
	differ := -1
	for i, p := range pairs {
		x, y := k.canon(p[0]), k.canon(p[1])
		x, y = k.subst(x, repl, memo), k.subst(y, repl, memo)
		xs[i], ys[i] = x, y
		if x != y && differ < 0 {
			differ = i
		}
	}
	if differ < 0 {
		return nil
	}
	// Erasing an allocation one side does not need may make its
	// conditions the other's, which the path's facts decide.
	x, y := k.tuple(xs), k.tuple(ys)
	for range 4 {
		ex, ey := k.eraseDead(x), k.eraseDead(y)
		if ex == x && ey == y {
			break
		}
		x, y = k.subst(ex, repl, map[int32]int32{}), k.subst(ey, repl, map[int32]int32{})
	}
	if x != y && !k.proveEq(x, y) {
		return fmt.Errorf("obligation %s = %s not proved", k.describe(pairs[differ][0], 3), k.describe(pairs[differ][1], 3))
	}
	return nil
}

// simEraseRounds bounds eraseDead's rounds.
const simEraseRounds = 16

// eraseDead is root t, one side's tuple, with the allocations of the
// segment its values do not need erased: vg's dead allocation erasure
// (vg/erase.go, whose soundness argument this follows) applied to one
// side alone. vg.Prove erases an allocation only when neither root needs
// it, and the sides' graphs share nodes: an allocation before makes and
// drops (a replaced aggregate) is often the very node of an allocation
// after keeps, at the same world. An allocation of a constant size is
// erased when every node reachable from t that reads its pointer (or
// the pointer plus constants) is such an address or a store through it
// of a value and index that are not: no value derives from the pointer
// and no cell holds it, so no other access reaches its block (memory
// safety), and the worlds after it and after the stores into it are the
// worlds before them modulo the block. Loads through it were forwarded
// already (forward); one that was not keeps it.
func (k *simCheck) eraseDead(t int32) int32 {
	for range simEraseRounds {
		order, users := k.reach(t)
		drop := map[int32]int32{} // erased world → the world before it
		for _, a := range order {
			n := &k.g.Nodes[a]
			if n.Op != "alloc" || n.Imm != 0 || n.Text != "" || len(n.Kids) < 2 || k.g.Nodes[n.Kids[1]].Op != "const" {
				continue
			}
			var ptr, after int32 = -1, -1
			ok := true
			for _, u := range users[a] {
				switch un := &k.g.Nodes[u]; {
				case un.Op == "proj" && un.Imm == 0 && len(un.Kids) == 1:
					ptr = u
				case un.Op == "proj" && un.Imm == 1 && len(un.Kids) == 1:
					after = u
				default:
					ok = false
				}
			}
			if !ok || after < 0 {
				continue
			}
			stores, ok := k.deadBlock(t, ptr, users)
			if !ok {
				continue
			}
			drop[after] = n.Kids[0]
			for _, s := range stores {
				for _, u := range users[s] {
					drop[u] = k.g.Nodes[s].Kids[0]
				}
			}
		}
		if len(drop) == 0 {
			return t
		}
		t = k.dropWorlds(t, drop, map[int32]int32{})
	}
	return t
}

// erased is eraseDead(x), memoized per synchronization point.
func (k *simCheck) erased(x int32) int32 {
	if r, ok := k.eraseMemo[x]; ok {
		return r
	}
	r := k.eraseDead(x)
	k.eraseMemo[x] = r
	return r
}

// reach returns the nodes reachable from t, operands first, and the
// users of each among them.
func (k *simCheck) reach(t int32) ([]int32, map[int32][]int32) {
	seen := map[int32]bool{t: true}
	users := map[int32][]int32{}
	order := []int32{}
	stack := []int32{t}
	for len(stack) > 0 {
		x := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		order = append(order, x)
		for _, kid := range k.g.Nodes[x].Kids {
			users[kid] = append(users[kid], x)
			if !seen[kid] {
				seen[kid] = true
				stack = append(stack, kid)
			}
		}
	}
	return order, users
}

// deadBlock reports whether pointer ptr (−1: none reachable) of an
// allocation serves the nodes reachable from t only as an address, plus
// constants, of stores of values and indices that do not derive from
// it, and returns those stores.
func (k *simCheck) deadBlock(t, ptr int32, users map[int32][]int32) ([]int32, bool) {
	if ptr < 0 {
		return nil, true
	}
	derived := map[int32]bool{ptr: true}
	queue := []int32{ptr}
	var stores []int32
	for len(queue) > 0 {
		d := queue[0]
		queue = queue[1:]
		if d == t {
			return nil, false
		}
		for _, u := range users[d] {
			un := &k.g.Nodes[u]
			switch {
			case un.Op == "add" && un.Imm == 0 && un.Text == "" && len(un.Kids) == 2 && un.Kids[0] == d && k.g.Nodes[un.Kids[1]].Op == "const":
				if !derived[u] {
					derived[u] = true
					queue = append(queue, u)
				}
			case un.Op == "store" && un.Imm == 0 && un.Text == "" && len(un.Kids) == 5 && un.Kids[1] == d && k.g.Nodes[un.Kids[4]].Op == "none":
				if !slices.Contains(stores, u) {
					stores = append(stores, u)
				}
			default:
				return nil, false
			}
		}
	}
	for _, s := range stores {
		kids := k.g.Nodes[s].Kids
		if derived[kids[0]] || derived[kids[2]] || derived[kids[3]] {
			return nil, false
		}
		for _, u := range users[s] {
			if un := &k.g.Nodes[u]; un.Op != "proj" || un.Imm != 1 || len(un.Kids) != 1 {
				return nil, false
			}
		}
	}
	return stores, true
}

// dropWorlds rebuilds x with each world of drop replaced by the world
// before it.
func (k *simCheck) dropWorlds(x int32, drop map[int32]int32, memo map[int32]int32) int32 {
	if r, ok := memo[x]; ok {
		return r
	}
	r := x
	if w, ok := drop[x]; ok {
		r = k.dropWorlds(w, drop, memo)
	} else if n := k.g.Nodes[x]; len(n.Kids) > 0 {
		var kids []int32
		for i, kid := range n.Kids {
			s := k.dropWorlds(kid, drop, memo)
			if s != kid && kids == nil {
				kids = slices.Clone(n.Kids)
			}
			if kids != nil {
				kids[i] = s
			}
		}
		if kids != nil {
			r = k.g.Add(vg.Node{Op: n.Op, Imm: n.Imm, Text: n.Text, Kids: kids})
		}
	}
	memo[x] = r
	return r
}

// tuple is the node of the values xs: a chain of outcome nodes, which
// the prover compares operand by operand.
func (k *simCheck) tuple(xs []int32) int32 {
	r := k.konst(0)
	for i := len(xs) - 1; i >= 0; i -= 2 {
		y := k.konst(0)
		if i > 0 {
			y = xs[i-1]
		}
		r = k.g.Add(vg.Node{Op: "outcome", Kids: []int32{y, xs[i], r}})
	}
	return r
}

// proveEq proves nodes x and y equal by vg.Prove on their subgraph,
// memoized per synchronization point.
func (k *simCheck) proveEq(x, y int32) bool {
	key := [2]int32{min(x, y), max(x, y)}
	if r, ok := k.proved[key]; ok {
		return r
	}
	g := &vg.Graph{}
	copied := map[int32]int32{}
	var copyNode func(x int32) int32
	copyNode = func(x int32) int32 {
		if c, ok := copied[x]; ok {
			return c
		}
		n := k.g.Nodes[x]
		kids := make([]int32, len(n.Kids))
		for i, kid := range n.Kids {
			kids[i] = copyNode(kid)
		}
		c := g.Add(vg.Node{Op: n.Op, Imm: n.Imm, Text: n.Text, Kids: kids})
		copied[x] = c
		return c
	}
	a, b := copyNode(x), copyNode(y)
	r := vg.Prove(g, a, b, vgBudget)
	k.proved[key] = r
	return r
}

// describe writes node x to depth levels, for refusal reasons.
func (k *simCheck) describe(x int32, depth int) string {
	n := &k.g.Nodes[x]
	s := n.Op
	if n.Imm != 0 || n.Op == "const" {
		s += fmt.Sprintf("#%d", n.Imm)
	}
	if n.Text != "" {
		s += fmt.Sprintf("%q", n.Text)
	}
	if len(n.Kids) == 0 {
		return s
	}
	if depth == 0 {
		return s + "(…)"
	}
	parts := make([]string, len(n.Kids))
	for i, kid := range n.Kids {
		parts[i] = k.describe(kid, depth-1)
	}
	return s + "(" + strings.Join(parts, " ") + ")"
}

// witnessProof checks the witness log recorded for the change of before
// (whose text is beforeText) into after (afterText), expanding the
// recorded calls with their bodies in m, and returns its claim.
func witnessProof(before, after *Function, beforeText, afterText []byte, log *witnessLog, calls callSummaries, m *Module) (ruleClaim, bool) {
	if log == nil || !before.Signature().Equal(after.Signature()) {
		return ruleClaim{}, false
	}
	callees := map[string]*Function{}
	for _, s := range log.sites {
		if callees[s.callee] != nil {
			continue
		}
		if m == nil {
			return ruleClaim{}, false
		}
		i := slices.IndexFunc(m.Functions, func(f Function) bool { return f.Name == s.callee })
		if i < 0 {
			return ruleClaim{}, false
		}
		callees[s.callee] = &m.Functions[i]
	}
	bx, err := expandSites(before, log.sites, callees)
	if err != nil {
		return ruleClaim{}, false
	}
	w, ok := buildSimWitness(bx, after, log)
	if !ok || refineFacts(bx, after, w, calls) != nil {
		return ruleClaim{}, false
	}
	return ruleClaim{relation: relWitness, lhs: encodeWitnessPayload(beforeText, afterText, callees, calls, bx, after, w)}, true
}

// witnessRefuted runs on a change a witness proved the interpreted
// search for a counterexample that the provers' path runs before any
// prover (refuted), so a change that search refutes is reported alike
// whichever path proves it.
func witnessRefuted(before, after *Function, beforeHash hash.Hash) bool {
	bad, _ := refuted(before, after, beforeHash)
	return bad
}

// witnessStages are the stages whose passes record a witness: inlining
// (the calls it expanded), unrolling (the peeled iterations), and the
// CFG rewrites, memory forwarding, constant propagation and e-graph
// extraction (their substitutions; a rewritten class's value is related
// at every point, its rewritten instructions checked on the paths).
// Other stages are left to the provers.
var witnessStages = map[string]bool{stageInline: true, stageUnroll: true, stageCFG: true, stageMemory: true, stageSCCP: true, stageAegraph: true}

const witnessMagic = "HIWIT1"

func appendBytes(out, b []byte) []byte {
	return append(binary.AppendUvarint(out, uint64(len(b))), b...)
}

func appendValue(out []byte, v Value) []byte {
	if v.Kind == Immediate {
		return binary.AppendUvarint(append(out, 2), v.Imm)
	}
	return binary.AppendUvarint(append(out, 1), uint64(v.ID))
}

func appendRegMap(out []byte, m map[int]Value) []byte {
	out = binary.AppendUvarint(out, uint64(len(m)))
	for _, r := range slices.Sorted(maps.Keys(m)) {
		out = appendValue(binary.AppendUvarint(out, uint64(r)), m[r])
	}
	return out
}

// encodeWitnessPayload is a relWitness claim's payload: the magic, the
// before and after texts, the expanded callees' texts, the call
// summaries (a flag, then appendSummaries of before expanded and after's
// callees) and the witness.
func encodeWitnessPayload(beforeText, afterText []byte, bodies map[string]*Function, calls callSummaries, bx, after *Function, w *simWitness) []byte {
	out := appendBytes(appendBytes([]byte(witnessMagic), beforeText), afterText)
	out = binary.AppendUvarint(out, uint64(len(bodies)))
	for _, name := range slices.Sorted(maps.Keys(bodies)) {
		out = appendBytes(out, bodies[name].appendText(nil))
	}
	if calls == nil {
		out = append(out, 0)
	} else {
		out = calls.appendSummaries(append(out, 1), callees(bx, after))
	}
	out = binary.AppendUvarint(out, uint64(len(w.sites)))
	for _, s := range w.sites {
		out = appendBytes(out, []byte(s.block))
		out = binary.AppendUvarint(out, uint64(s.ordinal))
		out = appendBytes(out, []byte(s.callee))
		out = binary.AppendUvarint(out, uint64(s.base))
		out = appendBytes(out, []byte(s.cont))
		out = binary.AppendUvarint(out, uint64(len(s.labels)))
		for _, l := range s.labels {
			out = appendBytes(out, []byte(l))
		}
	}
	out = binary.AppendUvarint(out, uint64(len(w.syncs)))
	for _, s := range w.syncs {
		out = appendBytes(appendBytes(out, []byte(s.after)), []byte(s.before))
		out = binary.AppendUvarint(out, uint64(s.m+1))
		out = binary.AppendUvarint(out, uint64(len(s.mem)))
		for _, f := range s.mem {
			out = appendValue(appendValue(appendValue(out, f.base), f.index), f.value)
		}
		out = binary.AppendUvarint(out, uint64(len(s.own)))
		for _, r := range s.own {
			out = binary.AppendUvarint(out, uint64(r))
		}
	}
	out = appendRegMap(out, w.global)
	out = binary.AppendUvarint(out, uint64(len(w.maps)))
	for _, m := range w.maps {
		out = appendRegMap(out, m)
	}
	return out
}

// witnessReader decodes a payload, failing once on malformed input.
type witnessReader struct {
	b   []byte
	err error
}

var errWitnessPayload = errors.New("malformed witness payload")

func (r *witnessReader) uint() uint64 {
	if r.err != nil {
		return 0
	}
	v, n := binary.Uvarint(r.b)
	if n <= 0 {
		r.err = errWitnessPayload
		return 0
	}
	r.b = r.b[n:]
	return v
}

func (r *witnessReader) count() int {
	v := r.uint()
	if v > uint64(len(r.b)) {
		r.err = errWitnessPayload
		return 0
	}
	return int(v)
}

func (r *witnessReader) bytes() []byte {
	n := r.count()
	if r.err != nil {
		return nil
	}
	b := r.b[:n]
	r.b = r.b[n:]
	return b
}

func (r *witnessReader) reg() int {
	v := r.uint()
	if v >= 1<<31 {
		r.err = errWitnessPayload
	}
	return int(v)
}

func (r *witnessReader) value() Value {
	if r.err != nil || len(r.b) == 0 {
		r.err = errWitnessPayload
		return Value{}
	}
	kind := r.b[0]
	r.b = r.b[1:]
	switch kind {
	case 1:
		return regValue(r.reg())
	case 2:
		return immediate(r.uint())
	}
	r.err = errWitnessPayload
	return Value{}
}

func (r *witnessReader) regMap() map[int]Value {
	n := r.count()
	if n == 0 {
		return nil
	}
	m := make(map[int]Value, n)
	for range n {
		k := r.reg()
		m[k] = r.value()
	}
	return m
}

// checkWitnessPayload re-checks a relWitness claim: the payload's texts
// hash to the claim's before and after, and after simulates before (its
// recorded calls expanded with the payload's callees) under the witness.
func checkWitnessPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	if len(payload) < len(witnessMagic) || string(payload[:len(witnessMagic)]) != witnessMagic {
		return errWitnessPayload
	}
	r := &witnessReader{b: payload[len(witnessMagic):]}
	beforeText, afterText := r.bytes(), r.bytes()
	if r.err != nil {
		return r.err
	}
	if hash.Bytes(beforeText) != beforeHash || hash.Bytes(afterText) != afterHash {
		return errors.New("witness payload is not the claimed change")
	}
	before, err := ParseFunction(string(beforeText))
	if err != nil {
		return err
	}
	after, err := ParseFunction(string(afterText))
	if err != nil {
		return err
	}
	callees := map[string]*Function{}
	for range r.count() {
		text := r.bytes()
		if r.err != nil {
			return r.err
		}
		fn, err := ParseFunction(string(text))
		if err != nil {
			return err
		}
		callees[fn.Name] = fn
	}
	if r.err != nil || len(r.b) == 0 {
		return errWitnessPayload
	}
	var calls callSummaries
	flag := r.b[0]
	r.b = r.b[1:]
	switch flag {
	case 0:
	case 1:
		cs, rest, err := decodeSummaries(r.b)
		if err != nil {
			return err
		}
		calls, r.b = cs, rest
	default:
		return errWitnessPayload
	}
	w := &simWitness{}
	for range r.count() {
		s := inlineSite{block: string(r.bytes()), ordinal: r.reg(), callee: string(r.bytes()), base: r.reg(), cont: string(r.bytes())}
		for range r.count() {
			s.labels = append(s.labels, string(r.bytes()))
		}
		w.sites = append(w.sites, s)
	}
	for range r.count() {
		s := simSync{after: string(r.bytes()), before: string(r.bytes())}
		s.m = r.reg() - 1
		for range r.count() {
			s.mem = append(s.mem, simMem{base: r.value(), index: r.value(), value: r.value()})
		}
		for range r.count() {
			s.own = append(s.own, r.reg())
		}
		w.syncs = append(w.syncs, s)
	}
	w.global = r.regMap()
	for range r.count() {
		w.maps = append(w.maps, r.regMap())
	}
	if r.err != nil || len(r.b) != 0 {
		return errWitnessPayload
	}
	bx, err := expandSites(before, w.sites, callees)
	if err != nil {
		return err
	}
	return checkSimulation(bx, after, w, calls)
}

// splitReason names the last condition st's path split on.
func (k *simCheck) splitReason(st *simState) string {
	if st.split == 0 {
		return ""
	}
	return " (split on " + k.describe(st.split-1, 3) + ")"
}
