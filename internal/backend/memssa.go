package backend

// Redundant load elimination and store-to-load forwarding over arena
// memory across the whole function, on Memory SSA (Novillo, "Memory SSA —
// A Unified Approach for Sparsely Representing Memory Operations", GCC
// Summit 2007; the design of LLVM's MemorySSA and its clobber walker).
//
// Every instruction that may write memory is a memory definition; memory
// phis sit at the iterated dominance frontier of the definitions (Cytron et
// al., TOPLAS 1991) and renaming over the dominator tree gives each load
// the memory state it reads. A load then walks up its state's definition
// chain, skipping definitions that cannot alias it, until it reaches a
// store of the same location (store forwarding), a dominating load of the
// same location at a state it passed (redundant load), or a clobber. At a
// memory phi the walk continues into every incoming state and succeeds
// when all of them yield the same value, which must dominate the phi.
//
// Aliasing is decided by where an address may point. Every value gets the
// set of its possible origins (unknown, a parameter, an allocation site),
// propagated through copies, constant offsets, phis and selects:
//
//   - alias-eliminate: distinct allocations never alias, and an allocation
//     whose address never escapes (is never stored, returned or passed to
//     a callee that captures it) is reachable only through its own
//     pointers; parameters and pointers of unknown origin may alias each
//     other and every escaped allocation. Accesses at known constant
//     offsets of the same object alias only when their bytes overlap.
//   - modref-precise: a call clobbers only what its callee may write.
//     Module-wide summaries (computeModRef) record, per function, which
//     parameters' objects it may write, whether it writes through pointers
//     of unknown origin, and which parameters it captures — a fixpoint
//     over the call graph that also covers recursion.
//
// Cost: O(I·W) expected for I instructions and walk budget W, plus candidates
// at the queried location and the origin fixpoint (O(I·O/64) per round).

// modRef summarizes what a function may do to memory its caller can see.
type modRef struct {
	modParams   map[int]bool // parameters whose objects it may write
	modIndirect bool         // writes through pointers of unknown origin
	captures    map[int]bool // parameters whose address may outlive the call
	reads       bool         // reads memory, the arena pointer or the outside world
	allocates   bool         // allocates or releases arena memory
}

func (s *modRef) writes() bool { return s.modIndirect || len(s.modParams) > 0 }

// computeModRef summarizes every function of m to a fixpoint.
func computeModRef(m *Module) map[string]*modRef {
	sums := make(map[string]*modRef, len(m.Functions))
	for i := range m.Functions {
		sums[m.Functions[i].Name] = &modRef{modParams: map[int]bool{}, captures: map[int]bool{}}
	}
	// Only direct callers depend on a changed summary. Think of this as
	// the same monotone fixpoint with unaffected functions left off the
	// worklist; recursive calls can enqueue themselves.
	n := len(m.Functions)
	work := make([]int, n)
	queued := make([]bool, n)
	callers := make(map[string][]int)
	for i := range m.Functions {
		work[n-1-i], queued[i] = i, true
		fn := &m.Functions[i]
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			for ii := range b.Insts {
				in := &b.Insts[ii]
				if in.Op != OpCall || sums[in.Target] == nil {
					continue
				}
				list := callers[in.Target]
				if len(list) == 0 || list[len(list)-1] != i {
					callers[in.Target] = append(list, i)
				}
			}
		}
	}
	for len(work) != 0 {
		i := work[len(work)-1]
		work = work[:len(work)-1]
		queued[i] = false
		changed := false
		fn := &m.Functions[i]
		o := originsOf(fn, sums)
		s := sums[fn.Name]
		mark := func(set map[int]bool, k int) {
			if !set[k] {
				set[k] = true
				changed = true
			}
		}
		written := func(v Value) {
			src := o.of(v)
			if src.has(originUnknown) && !s.modIndirect {
				s.modIndirect, changed = true, true
			}
			for p := range o.params {
				if src.has(o.param(p)) {
					mark(s.modParams, p)
				}
			}
		}
		captured := func(v Value) {
			src := o.of(v)
			for p := range o.params {
				if src.has(o.param(p)) {
					mark(s.captures, p)
				}
			}
		}
		flag := func(f *bool) {
			if !*f {
				*f, changed = true, true
			}
		}
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			for ii := range b.Insts {
				inst := &b.Insts[ii]
				switch inst.Op {
				case OpLoad, OpLoadByte, OpAtomic, OpSys, OpJoin, OpHeapMark, OpRegionEnter, OpProfileBase,
					OpCallIndirect, OpMMIORead, OpMMIOWrite:
					flag(&s.reads)
				case OpVector:
					flag(&s.reads)
				case OpAlloc, OpHeapReset, OpRegionExit, OpFreeTop:
					flag(&s.allocates)
				}
				switch inst.Op {
				case OpMMIORead, OpMMIOWrite:
					// A device may write memory by DMA.
					if !s.modIndirect {
						s.modIndirect, changed = true, true
					}
				case OpCallIndirect:
					// Its callee does what its declared row allows.
					allocates, anything := indirectWrites(inst)
					if anything && !s.modIndirect {
						s.modIndirect, changed = true, true
					}
					if allocates {
						flag(&s.allocates)
					}
					for _, arg := range inst.Args {
						if allocates || anything {
							written(arg)
						}
						captured(arg)
					}
				case OpStore, OpStoreByte:
					written(inst.A)
					captured(inst.C)
				case OpVector:
					if vectorStores(inst) {
						written(inst.A)
					}
					if inst.Target == "fill:" {
						captured(inst.C) // stored into every element
					}
				case OpAtomic:
					if inst.Target != atomicGet {
						written(inst.Args[0])
					}
				case OpSpawn:
					// The thread writes whatever Shared words its
					// closure reaches, concurrently.
					if !s.modIndirect {
						s.modIndirect, changed = true, true
					}
				case OpSys:
					for _, buf := range sysWrites(inst) {
						written(buf)
					}
				case OpCall:
					callee := sums[inst.Target]
					if callee == nil {
						flag(&s.reads)
						flag(&s.allocates)
						continue
					}
					if callee.modIndirect && !s.modIndirect {
						s.modIndirect, changed = true, true
					}
					if callee.reads {
						flag(&s.reads)
					}
					if callee.allocates {
						flag(&s.allocates)
					}
					for j, arg := range inst.Args {
						if callee.modParams[j] {
							written(arg)
						}
						if callee.captures[j] {
							captured(arg)
						}
					}
				}
			}
			if b.Term.Kind == TermReturn {
				captured(b.Term.Value)
			}
		}
		if changed {
			for _, caller := range callers[fn.Name] {
				if !queued[caller] {
					queued[caller] = true
					work = append(work, caller)
				}
			}
		}
	}
	return sums
}

// Origins: 0 is unknown, then one per parameter, then one per allocation.
const originUnknown = 0

type origins struct {
	params  map[int]int // parameter index → origin
	allocs  map[int]int // allocation result vreg → origin
	count   int
	unknown bitset
	sets    map[int]bitset // vreg → possible origins
	offset  map[int]offsetOf
}

// offsetOf is an address known as one origin plus a constant byte offset.
type offsetOf struct {
	origin int
	bytes  int64
}

func (o *origins) param(p int) int { return o.params[p] }

// of returns a read-only set of origins; constants and unknown registers
// may point anywhere when used as addresses.
func (o *origins) of(v Value) bitset {
	if v.Kind == VReg {
		if s, ok := o.sets[v.ID]; ok {
			return s
		}
	}
	return o.unknown
}

// originsOf computes the origin sets of every register of fn to a
// fixpoint (phis may be cyclic).
func originsOf(fn *Function, sums map[string]*modRef) *origins {
	o := &origins{params: map[int]int{}, allocs: map[int]int{}, count: 1}
	defs := 0
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if inst.Dst.Kind == VReg {
				defs++
			}
			switch {
			case inst.Op == OpLoadParam && inst.Dst.Kind == VReg:
				if _, ok := o.params[int(inst.B.Imm)]; !ok {
					o.params[int(inst.B.Imm)] = o.count
					o.count++
				}
			case inst.Op == OpAlloc && inst.Dst.Kind == VReg:
				o.allocs[inst.Dst.ID] = o.count
				o.count++
			}
		}
	}
	o.sets = make(map[int]bitset, defs)
	words := (o.count + 63) >> 6
	rows := make(bitset, (defs+1)*words)
	o.unknown, rows = rows[:words:words], rows[words:]
	o.unknown.set(originUnknown)
	get := func(id int) bitset {
		s, ok := o.sets[id]
		if !ok {
			if len(rows) >= words {
				s, rows = rows[:words:words], rows[words:]
			} else {
				s = newBitset(o.count)
			}
			o.sets[id] = s
		}
		return s
	}
	from := func(v Value) bitset {
		if v.Kind == VReg {
			return get(v.ID)
		}
		if v.Kind == Immediate {
			return nil // a constant contributes no origin
		}
		return o.unknown
	}
	for changed := true; changed; {
		changed = false
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				if inst.Dst.Kind != VReg {
					continue
				}
				dst := get(inst.Dst.ID)
				add := func(s bitset) { changed = dst.unionWith(s) || changed }
				addOne := func(i int) {
					if !dst.has(i) {
						dst.set(i)
						changed = true
					}
				}
				switch inst.Op {
				case OpLoadParam:
					addOne(o.params[int(inst.B.Imm)])
				case OpAlloc:
					addOne(o.allocs[inst.Dst.ID])
				case OpMov:
					add(from(inst.A))
				case OpAdd, OpSub:
					// Pointer arithmetic keeps the origin of its pointer
					// operand; an index operand adds nothing.
					add(from(inst.A))
					if inst.Op == OpAdd {
						add(from(inst.B))
					}
				case OpSelect:
					add(from(inst.C))
					add(from(inst.D))
				case OpPhi:
					for _, arg := range inst.Phi {
						add(from(arg.Value))
					}
				case OpCallIndirect:
					addOne(originUnknown)
					for _, arg := range inst.Args {
						add(from(arg))
					}
				case OpCall:
					// A call's result may be anything it can reach: its
					// captured arguments or unknown memory. An evacuation's
					// is a copy outside the region it ends (evacuate.go),
					// whose objects the call made or the region did not.
					addOne(originUnknown)
					if s := sums[inst.Target]; s != nil && !isRegionEvacuation(inst) {
						for j, arg := range inst.Args {
							if s.captures[j] {
								add(from(arg))
							}
						}
					}
				case OpAnd, OpOr, OpXor:
					// Tagging a pointer keeps its origins.
					add(from(inst.A))
					add(from(inst.B))
				default:
					// Loaded words, system call results and other
					// arithmetic: unknown when used as an address.
					addOne(originUnknown)
				}
			}
		}
	}
	return o
}

// computeOffsets resolves constant offsets for intra-object alias checks
// via O(I) cycle-guarded memoized DFS over non-phi SSA definitions.
func (o *origins) computeOffsets(fn *Function) {
	o.offset = make(map[int]offsetOf)
	defs := map[int]*Inst{}
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			if d := &fn.Blocks[bi].Insts[ii]; d.Dst.Kind == VReg {
				defs[d.Dst.ID] = d
			}
		}
	}
	type offMemo struct {
		off offsetOf
		ok  bool
	}
	memo := make(map[int]offMemo, len(defs))
	visiting := make(map[int]bool)
	var trace func(v Value) (offsetOf, bool)
	trace = func(v Value) (offsetOf, bool) {
		if v.Kind != VReg {
			return offsetOf{}, false
		}
		if m, ok := memo[v.ID]; ok {
			return m.off, m.ok
		}
		if visiting[v.ID] {
			return offsetOf{}, false
		}
		visiting[v.ID] = true
		d := defs[v.ID]
		var res offMemo
		switch {
		case d == nil:
		case d.Op == OpAlloc:
			res = offMemo{offsetOf{origin: o.allocs[v.ID]}, true}
		case d.Op == OpLoadParam:
			res = offMemo{offsetOf{origin: o.params[int(d.B.Imm)]}, true}
		case d.Op == OpMov:
			res.off, res.ok = trace(d.A)
		case (d.Op == OpAdd || d.Op == OpSub) && d.B.Kind == Immediate:
			if base, ok := trace(d.A); ok {
				if d.Op == OpAdd {
					base.bytes += int64(d.B.Imm)
				} else {
					base.bytes -= int64(d.B.Imm)
				}
				res = offMemo{base, true}
			}
		}
		delete(visiting, v.ID)
		memo[v.ID] = res
		return res.off, res.ok
	}
	for id := range o.sets {
		if off, ok := trace(Value{Kind: VReg, ID: id}); ok {
			o.offset[id] = off
		}
	}
}

// access is the memory an instruction reads or writes.
type access struct {
	origins  bitset
	external bool // origins intersect the shared set of escaped objects
	exact    bool // origin and byte range below are known
	origin   int
	lo, hi   int64
}

// memAnalysis answers alias queries within one function.
type memAnalysis struct {
	o        *origins
	external bitset // what parameters and unknown pointers may reach: themselves and escaped allocations
	sums     map[string]*modRef
}

func newMemAnalysis(fn *Function, sums map[string]*modRef) *memAnalysis {
	o := originsOf(fn, sums)
	o.computeOffsets(fn)
	a := &memAnalysis{o: o, sums: sums, external: newBitset(o.count)}
	a.external.set(originUnknown)
	for _, origin := range o.params {
		a.external.set(origin)
	}
	escape := func(v Value) { a.external.unionWith(o.of(v)) }
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			switch inst.Op {
			case OpStore, OpStoreByte:
				escape(inst.C)
			case OpVector:
				if inst.Target == "fill:" {
					escape(inst.C) // stored into every element
				}
			case OpCallIndirect:
				for _, arg := range inst.Args {
					escape(arg)
				}
			case OpCall:
				s := sums[inst.Target]
				for j, arg := range inst.Args {
					if s == nil || s.captures[j] {
						escape(arg)
					}
				}
			}
		}
		if b.Term.Kind == TermReturn {
			escape(b.Term.Value)
		}
	}
	return a
}

func (a *memAnalysis) accessOf(base, index Value, width int64) access {
	ac := a.wholeObject(base)
	if base.Kind != VReg || index.Kind != Immediate {
		return ac
	}
	off, ok := a.o.offset[base.ID]
	if !ok {
		return ac
	}
	scale := int64(8)
	if width == 1 {
		scale = 1
	}
	lo := off.bytes + int64(index.Imm)*scale
	ac.exact, ac.origin, ac.lo, ac.hi = true, off.origin, lo, lo+width
	return ac
}

// wholeObject is an access to every byte of the objects base may point at.
func (a *memAnalysis) wholeObject(base Value) access {
	o := a.o.of(base)
	return access{origins: o, external: intersects(o, a.external)}
}

func intersects(x, y bitset) bool {
	for i := range x {
		if x[i]&y[i] != 0 {
			return true
		}
	}
	return false
}

func (a *memAnalysis) mayAlias(x, y access) bool {
	// Widening either origin set only adds external origins. Two accesses
	// overlap after widening exactly when both touch the external set
	// or their original sets already intersected.
	if !(x.external && y.external) && !intersects(x.origins, y.origins) {
		return false
	}
	if x.exact && y.exact && x.origin == y.origin && x.origin != originUnknown {
		return x.lo < y.hi && y.lo < x.hi
	}
	return true
}

// clobbers reports whether a non-word-store definition may write ac.
func (a *memAnalysis) clobbers(inst *Inst, ac access) bool {
	switch inst.Op {
	case OpStoreByte:
		return a.mayAlias(a.accessOf(inst.A, inst.B, 1), ac)
	case OpVector:
		return vectorStores(inst) && a.mayAlias(a.wholeObject(inst.A), ac)
	case OpAtomic:
		return inst.Target != atomicGet && a.mayAlias(a.wholeObject(inst.Args[0]), ac)
	case OpSpawn, OpJoin:
		return true
	case OpSys:
		for _, buf := range sysWrites(inst) {
			if a.mayAlias(a.wholeObject(buf), ac) {
				return true
			}
		}
		return false
	case OpCall:
		s := a.sums[inst.Target]
		if s == nil {
			return true
		}
		if s.modIndirect && ac.external {
			return true
		}
		for j, arg := range inst.Args {
			if s.modParams[j] && a.mayAlias(a.wholeObject(arg), ac) {
				return true
			}
		}
		return false
	case OpCallIndirect:
		allocates, anything := indirectWrites(inst)
		if anything {
			return true
		}
		for _, arg := range inst.Args {
			if allocates && a.mayAlias(a.wholeObject(arg), ac) {
				return true
			}
		}
		return false
	case OpHeapReset, OpFence, OpRegionExit, OpFreeTop, OpMMIORead, OpMMIOWrite:
		// A device access may start or complete a device's DMA into
		// memory: it orders every memory access.
		return true
	}
	return false
}

// isMemoryDef reports whether inst may write memory.
func isMemoryDef(inst *Inst, sums map[string]*modRef) bool {
	switch inst.Op {
	case OpStore, OpStoreByte, OpHeapReset, OpFence, OpRegionExit, OpFreeTop, OpMMIORead, OpMMIOWrite:
		return true
	case OpVector:
		return vectorStores(inst)
	case OpAtomic:
		return inst.Target != atomicGet
	case OpSpawn, OpJoin:
		return true
	case OpSys:
		return len(sysWrites(inst)) > 0
	case OpCall:
		s := sums[inst.Target]
		return s == nil || s.writes()
	case OpCallIndirect:
		allocates, anything := indirectWrites(inst)
		return allocates || anything
	}
	return false
}

// Memory SSA states: the function's entry state, one per definition, one
// per phi.
type memState struct {
	def       *Inst // definition, nil for entry and phis
	prev      int   // state before the definition
	phi       []int // incoming states in predecessor order (phis only)
	block     int
	wordStore int // one-based index of the cached access for a word store
}

type memLoad struct {
	next  int // one-based index of the next load at the same state and location
	value Value
	block int
	pos   int
}

type memKey struct {
	base, index Value
	exact       offsetOf
}

// wordLocation uses an origin and byte offset when known, otherwise the
// original operands. Exact origins are always nonzero.
func wordLocation(base, index Value, a access) memKey {
	if a.exact {
		return memKey{exact: offsetOf{origin: a.origin, bytes: a.lo}}
	}
	return memKey{base: base, index: index}
}

type memLookup struct {
	key   memKey
	state int
}

type memHistory struct {
	first, last int // one-based indices in traversal order
}

const memWalkBudget = 1 << 20

func optimizeMemory(fn *Function, sums map[string]*modRef, rep *Report) bool {
	loadCount, storeCount := 0, 0
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			switch b.Insts[ii].Op {
			case OpLoad:
				loadCount++
			case OpStore:
				storeCount++
			}
		}
	}
	if loadCount == 0 {
		return false
	}
	c := dominatorCFG(fn)
	a := newMemAnalysis(fn, sums)
	n := len(fn.Blocks)
	// Phi placement at the iterated dominance frontier of definitions.
	df := make([][]int, n)
	for b := range fn.Blocks {
		if !c.reachable(b) || len(c.pred[b]) < 2 {
			continue
		}
		for _, p := range c.pred[b] {
			if !c.reachable(p) {
				continue
			}
			for r := p; r != c.idom[b]; r = c.idom[r] {
				df[r] = append(df[r], b)
				if r == c.idom[r] {
					break
				}
			}
		}
	}
	hasPhi := make([]bool, n)
	var work []int
	for b := range fn.Blocks {
		if !c.reachable(b) {
			continue
		}
		for ii := range fn.Blocks[b].Insts {
			if isMemoryDef(&fn.Blocks[b].Insts[ii], sums) {
				work = append(work, b)
				break
			}
		}
	}
	for len(work) > 0 {
		b := work[len(work)-1]
		work = work[:len(work)-1]
		for _, f := range df[b] {
			if !hasPhi[f] {
				hasPhi[f] = true
				work = append(work, f)
			}
		}
	}
	states := []memState{{prev: -1, block: c.rpo[0]}}
	phiOf := make([]int, n)
	for b := range phiOf {
		phiOf[b] = -1
		if hasPhi[b] {
			phiOf[b] = len(states)
			states = append(states, memState{prev: -1, block: b, phi: make([]int, len(c.pred[b]))})
		}
	}
	// Renaming: the state each load reads, and each block's exit state.
	exit := make([]int, n)
	// Both walks visit the same loads in dominator-tree order.
	loadStates := make([]int, 0, loadCount)
	stores := make([]access, 0, storeCount)
	var rename func(b, in int)
	rename = func(b, in int) {
		cur := in
		if phiOf[b] >= 0 {
			cur = phiOf[b]
		}
		for ii := range fn.Blocks[b].Insts {
			inst := &fn.Blocks[b].Insts[ii]
			if inst.Op == OpLoad {
				loadStates = append(loadStates, cur)
			}
			if isMemoryDef(inst, sums) {
				st := memState{def: inst, prev: cur, block: b}
				if inst.Op == OpStore {
					stores = append(stores, a.accessOf(inst.A, inst.B, 8))
					st.wordStore = len(stores)
				}
				states = append(states, st)
				cur = len(states) - 1
			}
		}
		exit[b] = cur
		for _, child := range c.children[b] {
			rename(child, cur)
		}
	}
	rename(c.rpo[0], 0)
	for b := range fn.Blocks {
		if phiOf[b] < 0 {
			continue
		}
		for k, p := range c.pred[b] {
			if c.reachable(p) {
				states[phiOf[b]].phi[k] = exit[p]
			} else {
				states[phiOf[b]].phi[k] = -1
			}
		}
	}
	defBlock := map[int]int{}
	for b := range fn.Blocks {
		for _, inst := range fn.Blocks[b].Insts {
			if inst.Dst.Kind == VReg {
				defBlock[inst.Dst.ID] = b
			}
		}
	}
	available := func(v Value, at int) bool {
		if v.Kind != VReg {
			return true
		}
		d, ok := defBlock[v.ID]
		return ok && c.dominates(d, at)
	}
	// Index each history by state and location, preserving the first
	// dominating load even when several branches read that location.
	seen := make(map[memLookup]memHistory, len(loadStates))
	loads := make([]memLoad, 0, len(loadStates))
	dominatesPos := func(b1, p1, b2, p2 int) bool {
		if b1 == b2 {
			return p1 < p2
		}
		return c.dominates(b1, b2)
	}
	type walkResult struct {
		val Value
		ok  bool
	}
	var walk func(s int, key memKey, ac access, b, pos int, budget *int, visiting map[int]bool, memo map[int]walkResult) (Value, bool)
	walk = func(s int, key memKey, ac access, b, pos int, budget *int, visiting map[int]bool, memo map[int]walkResult) (Value, bool) {
		for s >= 0 {
			if *budget <= 0 {
				return Value{}, false
			}
			*budget--
			for i := seen[memLookup{key, s}].first; i != 0; {
				l := &loads[i-1]
				if dominatesPos(l.block, l.pos, b, pos) {
					return l.value, true
				}
				i = l.next
			}
			st := &states[s]
			switch {
			case st.def != nil:
				if st.wordStore != 0 {
					store := stores[st.wordStore-1]
					if key == wordLocation(st.def.A, st.def.B, store) {
						return st.def.C, true
					}
					if a.mayAlias(store, ac) {
						return Value{}, false
					}
				} else if a.clobbers(st.def, ac) {
					return Value{}, false
				}
				s = st.prev
			case st.phi != nil:
				if m, ok := memo[s]; ok {
					return m.val, m.ok
				}
				if visiting[s] {
					return Value{}, false
				}
				visiting[s] = true
				var common Value
				valid := true
				for k, in := range st.phi {
					if in < 0 {
						continue
					}
					p := c.pred[st.block][k]
					v, ok := walk(in, key, ac, p, len(fn.Blocks[p].Insts), budget, visiting, memo)
					if !ok || (common.Kind != NoValue && v != common) {
						valid = false
						break
					}
					common = v
				}
				delete(visiting, s)
				res := walkResult{}
				if valid && common.Kind != NoValue && available(common, st.block) {
					res = walkResult{common, true}
				}
				if *budget > 0 {
					memo[s] = res
				}
				return res.val, res.ok
			default:
				return Value{}, false // function entry
			}
		}
		return Value{}, false
	}
	changed := false
	var visit func(b int)
	visit = func(b int) {
		for ii := range fn.Blocks[b].Insts {
			inst := &fn.Blocks[b].Insts[ii]
			if inst.Op != OpLoad {
				continue
			}
			s := loadStates[len(loads)]
			ac := a.accessOf(inst.A, inst.B, 8)
			key := wordLocation(inst.A, inst.B, ac)
			budget := memWalkBudget
			if v, ok := walk(s, key, ac, b, ii, &budget, map[int]bool{}, map[int]walkResult{}); ok && v != inst.Dst {
				*inst = Inst{Op: OpMov, Dst: inst.Dst, A: v}
				rep.LoadsEliminated++
				changed = true
			} else if budget <= 0 {
				rep.MemWalkBudgetHits++
			}
			lookup := memLookup{key, s}
			history := seen[lookup]
			loads = append(loads, memLoad{value: inst.Dst, block: b, pos: ii})
			next := len(loads)
			if history.first == 0 {
				history.first = next
			} else {
				loads[history.last-1].next = next
			}
			history.last = next
			seen[lookup] = history
		}
		for _, child := range c.children[b] {
			visit(child)
		}
	}
	visit(c.rpo[0])
	return changed
}
