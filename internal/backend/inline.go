package backend

import "strconv"

// Inlining runs bottom-up over the call graph's strongly connected
// components (Tarjan, O(V+E)), so every callee is already optimized when its
// callers consider it. Which calls to inline is decided once for the whole
// call graph by planInlining (inline_plan.go); a call is inlined when it is
// legal and planned, and the caller's growth stays under the cap.

const inlineCallerCap = 6000

// callGraphSCCs returns the strongly connected components of the call graph
// in reverse topological order: callees before callers.
func callGraphSCCs(m *Module) [][]int {
	index := make(map[string]int, len(m.Functions))
	for i := range m.Functions {
		index[m.Functions[i].Name] = i
	}
	n := len(m.Functions)
	edges := make([][]int, n)
	for i := range m.Functions {
		seen := map[int]bool{}
		for _, b := range m.Functions[i].Blocks {
			for _, inst := range b.Insts {
				if inst.Op != OpCall && inst.Op != OpSpawn {
					continue
				}
				if j, ok := index[inst.Target]; ok && !seen[j] {
					seen[j] = true
					edges[i] = append(edges[i], j)
				}
			}
		}
	}
	idx := make([]int, n)
	low := make([]int, n)
	onStack := make([]bool, n)
	for i := range idx {
		idx[i] = -1
	}
	var stack []int
	var out [][]int
	counter := 0
	var strong func(v int)
	strong = func(v int) {
		idx[v], low[v] = counter, counter
		counter++
		stack = append(stack, v)
		onStack[v] = true
		for _, w := range edges[v] {
			if idx[w] < 0 {
				strong(w)
				low[v] = min(low[v], low[w])
			} else if onStack[w] {
				low[v] = min(low[v], idx[w])
			}
		}
		if low[v] == idx[v] {
			var scc []int
			for {
				w := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				onStack[w] = false
				scc = append(scc, w)
				if w == v {
					break
				}
			}
			out = append(out, scc)
		}
	}
	for v := range n {
		if idx[v] < 0 {
			strong(v)
		}
	}
	return out
}

// callsItself reports remaining self recursion (tail recursion has usually
// been turned into a loop by the time a caller considers the function).
func callsItself(fn *Function) bool {
	for _, b := range fn.Blocks {
		for _, inst := range b.Insts {
			if inst.Op == OpCall && inst.Target == fn.Name {
				return true
			}
		}
	}
	return false
}

func functionSize(fn *Function) int {
	n := 0
	for i := range fn.Blocks {
		n += len(fn.Blocks[i].Insts) + 1
	}
	return n
}

type inliner struct {
	m         *Module
	byName    map[string]int
	sccOf     map[string]int
	recursive map[string]bool
	sccs      [][]int
	// plan holds the latest decision of every edge planned so far; done
	// lists the callers already processed, whose remaining calls stay.
	plan map[[2]string]bool
	done map[string]bool
	// inlined lists, per caller, the callees whose code it received: a
	// call it gained from callee g follows the plan's g→target decision.
	inlined map[string]map[string]bool
	serial  int
	// positions are the source positions of the values of every function
	// (debug.go): the inliner gives an inlined body's values theirs.
	positions positionMap
}

func newInliner(m *Module, sccs [][]int, positions positionMap) *inliner {
	in := &inliner{
		m:         m,
		positions: positions,
		byName:    functionIndex(m),
		sccOf:     make(map[string]int, len(m.Functions)),
		recursive: make(map[string]bool),
		sccs:      sccs,
		plan:      map[[2]string]bool{},
		done:      map[string]bool{},
		inlined:   map[string]map[string]bool{},
	}
	for s, scc := range sccs {
		for _, f := range scc {
			in.sccOf[m.Functions[f].Name] = s
			// Mutual recursion; self recursion is checked by legalInline.
			in.recursive[m.Functions[f].Name] = len(scc) > 1
		}
	}
	return in
}

// planned reports whether the plan inlines callee into caller: by the
// edge's own decision, or for a call caller gained by inlining g, by g's.
func (in *inliner) planned(caller, callee string) bool {
	if d, ok := in.plan[[2]string{caller, callee}]; ok {
		return d
	}
	for g := range in.inlined[caller] {
		if in.plan[[2]string{g, callee}] {
			return true
		}
	}
	return false
}

func (in *inliner) shouldInline(caller, callee *Function) bool {
	if in.recursive[callee.Name] || in.sccOf[callee.Name] == in.sccOf[caller.Name] ||
		!legalInline(in.m, caller, callee) || callsItself(callee) || !in.planned(caller.Name, callee.Name) {
		return false
	}
	return functionSize(caller)+functionSize(callee) <= inlineCallerCap
}

// replan plans the whole call graph again before processing caller: the
// callees were optimized since the last plan, so their current sizes
// replace the earlier ones, and the edges of processed callers stay kept.
// The previous plan seeds the search's incumbent.
func (in *inliner) replan(caller string, rep *Report) {
	plan, exact, nodes := planInliningWithStats(in.m, in.sccs, in.done, in.plan)
	if exact {
		rep.InlinePlansExact++
	} else {
		rep.InlineBudgetHits++
	}
	rep.InlineSearchEvals += nodes
	for e, d := range plan {
		if !in.done[e[0]] {
			in.plan[e] = d
		}
	}
	in.done[caller] = true
}

// inlineInto inlines every planned call in caller and reports how many. A
// caller without a call it could inline consults no plan, so the whole
// call graph is planned again only before a caller that can inline.
func (in *inliner) inlineInto(callerIdx int, rep *Report) int {
	caller := &in.m.Functions[callerIdx]
	if !in.canInline(caller) {
		in.done[caller.Name] = true
		return 0
	}
	in.replan(caller.Name, rep)
	count := 0
	for {
		caller := &in.m.Functions[callerIdx]
		bi, ii := -1, -1
		for b := range caller.Blocks {
			blk := &caller.Blocks[b]
			for i := range blk.Insts {
				inst := &blk.Insts[i]
				if inst.Op != OpCall {
					continue
				}
				ci, ok := in.byName[inst.Target]
				if !ok || !in.shouldInline(caller, &in.m.Functions[ci]) {
					continue
				}
				bi, ii = b, i
				break
			}
			if bi >= 0 {
				break
			}
		}
		if bi < 0 {
			return count
		}
		calleeIdx := in.byName[caller.Blocks[bi].Insts[ii].Target]
		callee := in.m.Functions[calleeIdx]
		if in.inlined[caller.Name] == nil {
			in.inlined[caller.Name] = map[string]bool{}
		}
		in.inlined[caller.Name][callee.Name] = true
		for g := range in.inlined[callee.Name] {
			in.inlined[caller.Name][g] = true
		}
		in.splice(caller, bi, ii, &callee)
		rep.FunctionsInlined++
		count++
	}
}

// canInline reports whether caller calls some function it may inline
// (shouldInline without the plan and the size cap).
func (in *inliner) canInline(caller *Function) bool {
	for b := range caller.Blocks {
		for i := range caller.Blocks[b].Insts {
			inst := &caller.Blocks[b].Insts[i]
			if inst.Op != OpCall {
				continue
			}
			ci, ok := in.byName[inst.Target]
			if !ok {
				continue
			}
			callee := &in.m.Functions[ci]
			if !in.recursive[callee.Name] && in.sccOf[callee.Name] != in.sccOf[caller.Name] &&
				legalInline(in.m, caller, callee) && !callsItself(callee) {
				return true
			}
		}
	}
	return false
}

// splice replaces the call at caller.Blocks[bi].Insts[ii] by a copy of
// callee's body. The block is split after the call; callee returns become
// jumps to the continuation, whose phi collects the returned values.
func (in *inliner) splice(caller *Function, bi, ii int, callee *Function) {
	in.serial++
	prefix := callee.Name + ".inl" + strconv.Itoa(in.serial) + "."
	used := labelSet(caller)
	site := &caller.Blocks[bi]
	call := site.Insts[ii]
	contLabel := uniqueLabel(caller, used, site.Label+".cont")
	cont := Block{
		Label: contLabel,
		Insts: append([]Inst(nil), site.Insts[ii+1:]...),
		Term:  site.Term,
		Cold:  site.Cold,
	}
	for _, s := range successorLabels(&site.Term) {
		for b := range caller.Blocks {
			if caller.Blocks[b].Label == s {
				renamePhiPred(&caller.Blocks[b], site.Label, contLabel)
			}
		}
	}

	offset := maxVReg(caller) + 1
	if caller.witness != nil {
		offset = max(offset, caller.witness.top+1)
		caller.witness.top = offset + maxVReg(callee)
	}
	args := call.Args
	paramValue := make(map[int]Value)
	labels := make(map[string]string, len(callee.Blocks))
	for _, b := range callee.Blocks {
		labels[b.Label] = uniqueLabel(caller, used, prefix+b.Label)
	}
	mapValue := func(v Value) Value {
		if v.Kind != VReg {
			return v
		}
		if p, ok := paramValue[v.ID]; ok {
			return p
		}
		return regValue(v.ID + offset)
	}
	for _, inst := range callee.Blocks[0].Insts {
		if inst.Op != OpLoadParam {
			break
		}
		idx := int(inst.B.Imm)
		arg := immediate(0)
		if idx < len(args) {
			arg = args[idx]
		}
		paramValue[inst.Dst.ID] = arg
	}
	if caller.witness != nil {
		// The witness: the call expanded under these names (spliceCall
		// copies the parameters into their registers, which hold the
		// arguments this splice substitutes).
		s := inlineSite{block: site.Label, callee: callee.Name, base: offset, cont: contLabel}
		for _, in := range site.Insts[:ii] {
			if in.Op == OpCall {
				s.ordinal++
			}
		}
		for _, b := range callee.Blocks {
			s.labels = append(s.labels, labels[b.Label])
		}
		caller.witnessSite(s)
		params := substitution{}
		for p, arg := range paramValue {
			params[p+offset] = arg
		}
		caller.witnessSubst(params)
	}
	var returns []PhiArg
	clones := make([]Block, 0, len(callee.Blocks))
	for bi2, b := range callee.Blocks {
		nb := Block{Label: labels[b.Label], Cold: b.Cold || site.Cold}
		for _, inst := range b.Insts {
			if bi2 == 0 && inst.Op == OpLoadParam {
				continue
			}
			inst.Dst = mapValue(inst.Dst)
			inst.A, inst.B, inst.C, inst.D = mapValue(inst.A), mapValue(inst.B), mapValue(inst.C), mapValue(inst.D)
			if inst.Args != nil {
				args := make([]Value, len(inst.Args))
				for k, v := range inst.Args {
					args[k] = mapValue(v)
				}
				inst.Args = args
			}
			if inst.Phi != nil {
				phi := make([]PhiArg, len(inst.Phi))
				for k, arg := range inst.Phi {
					phi[k] = PhiArg{Pred: labels[arg.Pred], Value: mapValue(arg.Value)}
				}
				inst.Phi = phi
			}
			nb.Insts = append(nb.Insts, inst)
		}
		t := b.Term
		t.A, t.B, t.Value = mapValue(t.A), mapValue(t.B), mapValue(t.Value)
		if t.Then != "" {
			t.Then = labels[t.Then]
		}
		if t.Else != "" {
			t.Else = labels[t.Else]
		}
		if t.Kind == TermReturn {
			returns = append(returns, PhiArg{Pred: nb.Label, Value: t.Value})
			t = Term{Kind: TermBranch, Then: contLabel}
		}
		nb.Term = t
		clones = append(clones, nb)
	}
	var result, joined Value
	if len(returns) > 0 {
		result = returns[0].Value
		if len(returns) > 1 {
			result = regValue(offset + maxVReg(callee) + 1)
			joined = result
			cont.Insts = append([]Inst{{Op: OpPhi, Dst: result, Phi: returns}}, cont.Insts...)
		}
	}
	in.inlineDebug(caller, callee, bi, ii, clones, joined, mapValue)
	site.Insts = site.Insts[:ii]
	site.Term = Term{Kind: TermBranch, Then: clones[0].Label}
	blocks := make([]Block, 0, len(caller.Blocks)+len(clones)+1)
	blocks = append(blocks, caller.Blocks[:bi+1]...)
	blocks = append(blocks, clones...)
	blocks = append(blocks, cont)
	blocks = append(blocks, caller.Blocks[bi+1:]...)
	caller.Blocks = blocks
	if call.Dst.Kind == VReg && result.Kind != NoValue {
		substitution{call.Dst.ID: result}.apply(caller)
	}
	checkBindings(caller)
}

// inlineDebug records, for the call caller.Blocks[bi].Insts[ii] being
// replaced by clones of callee's blocks, the inlined call (when callee
// compiles a source declaration) with the values bound to its
// parameters, callee's own inlined calls under it, and the positions of
// the values the clones define. mapValue maps callee's values to the
// caller's; joined is the phi joining several returns, if any.
func (in *inliner) inlineDebug(caller, callee *Function, bi, ii int, clones []Block, joined Value, mapValue func(Value) Value) {
	site := in.positions.callSite(caller, bi, ii)
	scope := site.scope
	if callee.src.name != "" {
		args := caller.Blocks[bi].Insts[ii].Args
		params := make([]binding, len(callee.src.params))
		for i := range params {
			if i < len(args) {
				params[i].v = args[i]
			}
		}
		caller.inlines = append(caller.inlines, inlineScope{parent: site.scope, src: callee.src, call: site.pos, params: params})
		scope = int32(len(caller.inlines))
	}
	base := int32(len(caller.inlines))
	remap := func(s int32) int32 {
		if s == 0 {
			return scope
		}
		return base + s
	}
	for _, sc := range callee.inlines {
		params := make([]binding, len(sc.params))
		for i, b := range sc.params {
			params[i].v = mapValue(b.v)
		}
		caller.inlines = append(caller.inlines, inlineScope{parent: remap(sc.parent), src: sc.src, call: sc.call, params: params})
	}
	from := in.positions[callee.Name]
	to := in.positions[caller.Name]
	if to == nil {
		to = map[int]srcPos{}
		in.positions[caller.Name] = to
	}
	// New register numbers may have positions of values the caller's
	// optimization deleted: only the callee's positions hold for them.
	for _, b := range clones {
		for _, inst := range b.Insts {
			if inst.Dst.Kind == VReg {
				delete(to, inst.Dst.ID)
			}
		}
	}
	if joined.Kind == VReg {
		delete(to, joined.ID)
	}
	for _, b := range callee.Blocks {
		for _, inst := range b.Insts {
			if inst.Op == OpLoadParam || inst.Dst.Kind != VReg {
				continue
			}
			if at, ok := from[inst.Dst.ID]; ok {
				to[mapValue(inst.Dst).ID] = srcPos{at.pos, remap(at.scope)}
			}
		}
	}
}

// removeUnusedFunctions drops functions neither the entry nor an exported
// function (separate.go) can reach.
func removeUnusedFunctions(m *Module, rep *Report) {
	index := make(map[string]int, len(m.Functions))
	for i := range m.Functions {
		index[m.Functions[i].Name] = i
	}
	live := map[string]bool{m.Entry: true}
	work := []string{m.Entry}
	for _, name := range m.Exports {
		live[name] = true
		work = append(work, name)
	}
	for len(work) > 0 {
		name := work[len(work)-1]
		work = work[:len(work)-1]
		i, ok := index[name]
		if !ok {
			continue
		}
		for _, b := range m.Functions[i].Blocks {
			for _, inst := range b.Insts {
				if (inst.Op == OpCall || inst.Op == OpSpawn || inst.Op == OpFuncAddr) && !live[inst.Target] {
					live[inst.Target] = true
					work = append(work, inst.Target)
				}
			}
		}
	}
	var costs map[string]costBound
	for i := range m.Functions {
		if !live[m.Functions[i].Name] && m.Functions[i].src.name != "" {
			if costs == nil {
				costs = gradeCosts(m)
				if rep.removedCosts == nil {
					rep.removedCosts = map[string]costBound{}
				}
			}
			name := gradeName(m, &m.Functions[i])
			rep.removedCosts[name] = costs[name]
		}
	}
	kept := m.Functions[:0]
	for _, fn := range m.Functions {
		if live[fn.Name] {
			kept = append(kept, fn)
		} else {
			rep.DeadCodeRemoved++
		}
	}
	m.Functions = kept
}
