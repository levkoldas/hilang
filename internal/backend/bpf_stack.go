package backend

import (
	"bytes"
	"fmt"
	"slices"
	"sync"

	"hilang/internal/hash"
)

// eBPF stack frames for arrays and boxed values (choices.md C19).
//
// The eBPF verifier admits no allocator: a program's memory is its
// 512-byte stack and its maps. After optimization, which has already
// dissolved the blocks SROA (sroa.go) could, placeBPFModule moves every
// allocation that nothing but its own activation and its callees can
// observe into the function's activation frame:
//
//   - Webs. An allocation of a constant number of words w ≤ 64, or a
//     parameter, and the registers holding an address into its block —
//     copies, constant word offsets (adding or subtracting a multiple of
//     8), phis whose arguments are all members at one offset, and the
//     results of calls that return an address their argument holds — form
//     a web; each member addresses word delta of the block (of a
//     parameter's: relative to the parameter).
//   - Escape. A web escapes when one of its members is used other than as
//     the base of a word load or store (at a constant index inside the
//     block, or at a variable one), released (freetop), prefetched or
//     passed to a parameter of a function of the module that accepts a
//     block: stored as a value, used as an index, passed to any other
//     call, returned (but by a function returning one of its parameters'
//     webs at one offset on every path), compared, offset by a run-time
//     amount, or merged by a phi with a value of no block, of another
//     block or at another offset. Functions are analyzed callees first: a
//     parameter accepts a block when its web does not escape, and a call
//     into a cycle of calls (which the eBPF verifier rejects anyway)
//     accepts none.
//   - Lifetime. A frame block is the same memory for every execution of
//     its allocation, so an allocation in a loop is placed only when every
//     member, and every use of one, lies in the innermost loop containing
//     it, and no member is a phi of that loop's header. Within an
//     iteration the allocation runs at most once and every member is
//     recomputed from it before its uses (a member's definition dominates
//     them), so a use always reaches the block of the latest execution and
//     no block outlives its iteration. A callee cannot keep an address its
//     parameter receives (the web would escape), so a block passed to a
//     call lives through the call only. Irreducible control flow, whose
//     cycles are no natural loops, places nothing.
//   - Contracts. Callers first, the calls of each function are grouped by
//     the block each used parameter receives — the address of word d of
//     a w-word block, or none. The function serves its first group; each
//     other group calls a clone of it (named by bpfCloneName), placed as
//     a function of its own. A used parameter receiving no block leaves
//     the module on the heap.
//
// The unescaped allocations are laid out from the frame pointer down, in
// their order in the function, while they fit in the 512 bytes; each
// becomes the zeroing of its words, so the verifier, which rejects a read
// of an uninitialized stack slot and a variable-offset access whose range
// holds one, sees every word written, and each access through a member a
// frame access (OpFrameLoad, OpFrameStore): a constant index addresses its
// word as the one word of a one-word block (index 0 at the word's own
// offset, the form the machine code lifts back), a variable index the
// whole block, which traps (exit 70) outside it. An access through a
// parameter's web addresses the parameter: at a constant index a load or
// store of the word (the verifier knows the address exactly on each
// call), at a variable one a block access (OpBlockLoad, OpBlockStore) of
// the whole w-word block, which starts 8·d bytes below the parameter. A
// member passed to a call is its address: OpFrameAddr in the frame, the
// parameter plus its offset otherwise. MIR accesses stay inside their
// blocks (the value-graph prover's distinct-blocks rule rests on the
// same fact: the CORE checks or proves every index), so the trap changes
// no execution of the program; it is the bound the verifier needs before
// a variable-offset stack access. Zeroing a fresh block changes no
// execution either: MIR reads no word before writing it. The copies,
// offsets and phis of placed addresses, their releases and prefetches
// are deleted; a function returning its parameter's address returns 0
// (the verifier rejects a returned stack pointer), and its callers, which
// know the address, discard the result.
//
// relBPFStack proves the rewrite: its checker replays placeBPFModule on
// the module's before texts and finds the after text among the results
// of the before function: its own placement and its clones'.
const relBPFStack = "bpf-stack"

// bpfFrameWords is the most words a frame holds.
const bpfFrameWords = bpfCombinedStack / 8

// bpfMember is a register holding the address of word delta of the block
// of web root (an allocation's or a parameter's register); root −1 marks
// a register that may hold the addresses of several blocks or offsets.
type bpfMember struct {
	root  int
	delta int64
}

// bpfStay is a web left on the heap and why.
type bpfStay struct {
	capability Capability
	fn, why    string
}

// bpfContract is the block a parameter receives from every caller: the
// address of word d of a block of words words.
type bpfContract struct {
	d     int64
	words uint64
}

// bpfSummary is what callers see of a function: whether each parameter
// accepts the address of a block (its web does not escape) and needs one
// (its web addresses memory, directly or through the parameters it is
// passed to), and, when ret is set, that the function returns the
// address its parameter retParam receives plus retDelta words.
type bpfSummary struct {
	accepts, needs []bool
	ret            bool
	retParam       int
	retDelta       int64
}

// bpfPass is a member of web root at word delta passed as argument arg of
// the call to callee at instruction i of block b, which accepts it.
type bpfPass struct {
	root   int
	delta  int64
	callee string
	arg    int
	b, i   int
}

// bpfArrival is what one call passes to a parameter: the address of word
// contract.d of a contract.words-word block when ok, else a value of no
// block (and the zero contract).
type bpfArrival struct {
	contract bpfContract
	ok       bool
}

// bpfSite is a call of a module function at instruction i of block b of
// caller, with what it passes to each of the callee's parameters.
type bpfSite struct {
	caller *bpfFramePlan
	b, i   int
	args   []bpfArrival
}

// bpfFramePlan is the placement of one function's webs.
type bpfFramePlan struct {
	fn      *Function
	members map[int]bpfMember
	words   map[int]uint64 // constant-size allocations
	params  map[int]int    // parameter roots → the parameter each reads
	placed  map[int]uint64 // placed allocation → bytes below the frame pointer of its first word
	stays   map[int]bpfStay
	order   []int // allocations in function order
	// used are the parameter roots whose webs address memory, are
	// released or are passed to parameters that need a block, live those
	// whose webs are besides passed on or returned; consts the constant
	// words their accesses name, relative to the parameter.
	used, live map[int]bool
	consts     map[int][]int64
	passes     []bpfPass
	// calls are the calls of module functions analyzed before this one
	// (callee and site); an argument no pass names passes no block.
	calls     []bpfPass
	contracts map[int]bpfContract // parameter roots → the block they receive
	summary   bpfSummary
	retRoot   int               // the parameter root whose address the function returns, or −1
	retarget  map[[2]int]string // calls (block, instruction) → the clone of their callee they call
}

// stay records why web root escapes, as what its function does (after
// its name); the first reason wins.
func (p *bpfFramePlan) stay(root int, c Capability, why string) {
	if _, ok := p.stays[root]; !ok && root >= 0 {
		p.stays[root] = bpfStay{capability: c, fn: p.fn.Name, why: why}
	}
}

// stayAlloc records why allocation root stays on the heap: what it
// allocates.
func (p *bpfFramePlan) stayAlloc(root int, c Capability, what string) {
	p.stay(root, c, "allocates "+what+", which can live neither on its stack nor in a map")
}

// member is v's web membership: ok when v is a register of some web.
func (p *bpfFramePlan) member(v Value) (bpfMember, bool) {
	if v.Kind != VReg {
		return bpfMember{}, false
	}
	m, ok := p.members[v.ID]
	return m, ok
}

// virtual is v's membership of a web the rewrite dissolves: a placed
// allocation's or a parameter's that receives a block.
func (p *bpfFramePlan) virtual(v Value) (bpfMember, bool) {
	m, ok := p.member(v)
	if !ok || m.root < 0 {
		return m, false
	}
	if _, ok := p.placed[m.root]; ok {
		return m, true
	}
	_, ok = p.contracts[m.root]
	return m, ok
}

// planBPFFrames finds fn's webs, their escapes and uses, given the
// summaries of the callees analyzed so far, and lays out its placeable
// allocations.
func planBPFFrames(fn *Function, sums map[string]*bpfSummary) *bpfFramePlan {
	p := &bpfFramePlan{fn: fn, members: map[int]bpfMember{}, words: map[int]uint64{}, params: map[int]int{},
		placed: map[int]uint64{}, stays: map[int]bpfStay{}, used: map[int]bool{}, live: map[int]bool{}, consts: map[int][]int64{},
		contracts: map[int]bpfContract{}, retRoot: -1,
		summary: bpfSummary{accepts: make([]bool, len(fn.Params)), needs: make([]bool, len(fn.Params))}}
	type site struct{ b, i int }
	def := map[int]site{}
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			inst := &fn.Blocks[bi].Insts[ii]
			if inst.Dst.Kind != VReg {
				continue
			}
			def[inst.Dst.ID] = site{bi, ii}
			id := inst.Dst.ID
			switch inst.Op {
			case OpLoadParam:
				if inst.B.Imm < uint64(len(fn.Params)) {
					p.params[id] = int(inst.B.Imm)
					p.members[id] = bpfMember{root: id}
				}
			case OpAlloc:
				p.order = append(p.order, id)
				switch {
				case inst.A.Kind != Immediate:
					p.stayAlloc(id, CapHeap, "an array whose length is known only at run time")
				case inst.A.Imm > bpfFrameWords:
					p.stayAlloc(id, CapLargeFrames, fmt.Sprintf("a block of %d words, more than the %d bytes of the eBPF stack", inst.A.Imm, bpfCombinedStack))
				default:
					p.words[id] = inst.A.Imm
					p.members[id] = bpfMember{root: id}
				}
			}
		}
	}
	defer p.summarize()
	if len(p.members) == 0 {
		return p
	}
	escape := func(root int, why string) {
		if k, param := p.params[root]; param {
			p.stay(root, CapHeap, fmt.Sprintf("addresses memory through its parameter %d, an address that %s, which no eBPF frame shares", k, why))
			return
		}
		p.stayAlloc(root, CapHeap, "a block whose address "+why)
	}
	cfg := analyzeCFG(fn)
	for _, b := range cfg.rpo {
		for _, h := range cfg.succ[b] {
			if cfg.order[h] <= cfg.order[b] && !cfg.dominates(h, b) {
				for root := range p.members {
					escape(root, "lies in irreducible control flow")
				}
				return p
			}
		}
	}
	top := bpfMember{root: -1}
	// join merges m into dst's membership; members of two blocks or
	// offsets make dst top, and their blocks escape.
	join := func(dst int, m bpfMember) bool {
		old, ok := p.members[dst]
		switch {
		case !ok:
			p.members[dst] = m
			return true
		case old == m || old.root < 0:
			return false
		}
		escape(old.root, "is merged with another address")
		escape(m.root, "is merged with another address")
		p.members[dst] = top
		return true
	}
	// offset is the membership of base ± a constant byte offset k: a
	// whole number of words.
	offset := func(base bpfMember, k uint64, sub bool) (bpfMember, bool) {
		words := int64(k) / 8
		if int64(k)%8 != 0 || words > 1<<40 || words < -(1<<40) {
			return bpfMember{}, false
		}
		if base.root < 0 {
			return top, true
		}
		if sub {
			words = -words
		}
		return bpfMember{root: base.root, delta: base.delta + words}, true
	}
	derive := func(inst *Inst) (bpfMember, bool) {
		switch inst.Op {
		case OpMov:
			return p.member(inst.A)
		case OpAdd, OpSub:
			a, aok := p.member(inst.A)
			b, bok := p.member(inst.B)
			switch {
			case aok && !bok && inst.B.Kind == Immediate:
				return offset(a, inst.B.Imm, inst.Op == OpSub)
			case bok && !aok && inst.A.Kind == Immediate && inst.Op == OpAdd:
				return offset(b, inst.A.Imm, false)
			}
		case OpCall:
			// A callee returning its parameter's address returns the
			// argument's, offset.
			if s := sums[inst.Target]; s != nil && s.ret && s.retParam < len(inst.Args) {
				if m, ok := p.member(inst.Args[s.retParam]); ok {
					if m.root < 0 {
						return top, true
					}
					return bpfMember{root: m.root, delta: m.delta + s.retDelta}, true
				}
			}
		}
		return bpfMember{}, false
	}
	for changed := true; changed; {
		changed = false
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				if inst.Dst.Kind != VReg {
					continue
				}
				switch inst.Op {
				case OpMov, OpAdd, OpSub, OpCall:
					if m, ok := derive(inst); ok {
						changed = join(inst.Dst.ID, m) || changed
					}
				case OpPhi:
					for _, arg := range inst.Phi {
						if m, ok := p.member(arg.Value); ok {
							changed = join(inst.Dst.ID, m) || changed
						}
					}
				}
			}
		}
		if changed {
			continue
		}
		// At the fixpoint, a member phi with an argument of no web
		// merges an address with a value of no block.
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				m, ok := p.member(inst.Dst)
				if inst.Op != OpPhi || !ok || m.root < 0 {
					continue
				}
				for _, arg := range inst.Phi {
					if _, ok := p.member(arg.Value); !ok {
						escape(m.root, "is merged with a value of no block")
						p.members[inst.Dst.ID] = top
						changed = true
						break
					}
				}
			}
		}
	}
	// Uses, and the basic blocks each web is used in.
	usedIn := map[int][]int{}
	use := func(v Value, bi int, why string) {
		m, ok := p.member(v)
		if !ok || m.root < 0 {
			return
		}
		if why != "" {
			escape(m.root, why)
		}
		usedIn[m.root] = append(usedIn[m.root], bi)
	}
	// base notes a member addressing memory (used) or passed on (live).
	base := func(v Value, used bool) {
		if m, ok := p.member(v); ok && m.root >= 0 {
			if _, ok := p.params[m.root]; ok {
				p.used[m.root] = p.used[m.root] || used
				p.live[m.root] = true
			}
		}
	}
	var returned []bpfMember
	plain := false // a return of a value of no web
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			switch inst.Op {
			case OpMov, OpAdd, OpSub, OpPhi:
				if _, ok := p.member(inst.Dst); ok {
					continue // a member defined from members, checked as one
				}
				forEachUse(inst, func(v *Value) { use(*v, bi, "is used in arithmetic") })
			case OpLoad, OpStore:
				if m, ok := p.member(inst.A); ok && m.root >= 0 && inst.B.Kind == Immediate {
					word := int64(inst.B.Imm) + m.delta
					if _, param := p.params[m.root]; param {
						p.consts[m.root] = append(p.consts[m.root], word)
					} else if word < 0 || word >= int64(p.words[m.root]) {
						escape(m.root, "reaches outside its block")
					}
				}
				base(inst.A, true)
				use(inst.A, bi, "")
				use(inst.B, bi, "is used as an index")
				if inst.Op == OpStore {
					use(inst.C, bi, "is stored into memory")
				}
			case OpFreeTop:
				base(inst.A, true)
				use(inst.A, bi, "")
			case OpPrefetch:
				use(inst.A, bi, "")
				use(inst.B, bi, "is used as an index")
			case OpCall:
				s := sums[inst.Target]
				if s != nil {
					p.calls = append(p.calls, bpfPass{callee: inst.Target, b: bi, i: ii})
				}
				for k, arg := range inst.Args {
					m, ok := p.member(arg)
					switch {
					case s == nil:
						use(arg, bi, "is passed to "+inst.Target)
					case !ok || m.root < 0:
					case k >= len(s.accepts) || !s.accepts[k]:
						use(arg, bi, "is passed to "+inst.Target)
					default:
						if w, alloc := p.words[m.root]; alloc && (m.delta < 0 || m.delta > int64(w)) {
							escape(m.root, "reaches outside its block")
						}
						base(arg, s.needs[k])
						p.passes = append(p.passes, bpfPass{root: m.root, delta: m.delta, callee: inst.Target, arg: k, b: bi, i: ii})
						use(arg, bi, "")
					}
				}
			default:
				forEachUse(inst, func(v *Value) { use(*v, bi, "is used by "+inst.Op.String()) })
			}
		}
		if b.Term.Kind == TermReturn {
			if m, ok := p.member(b.Term.Value); ok && m.root >= 0 {
				returned = append(returned, m)
				use(b.Term.Value, bi, "")
				continue
			}
			plain = true
		}
		forEachTermUse(&b.Term, func(v *Value) { use(*v, bi, "is returned or compared") })
	}
	// A function returns an address only as its parameter's, at one
	// offset on every path.
	if len(returned) > 0 {
		r := returned[0]
		_, param := p.params[r.root]
		if !param || plain || slices.ContainsFunc(returned, func(m bpfMember) bool { return m != r }) {
			for _, m := range returned {
				escape(m.root, "is returned")
			}
		} else {
			p.retRoot, p.live[r.root] = r.root, true
			p.summary.ret, p.summary.retParam, p.summary.retDelta = true, p.params[r.root], r.delta
		}
	}
	// Lifetimes of allocations in loops.
	for _, root := range p.order {
		l := cfg.loopOf[def[root].b]
		if _, out := p.stays[root]; out || l < 0 {
			continue
		}
		loop := &cfg.loops[l]
		inside := func(bi int) bool { return loop.body.has(bi) }
		ok := true
		for reg, m := range p.members {
			if m.root != root {
				continue
			}
			d := def[reg]
			if !inside(d.b) || d.b == loop.header && fn.Blocks[d.b].Insts[d.i].Op == OpPhi {
				ok = false
			}
		}
		for _, bi := range usedIn[root] {
			ok = ok && inside(bi)
		}
		if !ok {
			p.stayAlloc(root, CapHeap, "a block that outlives the loop iteration allocating it")
		}
	}
	// Layout, from the frame pointer down.
	var bytes uint64
	for _, root := range p.order {
		w, ok := p.words[root]
		if _, out := p.stays[root]; out || !ok {
			continue
		}
		if bytes+8*w > bpfCombinedStack {
			p.stayAlloc(root, CapLargeFrames, fmt.Sprintf("%d bytes of arrays and boxed values on its stack, more than the %d bytes of the eBPF stack", bytes+8*w, bpfCombinedStack))
			continue
		}
		bytes += 8 * w
		p.placed[root] = bytes
	}
	return p
}

// summarize fills in what callers see of the plan's function: a
// parameter accepts a block unless its web escapes (a parameter no
// register reads accepts anything) and needs one when its web is used,
// and a returned parameter's address is the result only while its web
// does not escape.
func (p *bpfFramePlan) summarize() {
	for k := range p.summary.accepts {
		p.summary.accepts[k] = true
	}
	for root, k := range p.params {
		if _, out := p.stays[root]; out {
			p.summary.accepts[k] = false
		}
	}
	for root, k := range p.params {
		p.summary.needs[k] = p.summary.needs[k] || p.used[root] && p.summary.accepts[k]
	}
	if p.summary.ret && !p.summary.accepts[p.summary.retParam] {
		p.summary.ret = false
	}
}

// bpfPlacement is what placeBPFModule did to a module: how many
// allocations it placed, the webs it left on the heap (those of each
// function in order, its allocations' first) and the clones it added,
// each made from function origins[k] of the module.
type bpfPlacement struct {
	blocks  int
	stays   []bpfStay
	clones  []*Function
	origins []int
}

// placeBPFModule places the unescaped webs of funcs (a whole eBPF module)
// in their frames. A function whose calls pass blocks of different sizes
// or offsets to its parameters is cloned, one copy per distinct set of
// blocks its calls pass (named by bpfCloneName), and each call
// retargeted to its copy: the function itself serves the first set, in
// the order the callers are analyzed and their calls appear.
func placeBPFModule(funcs []*Function) bpfPlacement {
	byName := make(map[string]int, len(funcs))
	for i, fn := range funcs {
		byName[fn.Name] = i
	}
	// Callees first: a call into the current path (a cycle) finds no
	// summary.
	plans := make([]*bpfFramePlan, len(funcs))
	sums := make(map[string]*bpfSummary, len(funcs))
	visiting := make([]bool, len(funcs))
	var post []int
	var visit func(i int)
	visit = func(i int) {
		visiting[i] = true
		for _, b := range funcs[i].Blocks {
			for _, inst := range b.Insts {
				if j, ok := byName[inst.Target]; ok && inst.Op == OpCall && !visiting[j] && plans[j] == nil {
					visit(j)
				}
			}
		}
		plans[i] = planBPFFrames(funcs[i], sums)
		sums[funcs[i].Name] = &plans[i].summary
		visiting[i] = false
		post = append(post, i)
	}
	for i := range funcs {
		if plans[i] == nil {
			visit(i)
		}
	}
	var out bpfPlacement
	// The calls of each function, callers first: what each passes to
	// each parameter, once its caller's contracts are settled.
	sites := map[string][]bpfSite{}
	var paramStays []bpfStay
	settle := func(p *bpfFramePlan, from *bpfSite) {
		roots := make([]int, 0, len(p.params))
		for root := range p.params {
			roots = append(roots, root)
		}
		slices.Sort(roots)
		for _, root := range roots {
			// A parameter needs a block from its calls when it addresses
			// memory, and when they pass it one it passes on or returns.
			k := p.params[root]
			var a bpfArrival
			if from != nil {
				a = from.args[k]
			}
			if !p.used[root] && !(p.live[root] && a.ok) {
				continue
			}
			if _, out := p.stays[root]; !out {
				switch {
				case from == nil:
					p.stay(root, CapHeap, fmt.Sprintf("addresses memory through its parameter %d, which no caller points into a block of its own", k))
				case !a.ok:
					p.stay(root, CapHeap, fmt.Sprintf("addresses memory through its parameter %d, which %s points into no block of its own", k, from.caller.fn.Name))
				case slices.ContainsFunc(p.consts[root], func(w int64) bool { return w < -a.contract.d || w >= int64(a.contract.words)-a.contract.d }):
					p.stay(root, CapHeap, fmt.Sprintf("addresses a word outside the %d-word block its parameter %d receives", a.contract.words, k))
				default:
					p.contracts[root] = a.contract
				}
			}
			if s, out := p.stays[root]; out {
				paramStays = append(paramStays, s)
			}
		}
		at := make(map[[2]int]*bpfSite, len(p.calls))
		for _, c := range p.calls {
			at[[2]int{c.b, c.i}] = &bpfSite{caller: p, b: c.b, i: c.i, args: make([]bpfArrival, len(sums[c.callee].accepts))}
		}
		for _, ps := range p.passes {
			var a bpfArrival
			if w, alloc := p.words[ps.root]; alloc {
				_, out := p.stays[ps.root]
				a = bpfArrival{bpfContract{d: ps.delta, words: w}, !out}
			} else if pc, param := p.contracts[ps.root]; param {
				if c := (bpfContract{d: pc.d + ps.delta, words: pc.words}); c.d >= 0 && c.d <= int64(c.words) {
					a = bpfArrival{c, true}
				}
			}
			if s := at[[2]int{ps.b, ps.i}]; ps.arg < len(s.args) {
				s.args[ps.arg] = a
			}
		}
		for _, c := range p.calls {
			sites[c.callee] = append(sites[c.callee], *at[[2]int{c.b, c.i}])
		}
	}
	for _, i := range slices.Backward(post) {
		p := plans[i]
		// The parameters whose blocks matter, and the calls grouped by
		// the blocks they pass to them.
		var relevant []int
		for root, k := range p.params {
			if (p.used[root] || p.live[root]) && !slices.Contains(relevant, k) {
				relevant = append(relevant, k)
			}
		}
		slices.Sort(relevant)
		var groups [][]bpfSite
		for _, s := range sites[funcs[i].Name] {
			g := slices.IndexFunc(groups, func(g []bpfSite) bool {
				return !slices.ContainsFunc(relevant, func(k int) bool { return g[0].args[k] != s.args[k] })
			})
			if g < 0 {
				groups = append(groups, nil)
				g = len(groups) - 1
			}
			groups[g] = append(groups[g], s)
		}
		if len(groups) == 0 {
			settle(p, nil)
			continue
		}
		for g, group := range groups {
			q := p
			if g > 0 {
				clone := cloneFunction(funcs[i])
				clone.Name = bpfCloneName(funcs[i].Name, relevant, group[0].args)
				q = planBPFFrames(clone, sums)
				plans = append(plans, q)
				out.clones = append(out.clones, clone)
				out.origins = append(out.origins, i)
				for _, s := range group {
					if s.caller.retarget == nil {
						s.caller.retarget = map[[2]int]string{}
					}
					s.caller.retarget[[2]int{s.b, s.i}] = clone.Name
				}
			}
			settle(q, &group[0])
		}
	}
	for _, p := range plans {
		for _, root := range p.order {
			if s, ok := p.stays[root]; ok {
				out.stays = append(out.stays, s)
			}
		}
	}
	out.stays = append(out.stays, paramStays...)
	for _, p := range plans {
		out.blocks += len(p.placed)
		if len(p.placed) > 0 || len(p.contracts) > 0 || len(p.retarget) > 0 {
			p.rewrite()
		}
	}
	return out
}

// bpfCloneName names the clone of function name whose relevant
// parameters receive args: name, "$", and per parameter in order
// (separated by "_") "w" and the words of its block, then "d" and the
// word its address points to when not the first, or "n" for no block.
// Distinct arguments give distinct names.
func bpfCloneName(name string, relevant []int, args []bpfArrival) string {
	b := []byte(name + "$")
	for j, k := range relevant {
		if j > 0 {
			b = append(b, '_')
		}
		switch a := args[k]; {
		case !a.ok:
			b = append(b, 'n')
		case a.contract.d != 0:
			b = fmt.Appendf(b, "w%dd%d", a.contract.words, a.contract.d)
		default:
			b = fmt.Appendf(b, "w%d", a.contract.words)
		}
	}
	return string(b)
}

// rewrite dissolves the plan's virtual webs (bpf_stack.go's comment).
func (p *bpfFramePlan) rewrite() {
	fn := p.fn
	next := maxVReg(fn) + 1
	fresh := func() Value {
		v := regValue(next)
		next++
		return v
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		out := make([]Inst, 0, len(b.Insts))
		for ii, inst := range b.Insts {
			at := func(in Inst) Inst {
				in.pos, in.scope = inst.pos, inst.scope
				return in
			}
			// address is a register holding member m's address.
			address := func(m bpfMember) Value {
				if off, ok := p.placed[m.root]; ok {
					t := fresh()
					out = append(out, at(Inst{Op: OpFrameAddr, Dst: t, B: immediate(off - uint64(8*m.delta))}))
					return t
				}
				if m.delta == 0 {
					return regValue(m.root)
				}
				t := fresh()
				out = append(out, at(Inst{Op: OpAdd, Dst: t, A: regValue(m.root), B: immediate(uint64(8 * m.delta))}))
				return t
			}
			switch inst.Op {
			case OpAlloc:
				off, ok := p.placed[inst.Dst.ID]
				if !ok {
					break
				}
				for j := range p.words[inst.Dst.ID] {
					out = append(out, at(Inst{Op: OpFrameStore, A: immediate(0), B: immediate(off - 8*j), C: immediate(0), D: immediate(1)}))
				}
				continue
			case OpMov, OpAdd, OpSub, OpPhi:
				if _, ok := p.virtual(inst.Dst); ok {
					continue
				}
			case OpFreeTop, OpPrefetch:
				if _, ok := p.virtual(inst.A); ok {
					continue
				}
			case OpCall:
				if t, ok := p.retarget[[2]int{bi, ii}]; ok {
					inst.Target = t
				}
				if _, ok := p.virtual(inst.Dst); ok {
					inst.Dst = Value{} // the address the caller knows
				}
				cloned := false
				for k, arg := range inst.Args {
					if m, ok := p.virtual(arg); ok {
						if !cloned {
							inst.Args, cloned = slices.Clone(inst.Args), true
						}
						inst.Args[k] = address(m)
					}
				}
			case OpLoad, OpStore:
				m, ok := p.virtual(inst.A)
				if !ok {
					break
				}
				if off, frame := p.placed[m.root]; frame {
					index, words := inst.B, p.words[m.root]
					if inst.B.Kind == Immediate {
						word := uint64(int64(inst.B.Imm) + m.delta)
						index, off, words = immediate(0), off-8*word, 1
					} else if m.delta != 0 {
						index = fresh()
						out = append(out, at(Inst{Op: OpAdd, Dst: index, A: inst.B, B: immediate(uint64(m.delta))}))
					}
					if inst.Op == OpLoad {
						out = append(out, at(Inst{Op: OpFrameLoad, Dst: inst.Dst, A: index, B: immediate(off), C: immediate(words)}))
					} else {
						out = append(out, at(Inst{Op: OpFrameStore, A: index, B: immediate(off), C: inst.C, D: immediate(words)}))
					}
					continue
				}
				c, param := p.contracts[m.root], regValue(m.root)
				if inst.B.Kind == Immediate {
					inst.A, inst.B = param, immediate(uint64(int64(inst.B.Imm)+m.delta))
					break
				}
				index := inst.B
				if k := c.d + m.delta; k != 0 {
					index = fresh()
					out = append(out, at(Inst{Op: OpAdd, Dst: index, A: inst.B, B: immediate(uint64(k))}))
				}
				start := param
				if c.d != 0 {
					start = fresh()
					out = append(out, at(Inst{Op: OpSub, Dst: start, A: param, B: immediate(uint64(8 * c.d))}))
				}
				if inst.Op == OpLoad {
					out = append(out, at(Inst{Op: OpBlockLoad, Dst: inst.Dst, A: index, B: start, C: immediate(c.words)}))
				} else {
					out = append(out, at(Inst{Op: OpBlockStore, A: index, B: start, C: inst.C, D: immediate(c.words)}))
				}
				continue
			}
			out = append(out, inst)
		}
		b.Insts = out
		if b.Term.Kind == TermReturn {
			if _, ok := p.virtual(b.Term.Value); ok {
				b.Term.Value = immediate(0)
			}
		}
	}
}

// placeBPFFrames places fn's webs as the one function of a module.
func placeBPFFrames(fn *Function) (placedBlocks int, stays []bpfStay) {
	out := placeBPFModule([]*Function{fn})
	return out.blocks, out.stays
}

// placeModuleFrames runs the bpf-stack stage on an eBPF module and then
// rejects what is left of the heap: a web that stays, or memory a
// function reaches through an address no web holds.
func placeModuleFrames(m *Module, rep *Report) error {
	var stays []bpfStay
	if err := runModuleStage(stageBPFStack, m, rep, nil, func() error {
		funcs := make([]*Function, len(m.Functions))
		var text []byte
		for i := range m.Functions {
			funcs[i] = &m.Functions[i]
			if i > 0 {
				text = append(text, 0)
			}
			text = m.Functions[i].appendText(text)
		}
		m.bpfStackBefore = text
		out := placeBPFModule(funcs)
		for _, fn := range out.clones {
			m.Functions = append(m.Functions, *fn)
		}
		m.clonedFrom = out.origins
		stays = out.stays
		rep.FrameBlocks += out.blocks
		return nil
	}); err != nil {
		return err
	}
	m.bpfStackBefore, m.clonedFrom = nil, nil
	if len(stays) > 0 {
		s := stays[0]
		return limitf(s.capability, "backend: eBPF programs have no heap: %s %s", s.fn, s.why)
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		params := map[int]bool{}
		for _, b := range fn.Blocks {
			for _, inst := range b.Insts {
				if inst.Op == OpLoadParam && inst.Dst.Kind == VReg {
					params[inst.Dst.ID] = true
				}
			}
		}
		for _, b := range fn.Blocks {
			for _, inst := range b.Insts {
				switch inst.Op {
				case OpLoad, OpStore:
					// A constant word of a block a parameter receives.
					if inst.A.Kind == VReg && params[inst.A.ID] && inst.B.Kind == Immediate {
						continue
					}
					return limitf(CapHeap, "backend: eBPF programs have no heap: %s %s memory it did not allocate, which no eBPF frame shares", fn.Name, bpfMemoryVerb(inst.Op))
				case OpLoadByte, OpStoreByte, OpFreeTop, OpHeapMark, OpHeapReset, OpRegionEnter, OpRegionExit, OpVector:
					return limitf(CapHeap, "backend: eBPF programs have no heap: %s %s memory it did not allocate, which no eBPF frame shares", fn.Name, bpfMemoryVerb(inst.Op))
				}
			}
		}
	}
	m.Heap = false
	return nil
}

func bpfMemoryVerb(op Opcode) string {
	switch op {
	case OpStore, OpStoreByte, OpVector:
		return "writes"
	case OpLoad, OpLoadByte:
		return "reads"
	}
	return "manages"
}

// bpfStackProof proves the bpf-stack rewrite of before into after in
// module m: the claim's payload is the module's before texts.
func bpfStackProof(m *Module, before, after *Function) (ruleClaim, bool) {
	if m == nil || m.bpfStackBefore == nil {
		return ruleClaim{}, false
	}
	if checkBPFStackPayload(before.Hash(), after.Hash(), m.bpfStackBefore) != nil {
		return ruleClaim{}, false
	}
	return ruleClaim{relation: relBPFStack, lhs: m.bpfStackBefore}, true
}

// bpfStackReplay is the last bpf-stack payload replayed: the claims of
// one module, checked one after another, share it. after maps the hash
// of each before text to those of its replayed placement and the clones
// made of it.
var bpfStackReplay struct {
	sync.Mutex
	payload hash.Hash
	after   map[hash.Hash][]hash.Hash
}

// checkBPFStackPayload re-checks a bpf-stack claim: the payload is the
// module's before texts, NUL-separated, one of which has hash beforeHash,
// and placeBPFModule makes of it, or of a clone of it, the text with
// hash afterHash.
func checkBPFStackPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	key := hash.Bytes(payload)
	bpfStackReplay.Lock()
	after := bpfStackReplay.after
	if bpfStackReplay.payload != key {
		after = nil
	}
	bpfStackReplay.Unlock()
	if after == nil {
		var funcs []*Function
		var befores []hash.Hash
		for text := range bytes.SplitSeq(payload, []byte{0}) {
			fn, err := ParseFunction(string(text))
			if err != nil {
				return err
			}
			if err := verifySSA(fn); err != nil {
				return err
			}
			funcs = append(funcs, fn)
			befores = append(befores, fn.Hash())
		}
		out := placeBPFModule(funcs)
		after = make(map[hash.Hash][]hash.Hash, len(funcs))
		for i, fn := range funcs {
			after[befores[i]] = append(after[befores[i]], fn.Hash())
		}
		for k, fn := range out.clones {
			b := befores[out.origins[k]]
			after[b] = append(after[b], fn.Hash())
		}
		bpfStackReplay.Lock()
		bpfStackReplay.payload, bpfStackReplay.after = key, after
		bpfStackReplay.Unlock()
	}
	got, ok := after[beforeHash]
	switch {
	case !ok:
		return fmt.Errorf("backend: bpf-stack claim: the before function is not in the module")
	case afterHash == beforeHash || !slices.Contains(got, afterHash):
		return fmt.Errorf("backend: bpf-stack claim: replayed placement differs from after")
	}
	return nil
}
