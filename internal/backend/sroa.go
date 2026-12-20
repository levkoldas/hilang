package backend

import (
	"maps"
	"slices"
)

// Scalar replacement of aggregates and dead allocation elimination.
//
// Pairs, sum payloads and other constructor blocks are arena allocations
// of a constant number of words (data.go). Escape analysis groups each
// allocation with the registers that may hold its address — copies, and
// phis whose every argument is such a register (a web: the allocations a
// phi of pointers may name share one) — and a web escapes when one of
// them is used other than as the base of a word load or store at a
// constant index inside every block of the web: passed to a call,
// stored as a value, returned, compared, offset, or chosen by a phi
// with an operand from outside the web. A web that does not escape is
// reachable only through those registers, so:
//
//   - its blocks are scalar-replaced when they are built once: every
//     store into a block is in the allocation's own block. A field is
//     then the value last stored there, a load through a copy reads it,
//     and a load through a phi of pointers reads a phi of the fields of
//     the phi's arguments (inserted once per phi and field, cycles
//     closed through the phi itself). At a loop header the block an
//     edge brings is the one last built on it, whose fields are the
//     values its own allocation block last stored, so a block carried
//     around a loop becomes its fields carried around it;
//   - with no load left, its stores are dead and its allocations
//     unobservable: both are deleted, with the copies and phis that
//     carried the addresses.
//
// Deleting an allocation removes an arena reservation and its exhaustion
// trap (exit 71), which no program can rely on (docs/spec/choices.md
// C2), and the value-graph prover proves the deletion by erasing the
// allocation (internal/vg/erase.go). The static allocation grade
// (core/resources.go) counts every constructor, so it stays an upper
// bound. Cost: O(I + U) for I instructions and U operand uses per web
// round, webs found by a fixpoint over copies and phis.
func scalarReplaceAggregates(fn *Function, rep *Report) bool {
	type site struct{ b, i int }
	def := map[int]site{}
	words := map[int]uint64{} // allocation → its words
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			inst := &fn.Blocks[bi].Insts[ii]
			if inst.Dst.Kind != VReg {
				continue
			}
			def[inst.Dst.ID] = site{bi, ii}
			if inst.Op == OpAlloc && inst.A.Kind == Immediate {
				words[inst.Dst.ID] = inst.A.Imm
			}
		}
	}
	if len(words) == 0 {
		return false
	}
	// Webs: union-find over the registers holding a candidate address.
	web := map[int]int{}
	var find func(x int) int
	find = func(x int) int {
		for web[x] != x {
			web[x] = web[web[x]]
			x = web[x]
		}
		return x
	}
	union := func(x, y int) {
		if x, y = find(x), find(y); x != y {
			web[max(x, y)] = min(x, y)
		}
	}
	for a := range words {
		web[a] = a
	}
	member := func(v Value) bool {
		_, ok := web[v.ID]
		return v.Kind == VReg && ok
	}
	for changed := true; changed; {
		changed = false
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				inst := &fn.Blocks[bi].Insts[ii]
				if inst.Dst.Kind != VReg || (inst.Op != OpMov && inst.Op != OpPhi) {
					continue
				}
				forEachUse(inst, func(v *Value) {
					if !member(*v) {
						return
					}
					if _, ok := web[inst.Dst.ID]; !ok {
						web[inst.Dst.ID] = inst.Dst.ID
						changed = true
					}
					if find(v.ID) != find(inst.Dst.ID) {
						union(v.ID, inst.Dst.ID)
						changed = true
					}
				})
			}
		}
	}
	// Escape analysis, and the smallest block of each web: an access
	// must stay inside whichever block the address names.
	escaped := map[int]bool{}
	smallest := map[int]uint64{}
	for a, n := range words {
		r := find(a)
		if s, ok := smallest[r]; !ok || n < s {
			smallest[r] = n
		}
	}
	escape := func(v Value) {
		if member(v) {
			escaped[find(v.ID)] = true
		}
	}
	inside := func(base, index Value) bool {
		return index.Kind == Immediate && index.Imm < smallest[find(base.ID)]
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			switch inst.Op {
			case OpLoad:
				if member(inst.A) && !inside(inst.A, inst.B) {
					escape(inst.A)
				}
				escape(inst.B)
				escape(inst.C)
			case OpStore:
				if member(inst.A) && !inside(inst.A, inst.B) {
					escape(inst.A)
				}
				escape(inst.B)
				escape(inst.C)
			case OpMov:
			case OpPhi:
				if member(inst.Dst) {
					for _, arg := range inst.Phi {
						if !member(arg.Value) {
							escape(inst.Dst)
						}
					}
				}
			default:
				forEachUse(inst, func(v *Value) { escape(*v) })
			}
		}
		forEachTermUse(&b.Term, func(v *Value) { escape(*v) })
	}
	// origin resolves a register through copies to the allocation it
	// names, if it names one only.
	origin := func(v Value) (int, bool) {
		for {
			s := def[v.ID]
			inst := &fn.Blocks[s.b].Insts[s.i]
			switch inst.Op {
			case OpAlloc:
				return v.ID, true
			case OpMov:
				v = inst.A
			default:
				return 0, false
			}
		}
	}
	// Per web: its loads and stores, and whether it is built once: every
	// store is into an allocation in the allocation's own basic block.
	type access struct {
		site
		base int // the allocation, for stores
	}
	loads := map[int][]site{}
	stores := map[int][]access{}
	built := map[int]bool{}
	for r := range smallest {
		if !escaped[r] {
			built[r] = true
		}
	}
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			inst := &fn.Blocks[bi].Insts[ii]
			if (inst.Op != OpLoad && inst.Op != OpStore) || !member(inst.A) || escaped[find(inst.A.ID)] {
				continue
			}
			r := find(inst.A.ID)
			if inst.Op == OpLoad {
				loads[r] = append(loads[r], site{bi, ii})
				continue
			}
			a, ok := origin(inst.A)
			if !ok || def[a].b != bi {
				built[r] = false
			}
			stores[r] = append(stores[r], access{site{bi, ii}, a})
		}
	}
	// Fields of blocks built once: the value last stored at each index,
	// and the position of that block's last store.
	type field struct {
		alloc int
		index uint64
	}
	fields := map[field]Value{}
	lastStore := map[int]int{}
	for r, list := range stores {
		if !built[r] {
			continue
		}
		for _, st := range list {
			inst := &fn.Blocks[st.b].Insts[st.i]
			fields[field{st.base, inst.B.Imm}] = inst.C
			lastStore[st.base] = max(lastStore[st.base], st.i)
		}
	}
	next := maxVReg(fn) + 1
	type newPhi struct {
		block int
		inst  Inst
	}
	changed := false
	dead := map[site]bool{}
	heads := map[int][]Inst{} // phis of fields, by basic block
	// Webs in register order: new registers are numbered deterministically.
	for _, r := range slices.Sorted(maps.Keys(smallest)) {
		if escaped[r] || (len(loads[r]) > 0 && !built[r]) {
			continue
		}
		// Resolve every load to the field it reads; phis are staged and
		// committed only when every load of the web resolves.
		var phis []newPhi
		memo := map[field]Value{}
		start := next
		var read func(v Value, index uint64) (Value, bool)
		read = func(v Value, index uint64) (Value, bool) {
			if a, ok := origin(v); ok {
				val, ok := fields[field{a, index}]
				return val, ok
			}
			s := def[v.ID]
			inst := &fn.Blocks[s.b].Insts[s.i]
			if inst.Op == OpMov {
				return read(inst.A, index)
			}
			// A phi of pointers, at a join or a loop header: the phi of
			// their fields.
			key := field{v.ID, index}
			if val, ok := memo[key]; ok {
				return val, true
			}
			dst := regValue(next)
			next++
			memo[key] = dst
			at := len(phis)
			phis = append(phis, newPhi{block: s.b, inst: Inst{Op: OpPhi, Dst: dst, Phi: make([]PhiArg, len(inst.Phi))}})
			for k, arg := range inst.Phi {
				val, ok := read(arg.Value, index)
				if !ok {
					return Value{}, false
				}
				phis[at].inst.Phi[k] = PhiArg{Pred: arg.Pred, Value: val}
			}
			return dst, true
		}
		values := make([]Value, len(loads[r]))
		ok := true
		for k, l := range loads[r] {
			inst := &fn.Blocks[l.b].Insts[l.i]
			// A load in its block's own basic block reads the fields
			// only after the last store.
			if a, direct := origin(inst.A); direct && def[a].b == l.b && l.i < lastStore[a] {
				ok = false
				break
			}
			if values[k], ok = read(inst.A, inst.B.Imm); !ok {
				break
			}
		}
		if !ok {
			next = start
			continue
		}
		for k, l := range loads[r] {
			inst := &fn.Blocks[l.b].Insts[l.i]
			*inst = Inst{Op: OpMov, Dst: inst.Dst, A: values[k], pos: inst.pos, scope: inst.scope}
		}
		for _, st := range stores[r] {
			dead[st.site] = true
		}
		// The allocations, and the copies and phis of their addresses,
		// have no use left.
		for x := range web {
			if find(x) == r {
				dead[def[x]] = true
				if _, ok := words[x]; ok {
					rep.AllocsEliminated++
				}
			}
		}
		for _, ph := range phis {
			heads[ph.block] = append(heads[ph.block], ph.inst)
		}
		changed = true
	}
	if !changed {
		return false
	}
	for bi := range fn.Blocks {
		b := &fn.Blocks[bi]
		kept := b.Insts[:0]
		if h := heads[bi]; len(h) > 0 {
			kept = append(make([]Inst, 0, len(h)+len(b.Insts)), h...)
		}
		for ii, inst := range b.Insts {
			if !dead[site{bi, ii}] {
				kept = append(kept, inst)
			}
		}
		b.Insts = kept
	}
	return true
}
