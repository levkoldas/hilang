package vg

import "slices"

// Dead allocation erasure: an allocation nothing observes is no
// allocation. After normalization, the allocations whose pointer the two
// roots do not need — only stores into the block, and loads forwarded to
// the values stored, ever touched it — are erased: the world after such
// an allocation, and after every store into its block, is the world
// before it, and the proof restarts on the graph without them.
//
// Semantics. A world is the arena's contents and the outside world;
// allocation addresses are unspecified (any fresh block) and arena
// exhaustion is not an obligation of an allocation (docs/spec/choices.md
// C2), so two worlds that differ only in the cells of blocks no value
// and no reachable cell points into are observably equal: the relation
// ≈ₑ, equality modulo the erased blocks.
//
// Soundness. Let E be the erased allocations and P their pointer
// classes. A class is free when it has a member that computes it without
// P, well-founded except through the next operand of a mu (a loop
// stream is defined iteration by iteration): Free = νX. μY. the classes
// with a member whose operands are in Y (a mu's next operand in X), where
// the world after an erased allocation or store is in Y when the world
// before it is, and no member of P, of an erased allocation or of an
// erased store qualifies. By induction on that definition (and on the
// iteration of a mu), the value of a free class is not derived from a
// pointer of P, and a free world holds no such pointer outside the erased
// blocks: a value derived from P only enters a value or a cell through
// an operand of P's class, which no free computation reads, and memory
// safety (a load or store stays within the block its address derives
// from) keeps a free address out of the erased blocks. So every free
// node reads only cells ≈ₑ preserves, and computes ≈ₑ-equal results from
// ≈ₑ-equal operands: the graph of the free nodes, with each erased
// world after merged into the world before, has the roots' values modulo
// ≈ₑ, which keeps exits, results and every observable effect. Nodes that
// are not free are dropped, not rewritten: one that reads an erased cell
// would see the merged worlds as one and derive false equalities (a load
// of an overwritten word forwarding to the overwritten value).
//
// An allocation is erased only with a constant size (an allocation of
// an unbounded size is an array, whose length the program reads), and
// only when both roots are free; an allocation whose pointer they need —
// returned, passed to a call, stored outside the erased blocks, chosen by
// a gamma that is needed, read by a load not forwarded — is kept, and
// the others are tried again without it.
//
// A call of a total callee that writes no block it did not allocate
// (totalCall: it returns, performs nothing, and writes only blocks it
// allocates, which only its result can point into when it returns) is
// erased like an allocation: its world after is ≈ₑ its world before, E
// including the blocks it allocated, when its result is not needed. Its
// result may be an argument's block, so a store through it is never
// erased: such a store needs the result, which keeps the call.

// eraseDeadAllocations returns the graph of the free nodes of the
// normalized graph when some allocation is erased: its nodes, the pairs
// of new nodes in one class, and the roots a and b in it.
func (p *prover) eraseDeadAllocations(a, b int32) (nodes []Node, unions [][2]int32, na, nb int32, ok bool) {
	n := int32(len(p.nodes))
	root := make([]int32, n)
	head, next := make([]int32, n), make([]int32, n) // one-based member lists
	for i := n - 1; i >= 0; i-- {
		r := p.find(i)
		root[i] = r
		next[i], head[r] = head[r], i+1
	}
	members := func(c int32, visit func(m int32) bool) bool {
		for link := head[c]; link != 0; link = next[link-1] {
			if !visit(link - 1) {
				return false
			}
		}
		return true
	}
	constant := func(c int32) bool {
		return !members(c, func(m int32) bool { return p.nodes[m].Op != "const" })
	}
	// Candidate allocations: effect classes all of whose members are
	// allocations of a constant size or calls of total callees that
	// write no block they did not allocate (totalCall). A call's result
	// need not be a fresh block (a callee may return its argument), so
	// only an allocation's block makes the stores into it erasable.
	isAlloc := func(m int32) bool {
		nd := &p.nodes[m]
		return nd.Op == "alloc" && len(nd.Kids) >= 2 && constant(root[nd.Kids[1]])
	}
	erasable := func(m int32) bool { return isAlloc(m) || totalCall(&p.nodes[m]) }
	erased := make([]bool, n) // allocation classes in E
	fresh := make([]bool, n)  // those with an allocation member
	found := false
	for i := range n {
		if root[i] == i && (p.nodes[i].Op == "alloc" || p.nodes[i].Op == "call") && members(i, erasable) {
			erased[i], found = true, true
			fresh[i] = !members(i, func(m int32) bool { return p.nodes[m].Op != "alloc" })
		}
	}
	if !found {
		return nil, nil, 0, 0, false
	}
	isProj := func(x int32, imm uint64) bool {
		nd := &p.nodes[x]
		return nd.Op == "proj" && nd.Imm == imm && len(nd.Kids) == 1
	}
	ptrOf := make([]int32, n) // pointer class → its allocation class + 1
	never := make([]bool, n)  // classes no free member computes
	storeOf := make([]bool, n)
	need := make([]int32, n)
	orNode := make([]bool, n)
	inX, inY := make([]bool, n), make([]bool, n)
	acc := make([]bool, n)
	userCount := make([]int32, n+1)
	var users, queue []int32
	// erasedMember reports whether m is an erased allocation or total
	// call, or a store into an erased allocation's block: its world after
	// is its world before.
	erasedMember := func(m int32) bool {
		nd := &p.nodes[m]
		switch nd.Op {
		case "alloc", "call":
			return erased[root[m]]
		case "store":
			return len(nd.Kids) >= 4 && ptrOf[root[nd.Kids[1]]] != 0 && fresh[ptrOf[root[nd.Kids[1]]]-1]
		}
		return false
	}
	// special reports whether x is the world after an erased effect.
	special := func(x int32) bool {
		return isProj(x, 1) && (erased[root[p.nodes[x].Kids[0]]] || storeOf[root[p.nodes[x].Kids[0]]])
	}
	for {
		clear(ptrOf)
		for i := range n {
			if isProj(i, 0) && erased[root[p.nodes[i].Kids[0]]] {
				ptrOf[root[i]] = root[p.nodes[i].Kids[0]] + 1
			}
		}
		clear(storeOf)
		for i := range n {
			if p.nodes[i].Op == "store" && erasedMember(i) {
				storeOf[root[i]] = true
			}
		}
		for c := range n {
			never[c] = erased[c] || storeOf[c] || ptrOf[c] != 0
		}
		// Requirements: need[x] operand classes not yet in Y (-1: x never
		// qualifies), users[c] the nodes waiting for class c.
		clear(userCount)
		for x := range n {
			need[x], orNode[x] = 0, false
			nd := &p.nodes[x]
			switch {
			case never[root[x]]:
				need[x] = -1
			case special(x):
				orNode[x], need[x] = true, 1
				members(root[nd.Kids[0]], func(m int32) bool {
					if erasedMember(m) {
						userCount[root[p.nodes[m].Kids[0]]+1]++
					}
					return true
				})
			default:
				for j, k := range nd.Kids {
					if never[root[k]] {
						need[x] = -1
						break
					}
					if j == 1 && nd.Op == "mu" && len(nd.Kids) == 2 {
						continue // checked against X
					}
					need[x]++
				}
				if need[x] > 0 {
					for j, k := range nd.Kids {
						if j == 1 && nd.Op == "mu" && len(nd.Kids) == 2 {
							continue
						}
						userCount[root[k]+1]++
					}
				}
			}
		}
		for c := range n {
			userCount[c+1] += userCount[c]
		}
		users = make([]int32, userCount[n])
		fill := append([]int32(nil), userCount[:n]...)
		add := func(c, x int32) {
			users[fill[c]] = x
			fill[c]++
		}
		for x := range n {
			nd := &p.nodes[x]
			switch {
			case need[x] < 0:
			case orNode[x]:
				members(root[nd.Kids[0]], func(m int32) bool {
					if erasedMember(m) {
						add(root[p.nodes[m].Kids[0]], x)
					}
					return true
				})
			case need[x] > 0:
				for j, k := range nd.Kids {
					if j == 1 && nd.Op == "mu" && len(nd.Kids) == 2 {
						continue
					}
					add(root[k], x)
				}
			}
		}
		initial := append([]int32(nil), need...)
		for c := range n {
			inX[c] = root[c] == c && !never[c]
		}
		// νX. μY.
		for {
			copy(need, initial)
			clear(inY)
			clear(acc)
			queue = queue[:0]
			admissible := func(x int32) bool {
				nd := &p.nodes[x]
				return !(nd.Op == "mu" && len(nd.Kids) == 2 && !orNode[x] && !inX[root[nd.Kids[1]]])
			}
			for x := range n {
				if need[x] == 0 && admissible(x) {
					queue = append(queue, x)
				}
			}
			for len(queue) > 0 {
				x := queue[len(queue)-1]
				queue = queue[:len(queue)-1]
				acc[x] = true
				c := root[x]
				if inY[c] {
					continue
				}
				inY[c] = true
				for _, u := range users[userCount[c]:userCount[c+1]] {
					switch {
					case need[u] <= 0:
					case orNode[u]:
						need[u] = 0
						queue = append(queue, u)
					default:
						need[u]--
						if need[u] == 0 && admissible(u) {
							queue = append(queue, u)
						}
					}
				}
			}
			stable := true
			for c := range n {
				if inX[c] != inY[c] {
					stable = false
					inX[c] = inY[c]
				}
			}
			if stable {
				break
			}
		}
		ra, rb := root[a], root[b]
		if inY[ra] && inY[rb] {
			break
		}
		// Keep the allocations the roots need: those whose pointer, or an
		// effect on whose block, a class reachable from the roots outside
		// Free uses. A class one of whose members needs no such pointer
		// directly is blamed only through those members: the pointers its
		// other members use are not what keeps it out of Free (a loaded
		// word forwarded to a call's result needs the call, not the block
		// it was stored in). Only when that blames nothing is every member
		// blamed. Keeping more allocations than needed is always sound.
		blamed := false
		blame := func(c int32) {
			switch {
			case erased[c]:
				erased[c], blamed = false, true
			case ptrOf[c] != 0:
				erased[ptrOf[c]-1], blamed = false, true
			case storeOf[c]:
				members(c, func(m int32) bool {
					if erasedMember(m) {
						erased[ptrOf[root[p.nodes[m].Kids[1]]]-1], blamed = false, true
					}
					return true
				})
			}
		}
		kidsOf := func(x int32, kids []int32) []int32 {
			if !special(x) {
				return append(kids, p.nodes[x].Kids...)
			}
			members(root[p.nodes[x].Kids[0]], func(m int32) bool {
				if erasedMember(m) {
					kids = append(kids, p.nodes[m].Kids[0])
				}
				return true
			})
			return kids
		}
		needsPointer := func(kids []int32) bool {
			return slices.ContainsFunc(kids, func(k int32) bool { return never[root[k]] })
		}
		var kids []int32
		for _, precise := range [2]bool{true, false} {
			seen := make([]bool, n)
			stack := []int32{}
			for _, r := range [2]int32{ra, rb} {
				if !inY[r] && !seen[r] {
					seen[r] = true
					stack = append(stack, r)
				}
			}
			for len(stack) > 0 {
				c := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				indirect := false
				if precise {
					members(c, func(x int32) bool {
						indirect = !needsPointer(kidsOf(x, kids[:0]))
						return !indirect
					})
				}
				members(c, func(x int32) bool {
					kids = kidsOf(x, kids[:0])
					if indirect && needsPointer(kids) {
						return true
					}
					for _, k := range kids {
						kc := root[k]
						switch {
						case never[kc]:
							blame(kc)
						case !inY[kc] && !seen[kc]:
							seen[kc] = true
							stack = append(stack, kc)
						}
					}
					return true
				})
			}
			if blamed {
				break
			}
		}
		if !blamed {
			return nil, nil, 0, 0, false
		}
		found = false
		for c := range n {
			found = found || erased[c]
		}
		if !found {
			return nil, nil, 0, 0, false
		}
	}
	// The worlds after erased effects join the worlds before them.
	merged := make([]int32, n)
	for c := range merged {
		merged[c] = int32(c)
	}
	var mfind func(c int32) int32
	mfind = func(c int32) int32 {
		for merged[c] != c {
			merged[c] = merged[merged[c]]
			c = merged[c]
		}
		return c
	}
	for x := range n {
		if !acc[x] || !orNode[x] {
			continue
		}
		members(root[p.nodes[x].Kids[0]], func(m int32) bool {
			if w := root[p.nodes[m].Kids[0]]; erasedMember(m) && inY[w] {
				if u, v := mfind(root[x]), mfind(w); u != v {
					merged[max(u, v)] = min(u, v)
				}
			}
			return true
		})
	}
	newID := make([]int32, n)
	rep := make([]int32, n)
	for c := range rep {
		rep[c] = -1
	}
	count, kidCount := int32(0), 0
	for x := range n {
		newID[x] = -1
		if acc[x] && !orNode[x] {
			newID[x] = count
			count++
			kidCount += len(p.nodes[x].Kids)
			if c := mfind(root[x]); rep[c] < 0 {
				rep[c] = newID[x]
			}
		}
	}
	nodes = make([]Node, 0, count)
	arena := make([]int32, 0, kidCount)
	for x := range n {
		if newID[x] < 0 {
			continue
		}
		nd := &p.nodes[x]
		start := len(arena)
		for _, k := range nd.Kids {
			arena = append(arena, rep[mfind(root[k])])
		}
		nodes = append(nodes, Node{Op: nd.Op, Imm: nd.Imm, Text: nd.Text, Kids: arena[start:len(arena):len(arena)]})
		if r := rep[mfind(root[x])]; r != newID[x] {
			unions = append(unions, [2]int32{r, newID[x]})
		}
	}
	return nodes, unions, rep[mfind(root[a])], rep[mfind(root[b])], true
}
