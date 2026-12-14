package weakmem

import (
	"fmt"
	"sort"
	"strings"
)

// GenerateLitmus enumerates every two-thread litmus program in which each
// thread performs two accesses drawn from {st x 1, st y 1, ld x, ld y}
// with distinct load registers ("litmus-gen") — 4² × 4² = 256 programs,
// including the classic SB, MP, LB and coherence shapes.
func GenerateLitmus() [][][]Instr {
	ops := []Instr{{Op: "st", Loc: "x", Val: 1}, {Op: "st", Loc: "y", Val: 1}, {Op: "ld", Loc: "x"}, {Op: "ld", Loc: "y"}}
	var out [][][]Instr
	for _, a := range ops {
		for _, b := range ops {
			for _, c := range ops {
				for _, d := range ops {
					t0 := []Instr{a, b}
					t1 := []Instr{c, d}
					for i := range t0 {
						if t0[i].Op == "ld" {
							t0[i].Reg = fmt.Sprintf("r%d", i)
						}
					}
					for i := range t1 {
						if t1[i].Op == "ld" {
							t1[i].Reg = fmt.Sprintf("r%d", i+2)
						}
					}
					out = append(out, [][]Instr{t0, t1})
				}
			}
		}
	}
	return out
}

type event struct {
	t, i  int
	write bool
	loc   string
	val   int64
	reg   string
}

// Axiomatic computes outcomes from the axiomatic model (Alglave, Maranget
// & Tautschnig, TOPLAS 2014): enumerate candidate executions — a
// reads-from map (each read reads the initial value or some write to its
// location) and a coherence order per location — and keep those where
// SC: po ∪ rf ∪ co ∪ fr is acyclic; TSO: ppo ∪ rfe ∪ co ∪ fr is acyclic
// with ppo = po minus write→read pairs to different locations, together
// with SC-per-location (po-loc ∪ rf ∪ co ∪ fr acyclic).
func (g Program) Axiomatic(threads [][]Instr) map[string]bool {
	var evs []event
	for t, code := range threads {
		for i, in := range code {
			if in.Op == "fence" {
				continue
			}
			evs = append(evs, event{t, i, in.Op == "st", in.Loc, in.Val, in.Reg})
		}
	}
	// Index 0..len-1 are events; init writes are represented by -1.
	var reads []int
	writesTo := map[string][]int{}
	for i, e := range evs {
		if e.write {
			writesTo[e.loc] = append(writesTo[e.loc], i)
		} else {
			reads = append(reads, i)
		}
	}
	var locs []string
	for l := range writesTo {
		locs = append(locs, l)
	}
	sort.Strings(locs)
	fenceBetween := func(t, i, j int) bool {
		for k := i + 1; k < j; k++ {
			if threads[t][k].Op == "fence" {
				return true
			}
		}
		return false
	}
	outcomes := map[string]bool{}
	rf := make([]int, len(reads))
	var chooseRF func(k int)
	var chooseCO func(li int, co map[string][]int)
	check := func(co map[string][]int) {
		n := len(evs)
		adj := make([][]bool, n)
		for i := range adj {
			adj[i] = make([]bool, n)
		}
		perLoc := make([][]bool, n)
		for i := range perLoc {
			perLoc[i] = make([]bool, n)
		}
		add := func(m [][]bool, a, b int) {
			if a >= 0 && b >= 0 {
				m[a][b] = true
			}
		}
		for a, ea := range evs {
			for b, eb := range evs {
				if ea.t != eb.t || ea.i >= eb.i {
					continue
				}
				if ea.loc == eb.loc {
					add(perLoc, a, b)
				}
				preserved := true
				if g.Model == "tso" && ea.write && !eb.write && !fenceBetween(ea.t, ea.i, eb.i) {
					preserved = false
				}
				if preserved {
					add(adj, a, b)
				}
			}
		}
		pos := map[int]int{} // position of a write in its location's co
		for _, l := range locs {
			for i, w := range co[l] {
				pos[w] = i
				if i > 0 {
					add(adj, co[l][i-1], w)
					add(perLoc, co[l][i-1], w)
				}
			}
		}
		for k, r := range reads {
			w := rf[k]
			if w >= 0 {
				internal := evs[w].t == evs[r].t
				if g.Model == "sc" || !internal {
					add(adj, w, r)
				}
				add(perLoc, w, r)
			}
			// fr: r reads before every co-later write.
			for _, w2 := range co[evs[r].loc] {
				if w < 0 || pos[w2] > pos[w] {
					add(adj, r, w2)
					add(perLoc, r, w2)
				}
			}
		}
		if cyclic(adj) || cyclic(perLoc) {
			return
		}
		regs := map[string]int64{}
		for k, r := range reads {
			v := int64(0)
			if rf[k] >= 0 {
				v = evs[rf[k]].val
			}
			regs[g.Names[evs[r].t]+"."+evs[r].reg] = v
		}
		var ks []string
		for k := range regs {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		var parts []string
		for _, k := range ks {
			parts = append(parts, fmt.Sprintf("%s=%d", k, regs[k]))
		}
		outcomes[strings.Join(parts, " ")] = true
	}
	chooseCO = func(li int, co map[string][]int) {
		if li == len(locs) {
			check(co)
			return
		}
		ws := writesTo[locs[li]]
		perm := append([]int(nil), ws...)
		var rec func(k int)
		rec = func(k int) {
			if k == len(perm) {
				co[locs[li]] = append([]int(nil), perm...)
				chooseCO(li+1, co)
				return
			}
			for i := k; i < len(perm); i++ {
				perm[k], perm[i] = perm[i], perm[k]
				rec(k + 1)
				perm[k], perm[i] = perm[i], perm[k]
			}
		}
		rec(0)
	}
	chooseRF = func(k int) {
		if k == len(reads) {
			chooseCO(0, map[string][]int{})
			return
		}
		rf[k] = -1
		chooseRF(k + 1)
		for _, w := range writesTo[evs[reads[k]].loc] {
			rf[k] = w
			chooseRF(k + 1)
		}
	}
	chooseRF(0)
	return outcomes
}

func cyclic(adj [][]bool) bool {
	n := len(adj)
	state := make([]int, n)
	var dfs func(u int) bool
	dfs = func(u int) bool {
		state[u] = 1
		for v := range n {
			if adj[u][v] {
				if state[v] == 1 || (state[v] == 0 && dfs(v)) {
					return true
				}
			}
		}
		state[u] = 2
		return false
	}
	for u := range n {
		if state[u] == 0 && dfs(u) {
			return true
		}
	}
	return false
}

// CheckModel verifies the axiomatic model against the operational one on
// every generated litmus test ("memory-model-check"): the outcome sets
// must coincide (Owens et al. prove x86-TSO's two presentations
// equivalent; this checks our implementations of both agree).
func (g Program) CheckModel() (int, error) {
	tests := GenerateLitmus()
	names := g.Names
	if len(names) < 2 {
		names = []string{"T0", "T1"}
	}
	for i, th := range tests {
		p := Program{Decl: g.Decl, Model: g.Model, Threads: th, Names: names}
		op, _ := p.Outcomes(th)
		ax := p.Axiomatic(th)
		if fmt.Sprint(sorted(op)) != fmt.Sprint(sorted(ax)) {
			return 0, fmt.Errorf("weakmem: %s: test %d: operational %v vs axiomatic %v under %s", g.Decl, i, sorted(op), sorted(ax), g.Model)
		}
	}
	return len(tests), nil
}
