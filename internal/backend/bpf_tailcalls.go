package backend

import "fmt"

// eBPF has no tail jump between functions (bpf_tail_call replaces the
// whole program and is not a call), and its verifier rejects any cycle in
// the call graph. bpfTailCalls therefore keeps the language's guarantee
// (tailcalls.go) inside each function: a function f whose tail calls
// reach members of its own strongly connected component (itself for
// self recursion) gets a copy of the body of every member its tail calls
// reach transitively, each behind a header block whose phis are that
// member's parameters, and every such tail call becomes a jump to the
// callee's header. Self tail recursion becomes a loop, mutual tail
// recursion one function of loops; callers and signatures are
// unchanged. A call between members that is not a tail call is still
// recursion, which checkBPFCalls rejects (CapRecursion).
func bpfTailCalls(m *Module) error {
	index := make(map[string]int, len(m.Functions))
	for i := range m.Functions {
		index[m.Functions[i].Name] = i
	}
	scc := make([]int, len(m.Functions))
	for k, c := range callGraphSCCs(m) {
		for _, i := range c {
			scc[i] = k
		}
	}
	// tails[i]: the members of i's component that i tail-calls.
	tails := make([][]int, len(m.Functions))
	found := false
	for i := range m.Functions {
		fn := &m.Functions[i]
		if fn.Name == m.Entry {
			continue
		}
		for bi := range fn.Blocks {
			call := TailCall(&fn.Blocks[bi])
			if call == nil || call.Op != OpCall {
				continue
			}
			if j, ok := index[call.Target]; ok && j != index[m.Entry] && scc[j] == scc[i] && !containsInt(tails[i], j) {
				tails[i] = append(tails[i], j)
				found = true
			}
		}
	}
	if !found {
		return nil
	}
	orig := make([]*Function, len(m.Functions))
	for i := range m.Functions {
		orig[i] = cloneFunction(&m.Functions[i])
	}
	for i := range m.Functions {
		if len(tails[i]) == 0 {
			continue
		}
		// The members i's tail calls reach, i first.
		group := []int{i}
		for k := 0; k < len(group); k++ {
			for _, j := range tails[group[k]] {
				if !containsInt(group, j) {
					group = append(group, j)
				}
			}
		}
		merged, err := mergeBPFTailGroup(orig, group, index)
		if err != nil {
			return err
		}
		m.Functions[i] = *merged
	}
	return nil
}

func containsInt(s []int, x int) bool {
	for _, y := range s {
		if y == x {
			return true
		}
	}
	return false
}

// mergeBPFTailGroup is the function orig[group[0]] with the bodies of the
// members of group copied in, each behind a header of parameter phis,
// and the tail calls among them jumps to the headers. The first member's
// copy keeps its registers and labels; the entry block loads its
// parameters into the first header.
func mergeBPFTailGroup(orig []*Function, group []int, index map[string]int) (*Function, error) {
	f := cloneFunction(orig[group[0]])
	used := labelSet(f)
	unique := func(base string) string { return uniqueLabel(f, used, base) }
	slot := make(map[int]int, len(group)) // function index → position in group
	for k, g := range group {
		slot[g] = k
	}
	// Register offsets: the first member's registers are its own.
	offsets := make([]int, len(group))
	next := maxVReg(f) + 1
	for k := 1; k < len(group); k++ {
		offsets[k] = next
		next += maxVReg(orig[group[k]]) + 1
	}
	fresh := func() Value {
		v := regValue(next)
		next++
		return v
	}
	headers := make([]Block, len(group))
	params := make([][]Value, len(group))
	for k, g := range group {
		headers[k].Label = unique(orig[g].Name + ".tail")
		params[k] = make([]Value, len(orig[g].Params))
		for p := range params[k] {
			params[k][p] = fresh()
			headers[k].Insts = append(headers[k].Insts, Inst{Op: OpPhi, Dst: params[k][p]})
		}
	}
	entry := Block{Label: unique(f.Name + ".entry"), Term: Term{Kind: TermBranch, Then: headers[0].Label}}
	loaded := make([]Value, len(f.Params))
	for _, b := range f.Blocks {
		for _, inst := range b.Insts {
			if inst.Op == OpLoadParam && loaded[inst.B.Imm].Kind == NoValue {
				loaded[inst.B.Imm] = inst.Dst
				entry.Insts = append(entry.Insts, inst)
			}
		}
	}
	for p := range loaded {
		if loaded[p].Kind == NoValue {
			loaded[p] = fresh()
			entry.Insts = append(entry.Insts, Inst{Op: OpLoadParam, Dst: loaded[p], B: immediate(uint64(p))})
		}
		headers[0].Insts[p].Phi = append(headers[0].Insts[p].Phi, PhiArg{Pred: entry.Label, Value: loaded[p]})
	}
	out := []Block{entry}
	for k, g := range group {
		src := orig[g]
		param := map[int]Value{}
		for _, b := range src.Blocks {
			for _, inst := range b.Insts {
				if inst.Op == OpLoadParam {
					param[inst.Dst.ID] = params[k][inst.B.Imm]
				}
			}
		}
		mapValue := func(v Value) Value {
			if v.Kind != VReg {
				return v
			}
			if p, ok := param[v.ID]; ok {
				return p
			}
			return regValue(v.ID + offsets[k])
		}
		labels := make(map[string]string, len(src.Blocks))
		for _, b := range src.Blocks {
			if k == 0 {
				labels[b.Label] = b.Label
			} else {
				labels[b.Label] = unique(src.Name + ".tail." + b.Label)
			}
		}
		// The copy's debug scope: a member's body is an inlined call of
		// it, its parameters bound to its header's phis.
		scope, base := int32(0), int32(0)
		if k > 0 {
			if src.src.name != "" {
				bind := make([]binding, len(src.src.params))
				for p := range bind {
					if p < len(params[k]) {
						bind[p].v = params[k][p]
					}
				}
				f.inlines = append(f.inlines, inlineScope{src: src.src, params: bind})
				scope = int32(len(f.inlines))
			}
			base = int32(len(f.inlines))
			for _, sc := range src.inlines {
				bind := make([]binding, len(sc.params))
				for p, b := range sc.params {
					bind[p].v = mapValue(b.v)
				}
				parent := scope
				if sc.parent != 0 {
					parent = base + sc.parent
				}
				f.inlines = append(f.inlines, inlineScope{parent: parent, src: sc.src, call: sc.call, params: bind})
			}
		}
		headers[k].Term = Term{Kind: TermBranch, Then: labels[src.Blocks[0].Label]}
		out = append(out, headers[k])
		for bi := range src.Blocks {
			b := &src.Blocks[bi]
			nb := Block{Label: labels[b.Label], Cold: b.Cold, Hot: b.Hot}
			insts := b.Insts
			call := TailCall(b)
			h, jump := -1, false
			if call != nil && call.Op == OpCall {
				if j, ok := index[call.Target]; ok {
					h, jump = slot[j]
				}
			}
			if jump {
				insts = insts[:len(insts)-1]
			}
			for _, inst := range insts {
				if inst.Op == OpLoadParam {
					continue
				}
				inst.Dst = mapValue(inst.Dst)
				inst.A, inst.B, inst.C, inst.D = mapValue(inst.A), mapValue(inst.B), mapValue(inst.C), mapValue(inst.D)
				if inst.Args != nil {
					args := make([]Value, len(inst.Args))
					for a, v := range inst.Args {
						args[a] = mapValue(v)
					}
					inst.Args = args
				}
				if inst.Phi != nil {
					phi := make([]PhiArg, len(inst.Phi))
					for a, arg := range inst.Phi {
						phi[a] = PhiArg{Pred: labels[arg.Pred], Value: mapValue(arg.Value)}
					}
					inst.Phi = phi
				}
				if k > 0 {
					if inst.scope == 0 {
						inst.scope = scope
					} else {
						inst.scope += base
					}
				}
				nb.Insts = append(nb.Insts, inst)
			}
			if jump {
				callee := orig[group[h]]
				if len(call.Args) != len(callee.Params) {
					return nil, fmt.Errorf("backend: bpf: %s/%s: the tail call of %s passes %d arguments for %d parameters", src.Name, b.Label, callee.Name, len(call.Args), len(callee.Params))
				}
				for p, v := range call.Args {
					headers[h].Insts[p].Phi = append(headers[h].Insts[p].Phi, PhiArg{Pred: nb.Label, Value: mapValue(v)})
				}
				nb.Term = Term{Kind: TermBranch, Then: headers[h].Label}
			} else {
				t := b.Term
				t.A, t.B, t.Value = mapValue(t.A), mapValue(t.B), mapValue(t.Value)
				if t.Then != "" {
					t.Then = labels[t.Then]
				}
				if t.Else != "" {
					t.Else = labels[t.Else]
				}
				nb.Term = t
			}
			out = append(out, nb)
		}
	}
	// The headers' phis gained their arguments after the headers were
	// placed: place them again.
	for k := range headers {
		for bi := range out {
			if out[bi].Label == headers[k].Label {
				out[bi] = headers[k]
			}
		}
	}
	f.Blocks = out
	removeUnreachableBlocks(f)
	checkBindings(f)
	return f, nil
}
