package backend

import "testing"

func memReg(id int) Value { return Value{Kind: VReg, ID: id} }

// writer is g(p): store p[0] = 1 — it writes its parameter's object.
func writer(name string) Function {
	return Function{Name: name, Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
		{Op: OpStore, A: memReg(0), B: immediate(0), C: immediate(1)},
	}, Term: Term{Kind: TermReturn, Value: immediate(0)}}}}
}

// indirect is h(p): (load p[0])[0] = 1 — it writes through a loaded pointer.
func indirect(name string) Function {
	return Function{Name: name, Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
		{Op: OpLoad, Dst: memReg(1), A: memReg(0), B: immediate(0)},
		{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(1)},
	}, Term: Term{Kind: TermReturn, Value: immediate(0)}}}}
}

// forwardsAcross builds f: a = alloc; b = alloc; a[0] = 5; between; load a[0]
// and reports whether the load became the stored 5.
func forwardsAcross(t *testing.T, between []Inst, callees ...Function) bool {
	t.Helper()
	insts := []Inst{
		{Op: OpAlloc, Dst: memReg(1), A: immediate(4)},
		{Op: OpAlloc, Dst: memReg(3), A: immediate(4)},
		{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(5)},
	}
	insts = append(insts, between...)
	insts = append(insts, Inst{Op: OpLoad, Dst: memReg(2), A: memReg(1), B: immediate(0)})
	m := &Module{Entry: "f", Functions: append([]Function{{Name: "f", Blocks: []Block{{Label: "entry", Insts: insts, Term: Term{Kind: TermReturn, Value: memReg(2)}}}}}, callees...)}
	var rep Report
	optimizeMemory(&m.Functions[0], computeModRef(m), &rep)
	last := m.Functions[0].Blocks[0].Insts[len(insts)-1]
	return last.Op == OpMov && last.A == immediate(5)
}

func TestMemoryForwardingAliasing(t *testing.T) {
	if !forwardsAcross(t, []Inst{{Op: OpStore, A: memReg(3), B: immediate(0), C: immediate(9)}}) {
		t.Fatal("a store to a distinct allocation blocked forwarding")
	}
	if forwardsAcross(t, []Inst{{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(9)}}) {
		t.Fatal("forwarded across a store to the same word")
	}
	if !forwardsAcross(t, []Inst{{Op: OpStore, A: memReg(1), B: immediate(1), C: immediate(9)}}) {
		t.Fatal("a store to another word of the object blocked forwarding")
	}
	// A pointer of unknown origin cannot reach an allocation whose address
	// never escaped, but can once it has been stored somewhere.
	unknownStore := Inst{Op: OpStore, A: memReg(7), B: immediate(0), C: immediate(9)}
	if !forwardsAcross(t, []Inst{{Op: OpLoad, Dst: memReg(7), A: memReg(3), B: immediate(0)}, unknownStore}) {
		t.Fatal("a store through an unknown pointer clobbered an unescaped allocation")
	}
	escape := Inst{Op: OpStore, A: memReg(3), B: immediate(1), C: memReg(1)}
	if forwardsAcross(t, []Inst{escape, {Op: OpLoad, Dst: memReg(7), A: memReg(3), B: immediate(1)}, unknownStore}) {
		t.Fatal("forwarded across a store through a pointer to an escaped allocation")
	}
}

func TestMemoryForwardingModRef(t *testing.T) {
	call := func(target string, arg Value) Inst {
		return Inst{Op: OpCall, Dst: memReg(4), Target: target, Args: []Value{arg}}
	}
	if forwardsAcross(t, []Inst{call("g", memReg(1))}, writer("g")) {
		t.Fatal("forwarded across a call that writes the argument")
	}
	if !forwardsAcross(t, []Inst{call("g", memReg(3))}, writer("g")) {
		t.Fatal("a call writing another object blocked forwarding")
	}
	if !forwardsAcross(t, []Inst{call("h", memReg(3))}, indirect("h")) {
		t.Fatal("an indirect writer clobbered an unescaped allocation")
	}
	escape := Inst{Op: OpStore, A: memReg(3), B: immediate(0), C: memReg(1)}
	if forwardsAcross(t, []Inst{escape, call("h", memReg(3))}, indirect("h")) {
		t.Fatal("forwarded across an indirect writer after the allocation escaped")
	}
	// Summaries compose through calls: k(p) = g(p) writes its parameter.
	k := Function{Name: "k", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
		{Op: OpCall, Dst: memReg(1), Target: "g", Args: []Value{memReg(0)}},
	}, Term: Term{Kind: TermReturn, Value: memReg(1)}}}}
	if forwardsAcross(t, []Inst{call("k", memReg(1))}, k, writer("g")) {
		t.Fatal("forwarded across a call whose callee writes the argument")
	}
}

// Across blocks: a diamond whose arms leave the word alone or store the same
// value still forwards; an arm storing another value does not.
func TestMemoryForwardingAcrossBlocks(t *testing.T) {
	build := func(left, right []Inst) *Function {
		return &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
			{Label: "entry", Insts: []Inst{
				{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
				{Op: OpAlloc, Dst: memReg(1), A: immediate(2)},
				{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(5)},
			}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: memReg(0), Then: "l", Else: "r"}},
			{Label: "l", Insts: left, Term: Term{Kind: TermBranch, Then: "j"}},
			{Label: "r", Insts: right, Term: Term{Kind: TermBranch, Then: "j"}},
			{Label: "j", Insts: []Inst{{Op: OpLoad, Dst: memReg(2), A: memReg(1), B: immediate(0)}},
				Term: Term{Kind: TermReturn, Value: memReg(2)}},
		}}
	}
	run := func(fn *Function) Inst {
		m := &Module{Entry: "f", Functions: []Function{*fn}}
		var rep Report
		optimizeMemory(&m.Functions[0], computeModRef(m), &rep)
		return m.Functions[0].Blocks[3].Insts[0]
	}
	store := func(v uint64) []Inst { return []Inst{{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(v)}} }
	if got := run(build(nil, nil)); got.Op != OpMov || got.A != immediate(5) {
		t.Fatalf("untouched diamond: %+v", got)
	}
	if got := run(build(store(7), store(7))); got.Op != OpMov || got.A != immediate(7) {
		t.Fatalf("equal stores in both arms: %+v", got)
	}
	if got := run(build(store(7), nil)); got.Op != OpLoad {
		t.Fatalf("one arm stores another value: %+v", got)
	}
}

func TestMemoryForwardingFindsFirstDominatingLoadAtCanonicalLocation(t *testing.T) {
	v := memReg
	load := func(dst, base int, index uint64) Inst {
		return Inst{Op: OpLoad, Dst: v(dst), A: v(base), B: immediate(index)}
	}
	f := &Function{Name: "f", Params: make([]Class, 2), Blocks: []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: v(0), B: immediate(0)},
			{Op: OpLoadParam, Dst: v(1), B: immediate(1)},
			{Op: OpAdd, Dst: v(2), A: v(1), B: immediate(8)},
		}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "left", Else: "right"}},
		{Label: "left", Insts: []Inst{load(3, 2, 0), load(4, 1, 1)}, Term: Term{Kind: TermBranch, Then: "join"}},
		{Label: "right", Insts: []Inst{load(5, 1, 1)}, Term: Term{Kind: TermBranch, Then: "join"}},
		{Label: "join", Insts: []Inst{load(6, 1, 1), load(7, 2, 0), load(8, 1, 1)},
			Term: Term{Kind: TermReturn, Value: v(8)}},
	}}
	var rep Report
	optimizeMemory(f, nil, &rep)
	for _, b := range f.Blocks[1:] {
		if got := b.Insts[0]; got.Op != OpLoad {
			t.Fatalf("%s: forwarded a load from a non-dominating branch: %+v", b.Label, got)
		}
		for _, in := range b.Insts[1:] {
			if in.Op != OpMov || in.A != b.Insts[0].Dst {
				t.Fatalf("%s: did not forward from the first dominating load: %+v", b.Label, in)
			}
		}
	}
}

func TestModRefPropagatesRecursiveCallResultOrigins(t *testing.T) {
	caller := func(name, target string) Function {
		return Function{Name: name, Params: make([]Class, 1), Blocks: []Block{{
			Label: "entry", Insts: []Inst{
				{Op: OpLoadParam, Dst: memReg(0), B: immediate(0)},
				{Op: OpCall, Target: target, Dst: memReg(1), Args: []Value{memReg(0)}},
			}, Term: Term{Kind: TermReturn, Value: immediate(0)},
		}}}
	}
	main, f, g := caller("main", "f"), caller("f", "g"), caller("g", "f")
	f.Blocks[0].Insts = append(f.Blocks[0].Insts, Inst{Op: OpStore, A: memReg(1), B: immediate(0), C: immediate(1)})
	g.Blocks[0].Term.Value = memReg(0)
	summaries := computeModRef(&Module{Functions: []Function{main, f, g}})
	for _, name := range []string{"main", "f", "g"} {
		s := summaries[name]
		if !s.modIndirect || !s.modParams[0] || !s.captures[0] {
			t.Fatalf("%s: recursive summary lost writes or captures: %+v", name, s)
		}
	}
}
