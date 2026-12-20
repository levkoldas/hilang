package backend

import (
	"math/rand/v2"
	"strings"
	"testing"

	"hilang/internal/vg"
)

// sumLoopFunction returns Σ_{i<n} (i + bump) as a non-SSA counted loop;
// swap orders its blocks and registers differently.
func sumLoopFunction(bump uint64, swap bool) *Function {
	v := regValue
	i, s, n, t := 1, 2, 0, 3
	if swap {
		i, s, t = 7, 4, 9
	}
	body := Block{Label: "body", Insts: []Inst{
		{Op: OpAdd, Dst: v(t), A: v(i), B: immediate(bump)},
		{Op: OpAdd, Dst: v(s), A: v(s), B: v(t)},
		{Op: OpAdd, Dst: v(i), A: v(i), B: immediate(1)},
	}, Term: Term{Kind: TermBranch, Then: "loop"}}
	done := Block{Label: "done", Term: Term{Kind: TermReturn, Value: v(s)}}
	blocks := []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: v(n), B: immediate(0)},
			{Op: OpMov, Dst: v(i), A: immediate(0)},
			{Op: OpMov, Dst: v(s), A: immediate(0)},
		}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Term: Term{Kind: TermIf, Cmp: CondLt, A: v(i), B: v(n), Then: "body", Else: "done"}},
		body, done,
	}
	if swap {
		// Blocks reordered; i is incremented first, so the term is
		// i - 1 + bump.
		body.Insts = []Inst{
			{Op: OpAdd, Dst: v(i), A: v(i), B: immediate(1)},
			{Op: OpAdd, Dst: v(t), A: v(i), B: immediate(bump - 1)},
			{Op: OpAdd, Dst: v(s), A: v(t), B: v(s)},
		}
		blocks[2], blocks[3] = done, body
	}
	return &Function{Name: "f", Params: make([]Class, 1), Blocks: blocks}
}

func TestValueGraphProvesLoops(t *testing.T) {
	a, b := sumLoopFunction(0, false), sumLoopFunction(0, true)
	if c, ok := valueGraphProof(a, b, nil); !ok {
		t.Fatalf("equal loops not proved\n%s\n%s", a, b)
	} else {
		var rep Report
		v := PassValidation{Pass: "vg"}
		v.claim(c.relation, c.payload())
		rep.Validation = append(rep.Validation, v)
		verifyClaims(t, &rep)
	}
	if _, ok := valueGraphProof(a, sumLoopFunction(1, false), nil); ok {
		t.Fatal("Σi proved equal to Σ(i+1)")
	}
}

// TestValueGraphDropsNoTermination: deleting a loop that may not
// terminate is not proved.
func TestValueGraphKeepsTermination(t *testing.T) {
	v := regValue
	spin := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: v(0), B: immediate(0)}}, Term: Term{Kind: TermBranch, Then: "loop"}},
		{Label: "loop", Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "loop", Else: "done"}},
		{Label: "done", Term: Term{Kind: TermReturn, Value: immediate(5)}},
	}}
	ret := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: immediate(5)}}}}
	if _, ok := valueGraphProof(spin, ret, nil); ok {
		t.Fatal("a possibly infinite loop was proved removable")
	}
}

func TestValueGraphLiveInDoesNotHideLocalWrite(t *testing.T) {
	v := regValue
	load := Inst{Op: OpLoadParam, Dst: v(0), B: immediate(0)}
	body := []Inst{
		{Op: OpAdd, Dst: v(1), A: v(0), B: immediate(1)},
		{Op: OpAdd, Dst: v(0), A: v(0), B: immediate(2)},
		{Op: OpXor, Dst: v(0), A: v(0), B: v(1)},
	}
	ret := Term{Kind: TermReturn, Value: v(0)}
	a := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{load}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "work", Else: "work"}},
		{Label: "dead", Insts: []Inst{{Op: OpMov, Dst: v(0), A: immediate(42)}}, Term: Term{Kind: TermBranch, Then: "work"}},
		{Label: "work", Insts: body, Term: ret},
	}}
	b := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: append([]Inst{load}, body...), Term: ret},
	}}
	if _, ok := valueGraphProof(a, b, nil); !ok {
		t.Fatal("duplicate and unreachable edges changed the proved result")
	}
	b.Blocks[0].Insts[2].B = immediate(1)
	if _, ok := valueGraphProof(a, b, nil); ok {
		t.Fatal("proof ignored a write after the register's live-in was read")
	}
}

// TestPipelineValueGraphClaims counts the optimizer pipelines proved by
// value graphs over random programs and re-checks every claim.
func TestPipelineValueGraphClaims(t *testing.T) {
	proved := 0
	for seed := range 40 {
		g := &programGen{r: rand.New(rand.NewPCG(uint64(seed), 99))}
		m, err := Build(g.module(), X86_64, archFeatures(X86_64), nil)
		if err != nil {
			continue
		}
		var rep Report
		if err := Optimize(m, 3, &rep, testEngine(t)); err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
		for _, v := range rep.Validation {
			for _, c := range v.Claims {
				if v.Pass == stagePipeline && c.Relation == relValueGraph {
					proved++
				}
			}
		}
		verifyClaims(t, &rep)
	}
	t.Logf("%d pipelines proved by value graphs", proved)
	if proved < 10 {
		t.Fatalf("%d pipelines proved by value graphs, want ≥ 10", proved)
	}
}

func TestValueGraphRejectsIrreducible(t *testing.T) {
	v := regValue
	fn := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{
		{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: v(0), B: immediate(0)}}, Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "a", Else: "b"}},
		{Label: "a", Term: Term{Kind: TermIf, Cmp: CondNZ, A: v(0), Then: "b", Else: "done"}},
		{Label: "b", Term: Term{Kind: TermBranch, Then: "a"}},
		{Label: "done", Term: Term{Kind: TermReturn, Value: v(0)}},
	}}
	if _, ok := valueGraph(&vg.Graph{}, fn, nil); ok {
		t.Fatal("irreducible CFG accepted")
	}
}

// A load reads memory without changing it: a second load of the same
// address with no write between is the first one's value, and a load of
// another address is not.
func TestValueGraphForwardsRepeatedLoads(t *testing.T) {
	fn := func(second Inst) *Function {
		return &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
			{Op: OpLoad, Dst: regValue(1), A: regValue(0), B: immediate(0)},
			second,
			{Op: OpAdd, Dst: regValue(3), A: regValue(1), B: regValue(2)},
		}, Term: Term{Kind: TermReturn, Value: regValue(3)}}}}
	}
	reload := fn(Inst{Op: OpLoad, Dst: regValue(2), A: regValue(0), B: immediate(0)})
	if _, ok := valueGraphProof(reload, fn(Inst{Op: OpMov, Dst: regValue(2), A: regValue(1)}), nil); !ok {
		t.Fatal("repeated load not forwarded")
	}
	if _, ok := valueGraphProof(fn(Inst{Op: OpLoad, Dst: regValue(2), A: regValue(0), B: immediate(1)}), fn(Inst{Op: OpMov, Dst: regValue(2), A: regValue(1)}), nil); ok {
		t.Fatal("load of another address forwarded")
	}
	stored := &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
		{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
		{Op: OpLoad, Dst: regValue(1), A: regValue(0), B: immediate(0)},
		{Op: OpStore, A: regValue(0), B: immediate(0), C: immediate(9)},
		{Op: OpLoad, Dst: regValue(2), A: regValue(0), B: immediate(0)},
		{Op: OpAdd, Dst: regValue(3), A: regValue(1), B: regValue(2)},
	}, Term: Term{Kind: TermReturn, Value: regValue(3)}}}}
	forwarded := cloneFunction(stored)
	forwarded.Blocks[0].Insts[3] = Inst{Op: OpMov, Dst: regValue(2), A: regValue(1)}
	if _, ok := valueGraphProof(stored, forwarded, nil); ok {
		t.Fatal("load forwarded across a store")
	}
}

// The output flush before and after CFG simplification: the jump-only
// blocks after the lock loop and around the write loop are merged into
// their neighbours, so the join of the lock loop's two exits is
// dominated by the branch through a jump in one function and directly
// in the other. Both gate the join by that branch, and the change
// proves; the flush with its exit status changed does not.
func TestValueGraphGatesJoinThroughJumps(t *testing.T) {
	before, err := ParseFunction(flushBefore)
	if err != nil {
		t.Fatal(err)
	}
	after, err := ParseFunction(flushAfter)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := valueGraphProof(before, after, nil); !ok {
		t.Fatal("the output flush after CFG simplification not proved")
	}
	bad, err := ParseFunction(strings.Replace(flushAfter, "block \"hi%unlock.inl3.lock_wake\":\n  atomic v21 _ _ _ _ @\"set\" (v19 #0 #0)\n  sys v22 _ _ _ _ @\"futex_wake\" (v19)\n  ret #0", "block \"hi%unlock.inl3.lock_wake\":\n  atomic v21 _ _ _ _ @\"set\" (v19 #0 #0)\n  sys v22 _ _ _ _ @\"futex_wake\" (v19)\n  ret #1", 1))
	if err != nil {
		t.Fatal(err)
	}
	if bad.Hash() == after.Hash() {
		t.Fatal("the lock-wake return was not changed")
	}
	if _, ok := valueGraphProof(before, bad, nil); ok {
		t.Fatal("the output flush proved equal to one returning 1 after waking a waiter")
	}
}

const flushBefore = `func "hi%flush" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  br "hi%lock.inl1.entry"
block "hi%lock.inl1.entry":
  dataaddr v6 _ _ _ _ @"hi%outlock"
  atomic v7 _ _ _ _ @"cas" (v6 #0 #0 #1)
  if.eq v7 #0 "hi%lock.inl1.locked" "hi%lock.inl1.lock_wait.pre"
block "hi%lock.inl1.locked":
  br "entry.cont"
block "hi%lock.inl1.lock_wait":
  atomic v8 _ _ _ _ @"cas" (v6 #0 #1 #2)
  if.eq v8 #0 "hi%lock.inl1.lock_retry" "hi%lock.inl1.lock_sleep"
block "hi%lock.inl1.lock_sleep":
  sys v9 _ _ _ _ @"futex_wait" (v6 #2)
  br "hi%lock.inl1.lock_retry"
block "hi%lock.inl1.lock_retry":
  atomic v10 _ _ _ _ @"cas" (v6 #0 #0 #2)
  if.eq v10 #0 "hi%lock.inl1.locked" "hi%lock.inl1.lock_wait"
block "hi%lock.inl1.lock_wait.pre":
  br "hi%lock.inl1.lock_wait"
block "entry.cont":
  dataaddr v1 _ _ _ _ @"hi%stdout"
  load v2 v1 #0 _ _
  if.ne v2 #0 "pending" "flushed"
block "pending":
  add v3 v1 #8 _ _
  br "hi%writeAll.inl2.entry"
block "hi%writeAll.inl2.entry":
  br "hi%writeAll.inl2.write_head"
block "hi%writeAll.inl2.write_head":
  phi v14 _ _ _ _ ["hi%writeAll.inl2.entry": v3, "hi%writeAll.inl2.io_error_ok": v17]
  phi v15 _ _ _ _ ["hi%writeAll.inl2.entry": v2, "hi%writeAll.inl2.io_error_ok": v18]
  if.gt v15 #0 "hi%writeAll.inl2.write" "hi%writeAll.inl2.written"
block "hi%writeAll.inl2.write":
  sys v16 _ _ _ _ @"write" (#1 v14 v15)
  if.gt v16 #0 "hi%writeAll.inl2.io_error_ok" "hi%writeAll.inl2.io_error_trap"
block "hi%writeAll.inl2.written":
  br "pending.cont"
block "hi%writeAll.inl2.io_error_ok":
  add v17 v14 v16 _ _
  sub v18 v15 v16 _ _
  br "hi%writeAll.inl2.write_head"
block "hi%writeAll.inl2.io_error_trap" cold:
  exit #77
block "pending.cont":
  store _ v1 #0 #0 _
  br "flushed"
block "flushed":
  br "hi%unlock.inl3.entry"
block "hi%unlock.inl3.entry":
  dataaddr v19 _ _ _ _ @"hi%outlock"
  atomic v20 _ _ _ _ @"add" (v19 #0 #-1)
  if.eq v20 #1 "hi%unlock.inl3.unlocked" "hi%unlock.inl3.lock_wake"
block "hi%unlock.inl3.unlocked":
  br "flushed.cont"
block "hi%unlock.inl3.lock_wake":
  atomic v21 _ _ _ _ @"set" (v19 #0 #0)
  sys v22 _ _ _ _ @"futex_wake" (v19)
  br "flushed.cont"
block "flushed.cont":
  phi v23 _ _ _ _ ["hi%unlock.inl3.unlocked": #0, "hi%unlock.inl3.lock_wake": #0]
  ret #0
`

const flushAfter = `func "hi%flush" () -> int
facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  dataaddr v6 _ _ _ _ @"hi%outlock"
  atomic v7 _ _ _ _ @"cas" (v6 #0 #0 #1)
  if.eq v7 #0 "hi%lock.inl1.locked" "hi%lock.inl1.lock_wait.pre"
block "hi%lock.inl1.locked":
  dataaddr v1 _ _ _ _ @"hi%stdout"
  load v2 v1 #0 _ _
  if.ne v2 #0 "pending" "flushed"
block "hi%lock.inl1.lock_wait":
  atomic v8 _ _ _ _ @"cas" (v6 #0 #1 #2)
  if.eq v8 #0 "hi%lock.inl1.lock_retry" "hi%lock.inl1.lock_sleep"
block "hi%lock.inl1.lock_sleep":
  sys v9 _ _ _ _ @"futex_wait" (v6 #2)
  br "hi%lock.inl1.lock_retry"
block "hi%lock.inl1.lock_retry":
  atomic v10 _ _ _ _ @"cas" (v6 #0 #0 #2)
  if.eq v10 #0 "hi%lock.inl1.locked" "hi%lock.inl1.lock_wait"
block "hi%lock.inl1.lock_wait.pre":
  br "hi%lock.inl1.lock_wait"
block "pending":
  add v3 v1 #8 _ _
  br "hi%writeAll.inl2.write_head"
block "hi%writeAll.inl2.write_head":
  phi v14 _ _ _ _ ["pending": v3, "hi%writeAll.inl2.io_error_ok": v17]
  phi v15 _ _ _ _ ["pending": v2, "hi%writeAll.inl2.io_error_ok": v18]
  if.gt v15 #0 "hi%writeAll.inl2.write" "hi%writeAll.inl2.written"
block "hi%writeAll.inl2.write":
  sys v16 _ _ _ _ @"write" (#1 v14 v15)
  if.gt v16 #0 "hi%writeAll.inl2.io_error_ok" "hi%writeAll.inl2.io_error_trap"
block "hi%writeAll.inl2.written":
  store _ v1 #0 #0 _
  br "flushed"
block "hi%writeAll.inl2.io_error_ok":
  add v17 v14 v16 _ _
  sub v18 v15 v16 _ _
  br "hi%writeAll.inl2.write_head"
block "hi%writeAll.inl2.io_error_trap" cold:
  exit #77
block "flushed":
  dataaddr v19 _ _ _ _ @"hi%outlock"
  atomic v20 _ _ _ _ @"add" (v19 #0 #-1)
  if.eq v20 #1 "flushed.cont" "hi%unlock.inl3.lock_wake"
block "hi%unlock.inl3.lock_wake":
  atomic v21 _ _ _ _ @"set" (v19 #0 #0)
  sys v22 _ _ _ _ @"futex_wake" (v19)
  ret #0
block "flushed.cont":
  ret #0
`

// A digit loop accumulating n·c + d: llc multiplies by a constant with
// shifts and adds, and inside the loop the products meet the MIR's only
// structurally, so LLVM graphs build every product of one value by
// constants in one form. A different multiplier does not prove.
func TestLLVMGraphProductsByConstants(t *testing.T) {
	loop := func(step string) *Function {
		fn, err := ParseFunction(`func "main" () -> int
facts pure=true open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  argv v0 _ _ _ _
  load v2 v0 #2 _ _
  br "arg_digit"
block "arg_digit":
  phi v6 _ _ _ _ ["entry": #0, "more": v12]
  phi v7 _ _ _ _ ["entry": #0, "more": v11]
  loadb v8 v2 v6 _ _
  if.ne v8 #0 "more" "end"
block "more":
` + step + `
  add v11 v10 v8 _ _
  add v12 v6 #1 _ _
  br "arg_digit"
block "end":
  exit v7
`)
		if err != nil {
			t.Fatal(err)
		}
		return fn
	}
	proves := func(a, b *Function) bool {
		g := &vg.Graph{}
		ra, ok1 := valueGraphLLVM(g, a, false)
		rb, ok2 := valueGraphLLVM(g, b, false)
		return ok1 && ok2 && vg.Prove(g, ra, rb, vgBudget)
	}
	for _, c := range []struct{ mir, llc string }{
		{"  mul v10 v7 #3 _ _", "  shl v13 v7 #1 _ _\n  add v10 v13 v7 _ _"},
		{"  mul v10 v7 #10 _ _", "  shl v13 v7 #2 _ _\n  add v14 v13 v7 _ _\n  shl v10 v14 #1 _ _"},
		{"  mul v10 v7 #7 _ _", "  shl v13 v7 #3 _ _\n  sub v10 v13 v7 _ _"},
		{"  mul v10 v7 #24 _ _", "  shl v13 v7 #1 _ _\n  add v14 v13 v7 _ _\n  shl v10 v14 #3 _ _"},
		{"  add v10 v7 v7 _ _", "  shl v10 v7 #1 _ _"},
	} {
		if !proves(loop(c.mir), loop(c.llc)) {
			t.Errorf("%q not proved equal to %q in a loop", c.mir, c.llc)
		}
	}
	if proves(loop("  mul v10 v7 #3 _ _"), loop("  shl v13 v7 #1 _ _\n  add v10 v13 v13 _ _")) {
		t.Error("n·3 proved equal to n·4 in a loop")
	}
}
