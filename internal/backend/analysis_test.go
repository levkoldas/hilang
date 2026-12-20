package backend

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

func emitErr(t *testing.T, src string) (Report, error) {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	if err := core.Check(m); err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	_, rep, err := Emit(md, hash.Hash{}, Options{Target: X86_64, Opt: 2}, testEngine(t))
	return rep, err
}

func TestConstantTimeAndAllocationChecks(t *testing.T) {
	const ct = "module t::ct where\n  total fn pick (k : Int) (a : Int) (b : Int) : Int\n    constant_time(k)\n    = %s\n  total fn main (n : Int) : Int\n    = pick n 3 4\n"
	// A branch on the secret is turned into a select. (Checked arms could
	// not be: each may trap only where its arm is taken.)
	if _, err := emitErr(t, strings.Replace(ct, "%s", "if k ≤ 0 then a +% 1 else b *% 3", 1)); err != nil {
		t.Fatalf("convertible secret branch rejected: %v", err)
	}
	// Division by a secret has data-dependent latency, and its zero-divisor
	// guard (choices.md C2) branches on the secret.
	if _, err := emitErr(t, strings.Replace(ct, "%s", "a / k", 1)); err == nil || !strings.Contains(err.Error(), "branch on a secret") {
		t.Fatalf("secret division accepted: %v", err)
	}
	// A boxed constructor allocates even though no row says alloc: the
	// kernel's allocation grade rejects the declared bound, before any
	// code is generated. Elaboration certifies the module's admission,
	// so it reports the rejection.
	const noAlloc = "module t::na where\n  data L where\n    Nil : L\n    Cons : Int -> L -> L\n  total fn head (xs : L) : Int\n    = match xs with\n      | Nil => 0\n      | Cons h t => h\n  total fn mk (n : Int) : Int\n    no_alloc\n    = head (Cons n Nil)\n  total fn main (n : Int) : Int\n    = mk n\n"
	if _, err := core.Elaborate([]byte(noAlloc), hash.Bytes([]byte(noAlloc))); err == nil || !strings.Contains(err.Error(), "no_alloc") {
		t.Fatalf("allocation in a no_alloc function accepted: %v", err)
	}
	// Cost grades: straight-line code is bounded, recursion is ω.
	rep, err := emitErr(t, "module t::g where\n  total fn f (n : Int) : Int\n    = if n ≤ 0 then 0 else f (n - 1)\n  total fn main (n : Int) : Int\n    = n * 3 + 1\n")
	if err != nil {
		t.Fatal(err)
	}
	if rep.Grades["main"] == "" || rep.Grades["main"] == "ω" {
		t.Fatalf("grades %v", rep.Grades)
	}
	// Size budgets are enforced on the encoded function.
	if _, err := emitErr(t, "module t::s where\n  @[size(4)]\n  total fn main (n : Int) : Int\n    = n * n + n * 7 - n / 3\n"); err == nil || !strings.Contains(err.Error(), "size budget") {
		t.Fatalf("size budget ignored: %v", err)
	}
}

func TestFlowCheckOnIR(t *testing.T) {
	r := func(id int) Value { return Value{Kind: VReg, ID: id} }
	fn := &Function{Name: "f", Params: make([]Class, 2), Facts: Facts{FlowSecret: []int{0}}, Blocks: []Block{{
		Label: "entry",
		Insts: []Inst{
			{Op: OpLoadParam, Dst: r(0), B: immediate(0)},
			{Op: OpLoadParam, Dst: r(1), B: immediate(1)},
			{Op: OpAdd, Dst: r(2), A: r(0), B: r(1)},
		},
		Term: Term{Kind: TermReturn, Value: r(2)},
	}}}
	if err := verifyFlow(fn); err == nil {
		t.Fatal("secret reached the result")
	}
	fn.Blocks[0].Term.Value = r(1)
	if err := verifyFlow(fn); err != nil {
		t.Fatalf("public result rejected: %v", err)
	}
}

func TestAtomicFences(t *testing.T) {
	fences := func(src string) (int, int) {
		t.Helper()
		m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
		if err != nil {
			t.Fatal(err)
		}
		md, err := core.Decode(m)
		if err != nil {
			t.Fatal(err)
		}
		md, _, err = core.Midend(md)
		if err != nil {
			t.Fatal(err)
		}
		_, rep, err := Emit(md, hash.Hash{}, Options{Target: X86_64, Opt: 2}, testEngine(t))
		if err != nil {
			t.Fatal(err)
		}
		return rep.FencesInserted, rep.FencesElided
	}
	const prog = "module t::at where\n  total fn peek (%s a : Array Int) : Int\n    = atomic { array_get a 0 }\n  total fn main (n : Int) : Int\n    = peek (array_new 3 0)\n"
	if in, el := fences(strings.Replace(prog, "%s ", "", 1)); in != 2 || el != 0 {
		t.Fatalf("shared array: %d fences inserted, %d elided", in, el)
	}
	if in, el := fences(strings.Replace(prog, "%s", "1", 1)); in != 0 || el != 1 {
		t.Fatalf("linear array: %d fences inserted, %d elided", in, el)
	}
}

// WCET: a loop with a constant trip count costs trips × iteration, a nest
// multiplies, and a loop bounded by a parameter is ω.
func TestWCETLoopBounds(t *testing.T) {
	r := func(id int) Value { return Value{Kind: VReg, ID: id} }
	// loop(bound, inner) counts k from 0 below bound; inner, when set, is
	// a nested loop counting j below 3 in the body.
	loop := func(bound Value, inner bool) *Function {
		blocks := []Block{
			{Label: "entry", Insts: []Inst{{Op: OpLoadParam, Dst: r(9), B: immediate(0)}}, Term: Term{Kind: TermBranch, Then: "head"}},
			{Label: "head", Insts: []Inst{{Op: OpPhi, Dst: r(1), Phi: []PhiArg{{Pred: "entry", Value: immediate(0)}, {Pred: "latch", Value: r(2)}}}},
				Term: Term{Kind: TermIf, Cmp: CondLt, A: r(1), B: bound, Then: "body", Else: "exit"}},
		}
		if inner {
			blocks = append(blocks,
				Block{Label: "body", Term: Term{Kind: TermBranch, Then: "ihead"}},
				Block{Label: "ihead", Insts: []Inst{{Op: OpPhi, Dst: r(3), Phi: []PhiArg{{Pred: "body", Value: immediate(0)}, {Pred: "ibody", Value: r(4)}}}},
					Term: Term{Kind: TermIf, Cmp: CondLt, A: r(3), B: immediate(3), Then: "ibody", Else: "latch"}},
				Block{Label: "ibody", Insts: []Inst{{Op: OpAdd, Dst: r(4), A: r(3), B: immediate(1)}}, Term: Term{Kind: TermBranch, Then: "ihead"}},
			)
		} else {
			blocks = append(blocks, Block{Label: "body", Term: Term{Kind: TermBranch, Then: "latch"}})
		}
		blocks = append(blocks,
			Block{Label: "latch", Insts: []Inst{{Op: OpAdd, Dst: r(2), A: r(1), B: immediate(1)}}, Term: Term{Kind: TermBranch, Then: "head"}},
			Block{Label: "exit", Term: Term{Kind: TermReturn, Value: r(1)}},
		)
		return &Function{Name: "f", Params: make([]Class, 1), Blocks: blocks}
	}
	cost := func(fn *Function) costBound {
		return gradeCosts(&Module{Functions: []Function{*fn}})["f"]
	}
	ten, twenty := cost(loop(immediate(10), false)), cost(loop(immediate(20), false))
	if ten.unbounded || twenty.unbounded || twenty.cycles <= ten.cycles {
		t.Fatalf("constant loops: 10 → %+v, 20 → %+v", ten, twenty)
	}
	// Each extra iteration costs the same: the bound is linear in the trip.
	if d1, d2 := twenty.cycles-ten.cycles, cost(loop(immediate(30), false)).cycles-twenty.cycles; d1 != d2 {
		t.Fatalf("not linear in the trip count: %d, %d", d1, d2)
	}
	if nest := cost(loop(immediate(10), true)); nest.unbounded || nest.cycles <= 3*ten.cycles {
		t.Fatalf("nest %+v vs single %+v", nest, ten)
	}
	if c := cost(loop(r(9), false)); !c.unbounded {
		t.Fatalf("parameter-bounded loop is bounded: %+v", c)
	}
}
