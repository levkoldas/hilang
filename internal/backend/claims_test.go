package backend

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"

	"hilang/internal/bv"
	"hilang/internal/cert"
	"hilang/internal/core"
	"hilang/internal/hash"
)

// verifyClaims re-checks every claim of rep's validation records through
// cert.ReflCert.Verify and counts them per relation.
func verifyClaims(t *testing.T, rep *Report) map[string]int {
	t.Helper()
	payloads := map[hash.Hash][]byte{}
	refl := cert.ReflCert{Version: 1, Pass: "claims"}
	count := map[string]int{}
	for _, v := range rep.Validation {
		for i, c := range v.Claims {
			payloads[c.Proof] = v.Proofs[i]
			refl.Claims = append(refl.Claims, c)
			count[c.Relation]++
		}
	}
	load := func(h hash.Hash) ([]byte, bool) { p, ok := payloads[h]; return p, ok }
	if err := refl.Verify(load, ClaimCheckers()); err != nil {
		t.Fatal(err)
	}
	return count
}

// TestOptimizerClaimsVerify checks that every proof claim the optimizer
// records for random programs re-checks independently.
func TestOptimizerClaimsVerify(t *testing.T) {
	var mu sync.Mutex
	total := map[string]int{}
	t.Run("seeds", func(t *testing.T) {
		for seed := 1; seed <= 40; seed++ {
			t.Run(fmt.Sprint(seed), func(t *testing.T) {
				t.Parallel()
				g := &programGen{r: rand.New(rand.NewPCG(uint64(seed), 99))}
				m, err := Build(g.module(), X86_64, archFeatures(X86_64), nil)
				if err != nil {
					t.Skipf("build: %v", err)
				}
				var rep Report
				if err := Optimize(m, 3, &rep, testEngine(t)); err != nil {
					t.Fatal(err)
				}
				counts := verifyClaims(t, &rep)
				mu.Lock()
				defer mu.Unlock()
				for r, n := range counts {
					total[r] += n
				}
			})
		}
	})
	if total["magic-division"] == 0 || total["ring"] == 0 {
		t.Fatalf("claims per relation %v", total)
	}
}

func TestLawsYieldRingClaims(t *testing.T) {
	src := "module t::d where\n" +
		"  @[law] theorem shrink (x : Int) : (x * 7) - (x * 5) = x + x := by { omega }\n" +
		"  total fn main (n : Int) : Int\n    = (n *% 7) -% (n *% 5)\n"
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	_, rep, err := Emit(md, hash.Hash{}, Options{Target: X86_64, Opt: 2}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	verifyClaims(t, &rep)
	x := bv.Var
	want := ruleClaim{relation: relRing,
		lhs: bv.Bin("sub", bv.Bin("mul", x(0), bv.Const(7)), bv.Bin("mul", x(0), bv.Const(5))).Encode(),
		rhs: bv.Bin("add", x(0), x(0)).Encode()}.payload()
	for _, v := range rep.Validation {
		for i, c := range v.Claims {
			if c.Relation == relRing && slices.Equal(v.Proofs[i], want) {
				return
			}
		}
	}
	t.Fatal("no ring claim for the law")
}

// TestPassesProvedSymbolically checks that the e-graph's rewrite of an
// acyclic integer function is proved per pass, not only tested.
func TestPassesProvedSymbolically(t *testing.T) {
	rep := emitSource(t, "module t::s where\n  total fn f (a : Int) (b : Int) : Int\n    = if a < b then a * 2 else b + b\n"+
		"  total fn main (n : Int) : Int\n    = f n 7\n")
	for _, v := range rep.Validation {
		if v.Pass != stageAegraph || v.Function != "f$body" {
			continue
		}
		for _, c := range v.Claims {
			if c.Relation == relRing || c.Relation == relBDD {
				verifyClaims(t, &rep)
				return
			}
		}
	}
	for _, v := range rep.Validation {
		t.Logf("%s %s %v", v.Pass, v.Function, v.Claims)
	}
	t.Fatal("no symbolic claim for f's aegraph stage")
}

// A checked operation exits with the overflow status where it overflows,
// so it is not the wrapping one: the symbolic outcomes differ exactly at
// the overflow.
func TestSymbolicCheckedOverflowIsAnExit(t *testing.T) {
	fn := func(op Opcode) *Function {
		return &Function{Name: "f", Params: make([]Class, 1), Blocks: []Block{{Label: "entry", Insts: []Inst{
			{Op: OpLoadParam, Dst: regValue(0), B: immediate(0)},
			{Op: op, Dst: regValue(1), A: regValue(0), B: immediate(1)},
		}, Term: Term{Kind: TermReturn, Value: regValue(1)}}}}
	}
	var checked, wrapping symbolicPair
	checked.kind, checked.value, checked.ok = symbolicOutcome(fn(OpAddChecked))
	wrapping.kind, wrapping.value, wrapping.ok = symbolicOutcome(fn(OpAdd))
	if !checked.ok || !wrapping.ok {
		t.Fatal("no symbolic outcome")
	}
	if _, ok := symbolicProof(checked, wrapping); ok {
		t.Fatal("checked add proved equal to wrapping add")
	}
	if _, ok := symbolicProof(checked, checked); !ok {
		t.Fatal("checked add not proved equal to itself")
	}
	for _, x := range []uint64{0, math.MaxInt64 - 1, math.MaxInt64, 1 << 63} {
		kind, value := bv.Eval(checked.kind, []uint64{x}), bv.Eval(checked.value, []uint64{x})
		if want := x == math.MaxInt64; (kind == 1) != want || want && value != overflowExitCode || !want && value != x+1 {
			t.Fatalf("%d: kind %d value %d", x, kind, value)
		}
	}
}

// Inlining is proved by expanding the call into the callee's outcome:
// no inlining is refused, and each records a symbolic claim.
func TestInliningProvedSymbolically(t *testing.T) {
	rep := emitSource(t, "module t::i where\n  total fn f (a : Int) (b : Int) : Int\n    = if a < b then a * 2 else b + b\n"+
		"  total fn main (n : Int) : Int\n    = f n 7\n")
	if rep.ChangesRefused != 0 {
		t.Fatalf("%d changes refused", rep.ChangesRefused)
	}
	inlined := 0
	for _, v := range rep.Validation {
		if v.Pass != stageInline {
			continue
		}
		for _, c := range v.Claims {
			if c.Relation == relRing || c.Relation == relBDD {
				inlined++
			}
		}
	}
	if inlined == 0 || rep.FunctionsInlined == 0 {
		t.Fatalf("no proved inlining (%d inlined)", rep.FunctionsInlined)
	}
	verifyClaims(t, &rep)
}
