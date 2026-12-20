package backend

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// bpfCallChain is functions f0 → f1 → … → f(n−1), each with a frame of
// slot+8 bytes (no frame when slot < 0); f(n−1) calls back to f(back)
// when back ≥ 0.
func bpfCallChain(n, slot, back int) []Function {
	funcs := make([]Function, n)
	for i := range funcs {
		var insts []Inst
		if slot >= 0 {
			insts = append(insts, Inst{Op: OpMov, Dst: Value{Kind: StackSlot, ID: slot}, A: immediate(1)})
		}
		next := i + 1
		if i == n-1 {
			next = back
		}
		if next >= 0 {
			insts = append(insts, Inst{Op: OpCall, Dst: regValue(0), Target: fmt.Sprintf("f%d", next)})
		}
		funcs[i] = Function{Name: fmt.Sprintf("f%d", i), Blocks: []Block{{Label: "entry", Insts: insts, Term: Term{Kind: TermReturn, Value: immediate(0)}}}}
	}
	return funcs
}

// The Linux verifier's call rules are checked before encoding, each as
// the capability eBPF lacks: recursion, more than 8 frames, more than 512
// bytes of stack along a chain (frames rounded up to 32 bytes).
func TestCheckBPFCalls(t *testing.T) {
	// Two 256-byte frames and a frameless leaf, which counts 32 bytes.
	leaf := bpfCallChain(3, 248, -1)
	leaf[2].Blocks[0].Insts = nil
	for _, c := range []struct {
		name  string
		funcs []Function
		want  Capability
	}{
		{"8 frames", bpfCallChain(8, -1, -1), ""},
		{"9 frames", bpfCallChain(9, -1, -1), CapDeepCalls},
		{"self call", bpfCallChain(1, -1, 0), CapRecursion},
		{"mutual recursion", bpfCallChain(3, -1, 1), CapRecursion},
		{"2 × 256 bytes", bpfCallChain(2, 248, -1), ""},
		{"2 × 256 + 32 bytes", leaf, CapLargeFrames},
		{"3 × 160 bytes", bpfCallChain(3, 152, -1), ""},
		{"3 × 168 bytes rounded to 192", bpfCallChain(3, 160, -1), CapLargeFrames},
	} {
		err := checkBPFCalls(c.funcs, "f0")
		got, _ := Limit(err)
		if got != c.want || (c.want == "") != (err == nil) {
			t.Errorf("%s: %v, want capability %q", c.name, err, c.want)
		}
	}
}

// A refinement checked at the entry is quantifier-free, linear over the
// Int/Nat arguments and decidable in 128 bits; its constant is encoded in
// two's complement.
func TestEntryRefinement(t *testing.T) {
	args := map[string]int{"a": 0, "b": 1, "c": 2}
	lin := func(k int64, coeff map[string]int64) *core.LinExpr { return &core.LinExpr{Const: k, Coeff: coeff} }
	atom := func(l, r *core.LinExpr) *core.Formula {
		return &core.Formula{Kind: core.FormAtom, Comp: core.CompLe, Left: l, Right: r}
	}
	f, err := entryRefinement(atom(lin(0, map[string]int64{"v": 2}), lin(-3, map[string]int64{"b": 1})), "v", 0, args)
	if err != nil {
		t.Fatal(err)
	}
	want := entryFormula{kind: core.FormAtom, comp: core.CompLe, terms: []entryTerm{{0, 2}, {1, -1}}, k: [2]uint64{3, 0}}
	if fmt.Sprint(*f) != fmt.Sprint(want) {
		t.Errorf("2v ≤ b − 3 compiled to %+v, want %+v", *f, want)
	}
	if f, err = entryRefinement(atom(lin(5, nil), nil), "v", 0, args); err != nil || f.k != [2]uint64{5, 0} {
		t.Errorf("5 ≤ 0: %+v, %v", f, err)
	}
	if f, err = entryRefinement(atom(lin(-5, nil), nil), "v", 0, args); err != nil || f.k != [2]uint64{math.MaxUint64 - 4, math.MaxUint64} {
		t.Errorf("−5 ≤ 0: %+v, %v", f, err)
	}
	for name, bad := range map[string]*core.Formula{
		"quantified":         {Kind: core.FormForall, Var: "%0", Args: []*core.Formula{{Kind: core.FormTrue}}},
		"not an argument":    atom(lin(0, map[string]int64{"n": 1}), nil),
		"beyond 128 bits":    atom(lin(0, map[string]int64{"a": math.MaxInt64, "b": math.MaxInt64, "c": math.MaxInt64}), nil),
		"coefficient sum":    atom(lin(0, map[string]int64{"a": math.MaxInt64}), lin(0, map[string]int64{"a": math.MinInt64})),
		"applies a function": atom(&core.LinExpr{Terms: []*core.Term{{Kind: core.KVar, Name: "f"}}}, nil),
	} {
		if _, err := entryRefinement(bad, "v", 0, args); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// eBPF keeps proper tail calls although its verifier rejects every cycle
// of calls: self tail recursion becomes a loop and mutual tail recursion
// one function of loops (bpfTailCalls), at every optimization level, and
// every function is machine-proved. A non-tail call within a cycle stays
// recursion, the limit eBPF declares.
func TestBPFTailCallsBecomeJumps(t *testing.T) {
	t.Parallel()
	mod := func(main string) core.ModuleData {
		src := []byte(`module example::bpftail where
  partial fn even (n : Int) (k : Int) : Int = if n = 0 then k else odd (n -% 1) (k +% 1)
  partial fn odd (n : Int) (k : Int) : Int = if n = 0 then 0 -% k else even (n -% 1) (k +% 2)
  partial fn count (n : Int) (acc : Int) : Int = if n = 0 then acc else count (n -% 1) (acc +% n)
  partial fn checked (n : Int) (acc : Int) : Int = if n = 0 then acc else checked (n - 1) (acc + n)
  partial fn deep (n : Int) : Int = if n = 0 then 0 else 1 +% deep (n -% 1)

` + main)
		m, err := core.Elaborate(src, hash.Bytes(src))
		if err != nil {
			t.Fatal(err)
		}
		md, err := core.Decode(m)
		if err != nil {
			t.Fatal(err)
		}
		return md
	}
	// main's tail call of count stays a call: eBPF bounds the depth of
	// the acyclic calls. The loop of checked compares to trap on
	// overflow, which eBPF materializes by branches.
	for _, md := range []core.ModuleData{mod("  partial fn main (n : Int) : Int = even n 0 +% count n 0\n"), mod("  partial fn main (n : Int) : Int = count n 1\n"), mod("  partial fn main (n : Int) : Int = checked n 1\n")} {
		for _, opt := range []int{0, 1, 2} {
			_, rep, err := Emit(md, hash.Hash{}, Options{Target: BPF, Opt: opt}, testEngine(t))
			if err != nil {
				t.Fatalf("opt %d: %v", opt, err)
			}
			for _, gap := range rep.MachineDecoded {
				t.Errorf("opt %d: %s not machine-proved: %s", opt, gap.Function, gap.Reason)
			}
		}
	}
	_, _, err := Emit(mod("  partial fn main (n : Int) : Int = deep n\n"), hash.Hash{}, Options{Target: BPF, Opt: 0}, testEngine(t))
	var limit *LimitError
	if !errors.As(err, &limit) || limit.Capability != CapRecursion {
		t.Fatalf("non-tail recursion: %v, want the CapRecursion limit", err)
	}
}
