package backend

import (
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"golang.org/x/arch/arm64/arm64asm"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// mapLoopModule builds: src[k] = k (scalar), dst[k] = src[k] op c
// (canonical), then exits with Σ dst over n elements.
func mapLoopModule(n uint64, op Opcode, c uint64) *Module {
	r := func(id int) Value { return Value{Kind: VReg, ID: id} }
	imm := immediate
	blocks := []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpAlloc, Dst: r(1), A: imm(n + 1)},
			{Op: OpStore, A: r(1), B: imm(0), C: imm(n)},
			{Op: OpAdd, Dst: r(2), A: r(1), B: imm(8)}, // src
			{Op: OpAlloc, Dst: r(3), A: imm(n + 1)},
			{Op: OpStore, A: r(3), B: imm(0), C: imm(n)},
			{Op: OpAdd, Dst: r(4), A: r(3), B: imm(8)}, // dst
		}, Term: Term{Kind: TermBranch, Then: "init_head"}},
		{Label: "init_head", Insts: []Inst{{Op: OpPhi, Dst: r(5), Phi: []PhiArg{{Pred: "entry", Value: imm(0)}, {Pred: "init_body", Value: r(6)}}}},
			Term: Term{Kind: TermIf, Cmp: CondLt, A: r(5), B: imm(n), Then: "init_body", Else: "map_pre"}},
		{Label: "init_body", Insts: []Inst{
			{Op: OpStore, A: r(2), B: r(5), C: r(5)},
			{Op: OpAdd, Dst: r(6), A: r(5), B: imm(1)},
		}, Term: Term{Kind: TermBranch, Then: "init_head"}},
		{Label: "map_pre", Term: Term{Kind: TermBranch, Then: "map_head"}},
		{Label: "map_head", Insts: []Inst{{Op: OpPhi, Dst: r(7), Phi: []PhiArg{{Pred: "map_pre", Value: imm(0)}, {Pred: "map_body", Value: r(8)}}}},
			Term: Term{Kind: TermIf, Cmp: CondLt, A: r(7), B: imm(n), Then: "map_body", Else: "sum_pre"}},
		{Label: "map_body", Insts: []Inst{
			{Op: OpLoad, Dst: r(9), A: r(2), B: r(7)},
			{Op: op, Dst: r(10), A: r(9), B: imm(c)},
			{Op: OpStore, A: r(4), B: r(7), C: r(10)},
			{Op: OpAdd, Dst: r(8), A: r(7), B: imm(1)},
		}, Term: Term{Kind: TermBranch, Then: "map_head"}},
		{Label: "sum_pre", Term: Term{Kind: TermBranch, Then: "sum_head"}},
		{Label: "sum_head", Insts: []Inst{
			{Op: OpPhi, Dst: r(11), Phi: []PhiArg{{Pred: "sum_pre", Value: imm(0)}, {Pred: "sum_body", Value: r(12)}}},
			{Op: OpPhi, Dst: r(13), Phi: []PhiArg{{Pred: "sum_pre", Value: imm(0)}, {Pred: "sum_body", Value: r(14)}}},
		}, Term: Term{Kind: TermIf, Cmp: CondLt, A: r(11), B: imm(n), Then: "sum_body", Else: "done"}},
		{Label: "sum_body", Insts: []Inst{
			{Op: OpLoad, Dst: r(15), A: r(4), B: r(11)},
			{Op: OpAdd, Dst: r(14), A: r(13), B: r(15)},
			{Op: OpAdd, Dst: r(12), A: r(11), B: imm(1)},
		}, Term: Term{Kind: TermBranch, Then: "sum_head"}},
		{Label: "done", Term: Term{Kind: TermExit, Value: r(13)}},
	}
	return &Module{Entry: "main", Target: X86_64, Heap: true, Functions: []Function{{Name: "main", Blocks: blocks}}}
}

func TestVectorizedMapLoopsRun(t *testing.T) {
	cases := []struct {
		op   Opcode
		c    uint64
		want func(k uint64) uint64
	}{
		{OpAdd, 3, func(k uint64) uint64 { return k + 3 }},
		{OpXor, 5, func(k uint64) uint64 { return k ^ 5 }},
		{OpShl, 2, func(k uint64) uint64 { return k << 2 }},
	}
	// SSE2 (two lanes) and, when the host has it, AVX2 (four lanes).
	cpus := []Features{0}
	if hostX86Features(t).Has(FeatureAVX2) {
		cpus = append(cpus, featureSet(FeatureAVX2))
	}
	for _, cpu := range cpus {
		for _, n := range []uint64{0, 1, 5, 8, 11} {
			for _, tc := range cases {
				m := mapLoopModule(n, tc.op, tc.c)
				m.CPU = cpu
				var rep Report
				lanes := vectorLanes(X86_64, cpu)
				vectorized := vectorizeLoops(&m.Functions[0], X86_64, lanes, &rep)
				if n < uint64(lanes) {
					// A constant bound below one vector leaves the scalar loop
					// as the whole loop (rewriting it would restart the
					// counter at 0, and the loop would match again forever).
					if vectorized {
						t.Fatalf("cpu %s n=%d %s: vectorized %d loops below one vector", cpu, n, tc.op, rep.LoopsVectorized)
					}
				} else if !vectorized || rep.SIMDSynthesized != 1 {
					t.Fatalf("cpu %s n=%d %s: vectorized %d, synthesized %d", cpu, n, tc.op, rep.LoopsVectorized, rep.SIMDSynthesized)
				}
				if runtime.GOARCH != "amd64" {
					continue
				}
				if err := lowerFromSSA(m, &rep); err != nil {
					t.Fatal(err)
				}
				if _, err := Allocate(m, 2); err != nil {
					t.Fatal(err)
				}
				code, err := Encode(m)
				if err != nil {
					t.Fatal(err)
				}
				want := uint64(0)
				for k := uint64(0); k < n; k++ {
					want += tc.want(k)
				}
				if got := runX86(t, code); uint64(got) != want&0xff {
					t.Fatalf("cpu %s n=%d %s %d: exit %d, want %d", cpu, n, tc.op, tc.c, got, want&0xff)
				}
			}
		}
	}
}

// hostX86Features is the backend's view of the host CPU, empty off x86-64
// Linux.
func hostX86Features(t *testing.T) Features {
	t.Helper()
	if !runtimeIsX86Linux() {
		return 0
	}
	info, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		t.Fatal(err)
	}
	f, err := CPUInfoFeatures(X86_64, string(info))
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestSynthesisRejectsWrongPrograms(t *testing.T) {
	// mulhi(x, x) is not a polynomial, so no two-step program of lane
	// operations (add/sub/mul/and/or/xor/shl/sar) over x and a constant
	// computes it, on any target.
	for _, target := range []Target{X86_64, AArch64, WASM32} {
		m := mapLoopModule(4, OpMul, 0)
		body := &m.Functions[0].Blocks[5]
		body.Insts[1] = Inst{Op: OpMulHi, Dst: body.Insts[1].Dst, A: body.Insts[0].Dst, B: body.Insts[0].Dst}
		var rep Report
		vectorizeLoops(&m.Functions[0], target, 2, &rep)
		if rep.SIMDSynthesized != 0 {
			t.Fatalf("%s: synthesized a lane program for mulhi(x, x)", target)
		}
	}
}

// A loop the vectorizer matches only partway (a division in its body)
// keeps its text: the pass reports no change, so the header test it
// would canonicalize and the reduction it would commute stay as they
// were, and the per-pass records still chain to the pipeline's result.
func TestUnvectorizedLoopKeepsText(t *testing.T) {
	fn := witnessFunc(t, `func "f" (int, int) -> int`, `
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  br "head"
block "head":
  phi v2 _ _ _ _ ["entry": #0, "body": v5]
  phi v3 _ _ _ _ ["entry": #0, "body": v6]
  if.le v1 v2 "exit" "body"
block "body":
  load v4 v0 v2 _ _
  div v7 v4 #3 _ _
  add v5 v2 #1 _ _
  add v6 v7 v3 _ _
  br "head"
block "exit":
  ret v3
`)
	text := fn.appendText(nil)
	var rep Report
	if vectorizeLoops(fn, X86_64, 2, &rep) {
		t.Fatal("vectorized a loop with a division")
	}
	if got := fn.appendText(nil); string(got) != string(text) {
		t.Fatalf("unvectorized loop changed:\n%s", got)
	}
}

func TestVectorEncodingsDisassemble(t *testing.T) {
	for _, target := range []Target{AArch64, WASM32} {
		m := mapLoopModule(6, OpAdd, 3)
		m.Target = target
		var rep Report
		if !vectorizeLoops(&m.Functions[0], target, 2, &rep) {
			t.Fatalf("%s: not vectorized", target)
		}
		if err := lowerFromSSA(m, &rep); err != nil {
			t.Fatal(err)
		}
		if _, err := Allocate(m, 2); err != nil {
			t.Fatal(err)
		}
		if _, err := Encode(m); err != nil {
			t.Fatalf("%s: %v", target, err)
		}
	}
}

func TestVectorizedMapLoopsRunOnWasm(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node is not installed")
	}
	shim := filepath.Join(t.TempDir(), "run.js")
	if err := os.WriteFile(shim, []byte(`const fs = require('fs'); let code = 0;
WebAssembly.instantiate(fs.readFileSync(process.argv[2]), { wasi_snapshot_preview1: { proc_exit: (c) => { code = c; throw 0; } } })
  .then(({instance}) => { try { Object.values(instance.exports).find(v => typeof v === 'function')(); } catch (e) {} process.exit(code); });`), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, op := range []Opcode{OpAdd, OpSub, OpAnd, OpOr, OpXor, OpShl, OpSar} {
		const n, c = 7, 3
		m := mapLoopModule(n, op, c)
		m.Target = WASM32
		var rep Report
		if !vectorizeLoops(&m.Functions[0], WASM32, 2, &rep) || rep.SIMDSynthesized != 1 {
			t.Fatalf("%s: not synthesized", op)
		}
		if err := lowerFromSSA(m, &rep); err != nil {
			t.Fatal(err)
		}
		if _, err := Allocate(m, 2); err != nil {
			t.Fatal(err)
		}
		code, err := Encode(m)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "m.wasm")
		if err := os.WriteFile(path, code, 0o644); err != nil {
			t.Fatal(err)
		}
		err = exec.Command(node, shim, path).Run()
		got := 0
		if ee, ok := err.(*exec.ExitError); ok {
			got = ee.ExitCode()
		} else if err != nil {
			t.Fatal(err)
		}
		want := uint64(0)
		for k := uint64(0); k < n; k++ {
			v, _ := evalOp(op, k, c)
			want += v
		}
		if uint64(got) != want&0xff {
			t.Fatalf("%s: exit %d, want %d", op, got, want&0xff)
		}
	}
}

// Tail-recursive folds over arrays become loops whose accumulators the
// vectorizer reduces two lanes at a time (a sum, and an xor of shifted
// elements whose lane program is synthesized).
func TestReductionsVectorize(t *testing.T) {
	src, err := os.ReadFile("../../testdata/reduce.hi")
	if err != nil {
		t.Fatal(err)
	}
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	if md, _, err = core.Midend(md); err != nil {
		t.Fatal(err)
	}
	for _, target := range []Target{X86_64, AArch64, WASM32} {
		_, rep, err := Emit(md, hash.Hash{}, Options{Target: target, Opt: 2}, testEngine(t))
		if err != nil {
			t.Fatal(err)
		}
		// The zero fill of array_new, the sum and the xor fold.
		if rep.LoopsVectorized < 3 || rep.SIMDSynthesized < 1 {
			t.Fatalf("%s: %d loops vectorized, %d lane programs synthesized", target, rep.LoopsVectorized, rep.SIMDSynthesized)
		}
	}
}

// The NEON 64-bit lane multiply sequence decodes, with an independent
// disassembler, to the instructions it documents.
func TestNeonMul64Decodes(t *testing.T) {
	want := []string{"XTN V17.2S, V0.2D", "XTN V7.2S, V1.2D", "REV64 V16.4S, V1.4S", "MUL V16.4S, V16.4S, V0.4S",
		"UADDLP V16.2D, V16.4S", "SHL V16.2D, V16.2D, #32", "UMLAL V16.2D, V17.2S, V7.2S", "MOV V3.16B, V16.16B"}
	for i, w := range neonMul64(0, 1, 3) {
		inst, err := arm64asm.Decode(binary.LittleEndian.AppendUint32(nil, w))
		if err != nil {
			t.Fatalf("word %d %#08x: %v", i, w, err)
		}
		if got := inst.String(); got != want[i] {
			t.Errorf("word %d %#08x: %s, want %s", i, w, got, want[i])
		}
	}
}

// A vectorized loop over k < n is proved by strip mining only when the
// vector count is 0 for a negative n: n & −2 alone would make the scalar
// loop run from below n's rounded value, which the original never does.
func TestVectorizeProofNeedsNonnegativeCount(t *testing.T) {
	const header = "facts pure=true open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0\n"
	loop := func(pre, start, acc string) string {
		return "func \"f\" (int, int) -> int\n" + header +
			"block \"entry\":\n  param v0 _ #0 _ _\n  param v1 _ #1 _ _\n" + pre + "  br \"head\"\n" +
			"block \"head\":\n  phi v4 _ _ _ _ [\"entry\": " + start + ", \"body\": v5]\n" +
			"  phi v6 _ _ _ _ [\"entry\": " + acc + ", \"body\": v7]\n" +
			"  if.lt v4 v0 \"body\" \"exit\"\n" +
			"block \"body\":\n  load v8 v1 v4 _ _\n  add v7 v6 v8 _ _\n  add v5 v4 #1 _ _\n  br \"head\"\n" +
			"block \"exit\":\n  ret v6\n"
	}
	parse := func(text string) *Function {
		fn, err := ParseFunction(text)
		if err != nil {
			t.Fatal(err)
		}
		return fn
	}
	before := parse(loop("", "#0", "#7"))
	masked := parse(loop("  setlt v10 v0 #0 _ _\n  and v11 v0 #-2 _ _\n  select.ne v12 v10 #0 #0 v11\n"+
		"  vector v13 _ v1 _ v12 @\"reduce-add:\"\n  add v14 #7 v13 _ _\n", "v12", "v14"))
	unmasked := parse(loop("  and v12 v0 #-2 _ _\n  vector v13 _ v1 _ v12 @\"reduce-add:\"\n  add v14 #7 v13 _ _\n", "v12", "v14"))
	if _, ok := vectorProof(before, masked); !ok {
		t.Fatal("strip-mined reduction with a nonnegative count not proved")
	}
	if _, ok := vectorProof(before, unmasked); ok {
		t.Fatal("reduction proved with a count that is negative for a negative bound")
	}
}

// Two fill loops vectorized, then a join of three edges behind bounds
// checks that trap in one shared block: the join's arms' conditions
// read the arrays the loops wrote, so they differ in shape between the
// strip-mined and the vectorized function, and a chain sorted by them
// tests the arms in different orders. Gated by the branches that decide
// the join (valuegraph.go, gated), both build one gamma tree and the
// change proves; one storing another value on an arm does not, nor one
// taking the inner branch the other way.
func TestVectorizeProofGatesThreeWayJoin(t *testing.T) {
	const before = `func "f" (int) -> int
facts pure=false open=false effects=["alloc","shared"] slots={"alloc":0,"shared":1} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0
block "entry":
  param v4 _ #0 _ _
  alloc v6 #4 _ _ _
  store _ v6 #0 #3 _
  add v7 v6 #8 _ _
  br "loop_head"
block "loop_head":
  phi v8 _ _ _ _ ["entry": #0, "loop_body": v9]
  if.lt v8 #3 "loop_body" "loop_exit"
block "loop_body":
  store _ v7 v8 #0 _
  add v9 v8 #1 _ _
  br "loop_head"
block "loop_exit":
  load v10 v7 #-1 _ _
  if.lt #2 v10 "bounds_hi_ok" "bounds_hi_trap"
block "bounds_hi_ok":
  alloc v13 #4 _ _ _
  store _ v13 #0 #3 _
  add v14 v13 #8 _ _
  br "loop_head1"
block "bounds_hi_trap" cold:
  exit #70
block "loop_head1":
  phi v15 _ _ _ _ ["bounds_hi_ok": #0, "loop_body1": v16]
  if.lt v15 #3 "loop_body1" "loop_exit1"
block "loop_body1":
  store _ v14 v15 #0 _
  add v16 v15 #1 _ _
  br "loop_head1"
block "loop_exit1":
  load v17 v14 #-1 _ _
  if.lt #2 v17 "bounds_hi_ok1" "bounds_hi_trap"
block "bounds_hi_ok1":
  call v23 _ _ _ _ @"log$body" (v14 v4)
  if.lt v23 #0 "then" "join"
block "then":
  load v25 v14 #-1 _ _
  if.lt #1 v25 "bounds_hi_ok2" "bounds_hi_trap"
block "join":
  load v31 v14 #-1 _ _
  if.lt #0 v31 "bounds_hi_ok4" "bounds_hi_trap"
block "bounds_hi_ok2":
  atomic v26 _ _ _ _ @"add" (v14 #1 #1)
  addck v27 v26 #1 _ _
  if.gt v27 #0 "then1" "join"
block "then1":
  load v29 v14 #-1 _ _
  if.lt #0 v29 "bounds_hi_ok3" "bounds_hi_trap"
block "bounds_hi_ok3":
  atomic v30 _ _ _ _ @"set" (v14 #0 #1)
  br "join"
block "bounds_hi_ok4":
  atomic v32 _ _ _ _ @"get" (v14 #0)
  ret #0
`
	vectorized := strings.NewReplacer(
		"  add v7 v6 #8 _ _\n", "  add v7 v6 #8 _ _\n  vector _ v7 _ #0 #2 @\"fill:\"\n",
		"  add v14 v13 #8 _ _\n", "  add v14 v13 #8 _ _\n  vector _ v14 _ #0 #2 @\"fill:\"\n",
		`["entry": #0, "loop_body": v9]`, `["entry": #2, "loop_body": v9]`,
		`["bounds_hi_ok": #0, "loop_body1": v16]`, `["bounds_hi_ok": #2, "loop_body1": v16]`,
	).Replace(before)
	parse := func(text string) *Function {
		fn, err := ParseFunction(text)
		if err != nil {
			t.Fatal(err)
		}
		return fn
	}
	b := parse(before)
	if _, ok := vectorProof(b, parse(vectorized)); !ok {
		t.Fatal("vectorized fill loops before a three-way join not proved")
	}
	for name, bad := range map[string][2]string{
		"stored value": {`@"set" (v14 #0 #1)`, `@"set" (v14 #0 #2)`},
		"inner branch": {`if.gt v27 #0 "then1" "join"`, `if.le v27 #0 "then1" "join"`},
	} {
		changed := strings.Replace(vectorized, bad[0], bad[1], 1)
		if changed == vectorized {
			t.Fatalf("%s: not changed", name)
		}
		if _, ok := vectorProof(b, parse(changed)); ok {
			t.Errorf("vectorized fill loops proved with the %s changed", name)
		}
	}
}

// A fused map loop in the form vector-fuse generates — stage closures as
// parameters, a requires bounding the index by both arrays, the result
// built in place — vectorizes: the closures are known at the call, so
// their bodies run directly with no tag test; the precondition removes
// the bounds checks; the exit test is a compare-and-branch.
func TestFusedMapLoopVectorizes(t *testing.T) {
	src := []byte(`module t::fused where
  total fn ramp (1 a : Array Int) (n : Int) (i : Int) : Array Int
    decreases n - i
    = if i ≥ n then a else ramp (array_set a i (i *% 7 +% 1)) n (i + 1)

  total fn scaled (s2 : Int -> Int) (s1 : Int -> Int) (xs : Array Int) : Array Int
    = let n = array_len xs in scaledLoop s2 s1 xs n (array_new n 0) 0

  total fn scaledLoop (s2 : Int -> Int) (s1 : Int -> Int) (xs : Array Int) (n : Int) (1 d : Array Int) (i : Int) : Array Int
    requires 0 ≤ i ∧ n ≤ len(xs) ∧ n ≤ len(d)
    decreases n - i
    = if n ≤ i then d else (let v1 = s1 (array_get xs i) in (let v2 = s2 v1 in scaledLoop s2 s1 xs n (array_set d i v2) (i + 1)))

  total fn main (n : Int) : Int
    = let a = ramp (array_new n 0) n 0 in let s = scaled (fn (x : Int) => x +% 3) (fn (x : Int) => x *% 2) a in array_get s (n - 1)
`)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	if md, _, err = core.Midend(md); err != nil {
		t.Fatal(err)
	}
	mod, _, err := Lower(md, hash.Hash{}, Options{Target: X86_64, CPU: featureSet(FeatureAVX2), Opt: 4}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	var mapped bool
	for i := range mod.Functions {
		fn := &mod.Functions[i]
		for _, b := range fn.Blocks {
			for _, inst := range b.Insts {
				if inst.Op == OpVector && strings.HasPrefix(inst.Target, "map:") {
					mapped = true
				}
				if inst.Op == OpCall && strings.Contains(inst.Target, "apply%") {
					t.Fatalf("%s calls %s: the closure was not specialized", fn.Name, inst.Target)
				}
			}
		}
	}
	if !mapped {
		t.Fatal("the fused map loop was not vectorized")
	}
	for _, n := range []uint64{1, 6, 100} {
		res, err := Interpret(mod, []uint64{n}, 1<<20, nil)
		if err != nil {
			t.Fatal(err)
		}
		// s[n−1] = 2·(7(n−1) + 1) + 3.
		if want := 2*(7*(n-1)+1) + 3; res.Trapped || res.Exit&0xff != want&0xff {
			t.Fatalf("n=%d: exit %d (trapped %t), want %d", n, res.Exit, res.Trapped, want)
		}
	}
}

// An integer map over several loop invariants, ((x·3) ⊕ 0x55) + 7, is
// vectorized with its invariants in C and Args and computes the scalar
// loop's values, in the interpreter and natively (SSE2, AVX2).
func TestVectorizedMapWithInvariants(t *testing.T) {
	r := func(id int) Value { return Value{Kind: VReg, ID: id} }
	cpus := []Features{0}
	if hostX86Features(t).Has(FeatureAVX2) {
		cpus = append(cpus, featureSet(FeatureAVX2))
	}
	for _, cpu := range cpus {
		for _, n := range []uint64{4, 9, 64} {
			m := mapLoopModule(n, OpMul, 3)
			for bi := range m.Functions[0].Blocks {
				if b := &m.Functions[0].Blocks[bi]; b.Label == "map_body" {
					b.Insts = append(b.Insts[:2:2],
						Inst{Op: OpXor, Dst: r(16), A: r(10), B: immediate(0x55)},
						Inst{Op: OpAdd, Dst: r(17), A: r(16), B: immediate(7)},
						Inst{Op: OpStore, A: r(4), B: r(7), C: r(17)},
						Inst{Op: OpAdd, Dst: r(8), A: r(7), B: immediate(1)})
				}
			}
			m.CPU = cpu
			var rep Report
			if !vectorizeLoops(&m.Functions[0], X86_64, vectorLanes(X86_64, cpu), &rep) {
				t.Fatalf("cpu %s n=%d: not vectorized", cpu, n)
			}
			want := uint64(0)
			for k := range n {
				want += (k*3 ^ 0x55) + 7
			}
			got, err := Interpret(m, nil, 1<<22, nil)
			if err != nil || got.Exit != want {
				t.Fatalf("cpu %s n=%d: interpreted %d (%v), want %d", cpu, n, got.Exit, err, want)
			}
			if runtime.GOARCH != "amd64" {
				continue
			}
			if err := lowerFromSSA(m, &rep); err != nil {
				t.Fatal(err)
			}
			if _, err := Allocate(m, 2); err != nil {
				t.Fatal(err)
			}
			code, err := Encode(m)
			if err != nil {
				t.Fatal(err)
			}
			if got := runX86(t, code); uint64(got) != want&0xff {
				t.Fatalf("cpu %s n=%d: exit %d, want %d", cpu, n, got, want&0xff)
			}
		}
	}
}

// stridedReductionModule fills data[i] = 7i² + 3 over an n×n matrix,
// then exits with Σₖ data[16k + c]·data[k + 16c] for k < n, c = data[0] & 7:
// a column read at stride 16 from a register offset times a row read at
// unit stride from another.
func stridedReductionModule(n uint64) *Module {
	r := func(id int) Value { return Value{Kind: VReg, ID: id} }
	imm := immediate
	blocks := []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpAlloc, Dst: r(1), A: imm(n*n + 1)},
			{Op: OpStore, A: r(1), B: imm(0), C: imm(n * n)},
			{Op: OpAdd, Dst: r(2), A: r(1), B: imm(8)},
		}, Term: Term{Kind: TermBranch, Then: "init_head"}},
		{Label: "init_head", Insts: []Inst{{Op: OpPhi, Dst: r(5), Phi: []PhiArg{{Pred: "entry", Value: imm(0)}, {Pred: "init_body", Value: r(6)}}}},
			Term: Term{Kind: TermIf, Cmp: CondLt, A: r(5), B: imm(n * n), Then: "init_body", Else: "red_pre"}},
		{Label: "init_body", Insts: []Inst{
			{Op: OpMul, Dst: r(30), A: r(5), B: r(5)},
			{Op: OpMul, Dst: r(31), A: r(30), B: imm(7)},
			{Op: OpAdd, Dst: r(32), A: r(31), B: imm(3)},
			{Op: OpStore, A: r(2), B: r(5), C: r(32)},
			{Op: OpAdd, Dst: r(6), A: r(5), B: imm(1)},
		}, Term: Term{Kind: TermBranch, Then: "init_head"}},
		{Label: "red_pre", Insts: []Inst{
			{Op: OpLoad, Dst: r(40), A: r(2), B: imm(0)},
			{Op: OpAnd, Dst: r(41), A: r(40), B: imm(7)},
			{Op: OpShl, Dst: r(42), A: r(41), B: imm(4)},
		}, Term: Term{Kind: TermBranch, Then: "red_head"}},
		{Label: "red_head", Insts: []Inst{
			{Op: OpPhi, Dst: r(11), Phi: []PhiArg{{Pred: "red_pre", Value: imm(0)}, {Pred: "red_body", Value: r(12)}}},
			{Op: OpPhi, Dst: r(13), Phi: []PhiArg{{Pred: "red_pre", Value: imm(0)}, {Pred: "red_body", Value: r(14)}}},
		}, Term: Term{Kind: TermIf, Cmp: CondLt, A: r(11), B: imm(n), Then: "red_body", Else: "done"}},
		{Label: "red_body", Insts: []Inst{
			{Op: OpShl, Dst: r(15), A: r(11), B: imm(4)},
			{Op: OpAdd, Dst: r(16), A: r(15), B: r(41)},
			{Op: OpLoad, Dst: r(17), A: r(2), B: r(16)},
			{Op: OpAdd, Dst: r(18), A: r(11), B: r(42)},
			{Op: OpLoad, Dst: r(19), A: r(2), B: r(18)},
			{Op: OpMul, Dst: r(20), A: r(19), B: r(17)},
			{Op: OpAdd, Dst: r(14), A: r(13), B: r(20)},
			{Op: OpAdd, Dst: r(12), A: r(11), B: imm(1)},
		}, Term: Term{Kind: TermBranch, Then: "red_head"}},
		{Label: "done", Term: Term{Kind: TermExit, Value: r(13)}},
	}
	return &Module{Entry: "main", Target: X86_64, Heap: true, Functions: []Function{{Name: "main", Blocks: blocks}}}
}

// With AVX2 a reduction over a column (stride 16) and a row (offset)
// vectorizes into a strided OpVector whose strip-mining proof holds, and
// its gather (vpgatherqq, quadword indices: the dword-index form reads
// the wrong lanes) computes the scalar loop's sum.
func TestStridedReductionGathers(t *testing.T) {
	const n = 16
	data := func(i uint64) uint64 { return 7*i*i + 3 }
	c := data(0) & 7
	want := uint64(0)
	for k := uint64(0); k < n; k++ {
		want += data(16*k+c) * data(k+16*c)
	}
	cpu := featureSet(FeatureAVX2)
	m := stridedReductionModule(n)
	m.CPU = cpu
	var rep Report
	fn := &m.Functions[0]
	changed, err := runStage(stageVector, fn, m, &rep, func() bool { return vectorizeLoops(fn, X86_64, vectorLanes(X86_64, cpu), &rep) })
	if err != nil {
		t.Fatal(err)
	}
	if !changed || rep.ChangesRefused != 0 {
		t.Fatalf("strided reduction: changed %v, %d changes refused", changed, rep.ChangesRefused)
	}
	var target string
	for _, b := range m.Functions[0].Blocks {
		for _, in := range b.Insts {
			if in.Op == OpVector {
				target = in.Target
			}
		}
	}
	if !strings.HasPrefix(target, "reduce-add@1,16:") {
		t.Fatalf("vector program %q, want a reduction over a stride-16 y", target)
	}
	// The SSE2 encoder has no gather: the vectorizer keeps such loops scalar.
	sse := stridedReductionModule(n)
	if vectorizeLoops(&sse.Functions[0], X86_64, vectorLanes(X86_64, 0), &rep) {
		t.Fatal("strided reduction vectorized without AVX2")
	}
	if runtime.GOARCH != "amd64" || !hostX86Features(t).Has(FeatureAVX2) {
		return
	}
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	if _, err := Allocate(m, 2); err != nil {
		t.Fatal(err)
	}
	code, err := Encode(m)
	if err != nil {
		t.Fatal(err)
	}
	if got := runX86(t, code); uint64(got) != want&0xff {
		t.Fatalf("exit %d, want %d", got, want&0xff)
	}
}
