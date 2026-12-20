package backend

import (
	"slices"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// bpfStackModule elaborates an eBPF test program: fill writes i·i (or
// i + n) to the words i < len of a linear array, so a read at a run-time
// index sees a value only memory holds.
func bpfStackModule(t *testing.T, main string) core.ModuleData {
	t.Helper()
	return bpfModule(t, `module example::stack where
  total fn fill (1 a : Array Int) (n : Int) (len : Int) (i : Int) : Array Int ! {alloc}
    decreases len - i
    = if len ≤ i then a else fill (array_set a i (n +% i *% i)) n len (i + 1)

`+main)
}

// bpfModule elaborates the eBPF test program src through the mid-end.
func bpfModule(t *testing.T, src string) core.ModuleData {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	// The mid-end makes the updates of the linear array in place.
	md, _, err = core.Midend(md)
	if err != nil {
		t.Fatal(err)
	}
	return md
}

// Two arrays read at run-time indices live in main's eBPF frame; every
// function's machine code is proved equal to its allocated MIR, the
// frame accesses lifted from the bounded sequences, and the bpf-stack
// claim re-checks.
func TestBPFStackArraysAreMachineProved(t *testing.T) {
	t.Parallel()
	md := bpfStackModule(t, `  total fn main (n : Int) : Int ! {alloc}
    = let a = fill (array_new 16 0) n 16 0 in
      let b = fill (array_new 8 0) (array_get a (n & 15)) 8 0 in
      array_get b (n & 7) +% array_get a 3
`)
	rep := emitProved(t, md, BPF, 0)
	if rep.FrameBlocks != 2 {
		t.Fatalf("%d blocks placed in frames, want 2", rep.FrameBlocks)
	}
}

// Two inlined loops fill a stack buffer from the frame and count its
// words in a histogram, and main's checked sum of the two reads shares
// the overflow trap with the histogram's increment. The proof of main's
// machine code reads that trap once per edge into it (splitsExit): as one
// exit its world is a gamma on whichever edge the predecessor order puts
// first, and the two orders agree only where the edges' conditions, one
// leaving the loop, are disjoint, which the prover cannot derive.
func TestBPFStackSharedTrapIsMachineProved(t *testing.T) {
	t.Parallel()
	md := bpfModule(t, `module example::xdp_flows where
  @[open] import std::bpf

  total fn window (c : XdpMd) (1 buf : Array Int) (off : Nat) (i : Nat) : Array Int ! {Bpf, alloc}
    decreases 8 - i
    = if 8 ≤ i then buf else window c (array_set buf i (xdpU8 c (off + i) & 255)) off (i + 1)

  total fn bits (buf : Array Int) (1 hist : Array Int) (i : Nat) : Array Int ! {alloc}
    decreases 8 - i
    = if 8 ≤ i then hist
      else let k = array_get buf i & 7 in bits buf (array_set hist k (array_get hist k + 1)) (i + 1)

  total fn main (c : XdpMd) : Int ! {Bpf, alloc}
    = let a = window c (array_new 8 0) 0 0 in
      let h = bits a (array_new 8 0) 0 in
      if array_get h 3 + array_get a 2 ≥ 9 then xdpDrop else xdpPass
`)
	if rep := emitProved(t, md, BPF, 0); rep.FrameBlocks != 2 {
		t.Fatalf("%d blocks placed in frames, want 2", rep.FrameBlocks)
	}
}

// mix stays a call of main's (testdata/bpf/xdp_mix.hi): it receives the
// address of main's buffer, indexes it and a histogram on its own stack
// at run-time indices, and may end the program with a failed bounds
// check. Both functions are machine-proved: the block accesses through
// the parameter, the frame address passed, the raise and the checked
// calls lift back, and the module-wide bpf-stack claims re-check.
func TestBPFStackAcrossCallsIsMachineProved(t *testing.T) {
	t.Parallel()
	md, _, err := core.Midend(loadTestdata(t, "bpf/xdp_mix.hi"))
	if err != nil {
		t.Fatal(err)
	}
	_, rep, err := Emit(md, hash.Hash{}, Options{Target: BPF, Opt: MaxOpt}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, gap := range rep.MachineDecoded {
		t.Errorf("%s not machine-proved: %s", gap.Function, gap.Reason)
	}
	if !slices.Contains(rep.MachineProved, "main") || !slices.Contains(rep.MachineProved, "mix$body") {
		t.Fatalf("machine-proved %v, want main and mix$body (mix not inlined)", rep.MachineProved)
	}
	if rep.FrameBlocks != 2 {
		t.Errorf("%d blocks placed in frames, want main's buffer and mix's histogram", rep.FrameBlocks)
	}
	if count := verifyClaims(t, &rep); count[relBPFStack] != 2 {
		t.Errorf("%d bpf-stack claims, want main's and mix's", count[relBPFStack])
	}
}

// score stays a call that main passes a 16-word and an 8-word array (17
// and 9 words with their lengths): its calls with the smaller one call a
// clone named for its block, every function is machine-proved, and the
// clone's bpf-stack claim re-checks against score's before text but not
// main's.
func TestBPFStackClonesPerBlockSize(t *testing.T) {
	t.Parallel()
	md := bpfStackModule(t, `  total fn nibbles (a : Array Int) (1 hist : Array Int) (i : Nat) : Array Int ! {alloc}
    decreases 8 - i
    = if 8 ≤ i then hist
      else let k = array_get a i & 15 in nibbles a (array_set hist k (array_get hist k + 1)) (i + 1)

  total fn rounds (a : Array Int) (hist : Array Int) (i : Nat) (s : Int) : Int
    decreases 8 - i
    = if 8 ≤ i then s
      else let x = array_get a i in
           rounds a hist (i + 1) ((s *% 31 +% x *% array_get a ((x +% s) & 7)) ^ array_get hist (x & 15))

  total fn score (a : Array Int) (s : Int) : Int ! {alloc}
    = rounds a (nibbles a (array_new 16 0) 0) 0 s

  total fn main (n : Int) : Int ! {alloc}
    = let a = fill (array_new 16 0) n 16 0 in
      let b = fill (array_new 8 0) (n +% 3) 8 0 in
      let s1 = score a n in
      let s2 = score b s1 in
      let s3 = score a s2 in
      let s4 = score b s3 in
      s4 +% array_get a 15
`)
	_, rep, err := Emit(md, hash.Hash{}, Options{Target: BPF, Opt: MaxOpt}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, gap := range rep.MachineDecoded {
		t.Errorf("%s not machine-proved: %s", gap.Function, gap.Reason)
	}
	slices.Sort(rep.MachineProved)
	if want := []string{"main", "score$body", "score$body$w9d1"}; !slices.Equal(rep.MachineProved, want) {
		t.Fatalf("machine-proved %v, want %v (score not inlined, cloned for the 9-word block)", rep.MachineProved, want)
	}
	if rep.FrameBlocks != 4 {
		t.Errorf("%d blocks placed in frames, want main's two arrays and each score's histogram", rep.FrameBlocks)
	}
	if count := verifyClaims(t, &rep); count[relBPFStack] != 3 {
		t.Errorf("%d bpf-stack claims, want main's, score's and its clone's", count[relBPFStack])
	}
	byFunction := map[string]PassValidation{}
	for _, v := range rep.Validation {
		if v.Pass == stageBPFStack {
			byFunction[v.Function] = v
		}
	}
	main, clone := byFunction["main"], byFunction["score$body$w9d1"]
	if clone.Before != byFunction["score$body"].Before {
		t.Fatalf("the clone's claim starts from %v, want score's before text", clone.Before)
	}
	if err := checkBPFStackPayload(main.Before, clone.After, clone.Proofs[0]); err == nil {
		t.Fatal("the clone proved a placement of main")
	}
}

// Blocks that cannot fit in an eBPF frame are a LimitError naming why: a
// block larger than the stack, blocks that together exceed it.
func TestBPFStackLimits(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, main string
		want       Capability
		message    string
	}{
		{"a block larger than the stack", `  total fn main (n : Int) : Int ! {alloc}
    = array_get (fill (array_new 100 0) n 100 0) (n & 63)
`, CapLargeFrames, "more than the 512 bytes"},
		{"blocks exceeding the stack together", `  total fn main (n : Int) : Int ! {alloc}
    = let a = fill (array_new 40 0) n 40 0 in
      let b = fill (array_new 40 0) (n +% 1) 40 0 in
      array_get a (n & 31) +% array_get b (n & 31)
`, CapLargeFrames, "656 bytes"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, _, err := Lower(bpfStackModule(t, tc.main), hash.Hash{}, Options{Target: BPF, Opt: MaxOpt}, testEngine(t))
			if c, ok := Limit(err); !ok || c != tc.want || !strings.Contains(err.Error(), tc.message) {
				t.Fatalf("got %v, want a %s limit mentioning %q", err, tc.want, tc.message)
			}
		})
	}
}

// The placement analysis leaves on the heap an array whose length is
// known only at run time, a block whose address is passed to a call, and one a loop allocates and its exit reads (each
// iteration's allocation would reuse the memory of the block read);
// a block built and read within each iteration is placed, and its claim
// re-checks while a tampered after text does not.
func TestBPFStackEscapeAndLifetime(t *testing.T) {
	t.Parallel()
	const header = "facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0\n"
	parse := func(text string) *Function {
		fn, err := ParseFunction("func \"f\" (int) -> int\n" + header + text)
		if err != nil {
			t.Fatal(err)
		}
		return fn
	}
	runtimeLength := parse("block \"entry\":\n  param v0 _ #0 _ _\n  alloc v1 v0 _ _ _\n  store _ v1 #0 v0 _\n" +
		"  load v3 v1 #0 _ _\n  ret v3\n")
	escapes := parse("block \"entry\":\n  param v0 _ #0 _ _\n  alloc v1 #2 _ _ _\n  store _ v1 #0 v0 _\n" +
		"  call v2 _ _ _ _ @\"g\" (v1)\n  load v3 v1 v0 _ _\n  ret v3\n")
	carried := parse("block \"entry\":\n  param v0 _ #0 _ _\n  br \"head\"\n" +
		"block \"head\":\n  phi v3 _ _ _ _ [\"entry\": #0, \"body\": v6]\n  alloc v1 #2 _ _ _\n  store _ v1 #0 v3 _\n" +
		"  store _ v1 #1 v3 _\n  if.lt v3 #4 \"body\" \"exit\"\n" +
		"block \"body\":\n  add v6 v3 #1 _ _\n  br \"head\"\n" +
		"block \"exit\":\n  load v7 v1 v0 _ _\n  ret v7\n")
	perIteration := parse("block \"entry\":\n  param v0 _ #0 _ _\n  br \"head\"\n" +
		"block \"head\":\n  phi v3 _ _ _ _ [\"entry\": #0, \"body\": v6]\n  phi v8 _ _ _ _ [\"entry\": #0, \"body\": v9]\n" +
		"  if.lt v3 #4 \"body\" \"exit\"\n" +
		"block \"body\":\n  alloc v4 #2 _ _ _\n  store _ v4 #0 v3 _\n  store _ v4 #1 v0 _\n  load v5 v4 v0 _ _\n" +
		"  add v9 v8 v5 _ _\n  add v6 v3 #1 _ _\n  br \"head\"\n" +
		"block \"exit\":\n  ret v8\n")
	for name, tc := range map[string]struct {
		fn  *Function
		why string
	}{"escapes": {escapes, "is passed to g"}, "carried": {carried, "outlives the loop iteration"},
		"run-time length": {runtimeLength, "known only at run time"}} {
		n, stays := placeBPFFrames(cloneFunction(tc.fn))
		if n != 0 || len(stays) == 0 || !strings.Contains(stays[0].why, tc.why) {
			t.Errorf("%s: %d placed, stays %+v; want the block left on the heap because it %s", name, n, stays, tc.why)
		}
	}
	after := cloneFunction(perIteration)
	if n, stays := placeBPFFrames(after); n != 1 || len(stays) != 0 || countOps(after, OpAlloc, OpLoad, OpStore) != 0 {
		t.Fatalf("per-iteration block: %d placed, stays %+v:\n%s", n, stays, after)
	}
	// The claim of a one-function module: its payload is the before text.
	payload := perIteration.appendText(nil)
	if err := checkBPFStackPayload(perIteration.Hash(), after.Hash(), payload); err != nil {
		t.Fatalf("placement not proved: %v\n%s", err, after)
	}
	tampered := cloneFunction(after)
	for bi := range tampered.Blocks {
		for ii := range tampered.Blocks[bi].Insts {
			if inst := &tampered.Blocks[bi].Insts[ii]; inst.Op == OpFrameLoad {
				inst.C = immediate(inst.C.Imm + 1) // a bound past the block
			}
		}
	}
	if checkBPFStackPayload(perIteration.Hash(), tampered.Hash(), payload) == nil {
		t.Fatal("a frame access past its block proved")
	}
}
