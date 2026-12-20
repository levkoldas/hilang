package backend

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"hilang/internal/hash"
)

const witnessFacts = "facts pure=false open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0\n"

func witnessFunc(t *testing.T, header, body string) *Function {
	t.Helper()
	fn, err := ParseFunction(header + "\n" + witnessFacts + strings.TrimPrefix(body, "\n"))
	if err != nil {
		t.Fatal(err)
	}
	return fn
}

// witnessRun runs pass on a copy of fn recording its witness and returns
// the result and the record.
func witnessRun(t *testing.T, fn *Function, pass func(*Function) bool) (*Function, *witnessLog) {
	t.Helper()
	after := cloneFunction(fn)
	after.startWitness()
	if !pass(after) {
		t.Fatalf("pass did not change\n%s", fn.appendText(nil))
	}
	return after, after.takeWitness()
}

// witnessAccepts checks the change of before into after under log, and
// replays the claim's payload as himanifest verify does.
func witnessAccepts(t *testing.T, before, after *Function, log *witnessLog, m *Module) bool {
	t.Helper()
	bt, at := before.appendText(nil), after.appendText(nil)
	c, ok := witnessProof(before, after, bt, at, log, nil, m)
	if !ok {
		return false
	}
	if err := checkWitnessPayload(hash.Bytes(bt), hash.Bytes(at), c.payload()); err != nil {
		t.Fatalf("payload replay: %v", err)
	}
	if err := checkWitnessPayload(hash.Bytes(at), hash.Bytes(bt), c.payload()); err == nil {
		t.Fatal("payload replayed against other digests")
	}
	return true
}

// witnessError is why the witness of log does not prove the change.
func witnessError(before, after *Function, log *witnessLog, m *Module) error {
	callees := map[string]*Function{}
	if m != nil {
		for i := range m.Functions {
			callees[m.Functions[i].Name] = &m.Functions[i]
		}
	}
	bx, err := expandSites(before, log.sites, callees)
	if err != nil {
		return err
	}
	w, ok := buildSimWitness(bx, after, log)
	if !ok {
		return errors.New("no witness")
	}
	return checkSimulation(bx, after, w, nil)
}

// mutate returns a copy of fn with edit applied to the instruction or
// terminator it selects.
func mutate(fn *Function, edit func(*Function)) *Function {
	out := cloneFunction(fn)
	edit(out)
	return out
}

func blockOf(fn *Function, label string) *Block {
	for i := range fn.Blocks {
		if fn.Blocks[i].Label == label {
			return &fn.Blocks[i]
		}
	}
	return nil
}

// forgeSimulation checks after against before under a witness forged
// from the one log yields.
func forgeSimulation(t *testing.T, before, after *Function, log *witnessLog, m *Module, forge func(*simWitness)) error {
	t.Helper()
	callees := map[string]*Function{}
	for _, s := range log.sites {
		for i := range m.Functions {
			if m.Functions[i].Name == s.callee {
				callees[s.callee] = &m.Functions[i]
			}
		}
	}
	bx, err := expandSites(before, log.sites, callees)
	if err != nil {
		return err
	}
	w, ok := buildSimWitness(bx, after, log)
	if !ok {
		t.Fatal("no witness")
	}
	// The candidate facts are refined first, as witnessProof does.
	if err := refineFacts(bx, after, w, nil); err != nil {
		t.Fatalf("the unforged witness fails: %v", err)
	}
	forge(w)
	return checkSimulation(bx, after, w, nil)
}

const witnessCallee = `
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  if.lt v0 v1 "small" "large"
block "small":
  store _ v0 #0 v1 _
  ret v0
block "large":
  sub v2 v0 v1 _ _
  ret v2
`

const witnessCaller = `
block "entry":
  param v0 _ #0 _ _
  br "head"
block "head":
  phi v4 _ _ _ _ ["entry": #0, "body": v6]
  phi v5 _ _ _ _ ["entry": v0, "body": v3]
  if.lt v4 #3 "body" "done"
block "body":
  call v1 _ _ _ _ @"h" (v5 #5)
  call v2 _ _ _ _ @"h" (v1 v0)
  add v3 v2 v1 _ _
  add v6 v4 #1 _ _
  br "head"
block "done":
  ret v5
`

func TestWitnessInline(t *testing.T) {
	m := &Module{Entry: "g", Functions: []Function{
		*witnessFunc(t, `func "g" (int) -> int`, witnessCaller),
		*witnessFunc(t, `func "h" (int, int) -> int`, witnessCallee),
	}}
	in := newInliner(m, callGraphSCCs(m), positionMap{})
	before := cloneFunction(&m.Functions[0])
	after, log := witnessRun(t, before, func(fn *Function) bool {
		callee := m.Functions[1]
		in.splice(fn, blockIndex(fn)["body"], 0, &callee)
		bi := blockIndex(fn)["body.cont"]
		in.splice(fn, bi, slices.IndexFunc(fn.Blocks[bi].Insts, func(in Inst) bool { return in.Op == OpCall }), &callee)
		return true
	})
	if len(log.sites) != 2 {
		t.Fatalf("sites %v", log.sites)
	}
	if !witnessAccepts(t, before, after, log, m) {
		t.Fatalf("inlining refused: %v\n%s", witnessError(before, after, log, m), after.appendText(nil))
	}
	// The second call's argument swapped: the inlined body computes
	// another value.
	bad := mutate(after, func(fn *Function) {
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				if in := &fn.Blocks[bi].Insts[ii]; in.Op == OpSub {
					in.A, in.B = in.B, in.A
					return
				}
			}
		}
	})
	if witnessAccepts(t, before, bad, log, m) {
		t.Fatal("mutated inlining accepted")
	}
	// A dropped store in the inlined body.
	bad = mutate(after, func(fn *Function) {
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			for ii := range b.Insts {
				if b.Insts[ii].Op == OpStore {
					b.Insts = append(b.Insts[:ii:ii], b.Insts[ii+1:]...)
					return
				}
			}
		}
	})
	if witnessAccepts(t, before, bad, log, m) {
		t.Fatal("inlining without the callee's store accepted")
	}
	// Forged witnesses: the loop's accumulator related to the parameter,
	// another call site, the continuation named as a callee block.
	if forgeSimulation(t, before, after, log, m, func(w *simWitness) { w.global[5] = regValue(0) }) == nil {
		t.Fatal("forged loop relation accepted")
	}
	forged := *log
	forged.sites = append([]inlineSite(nil), log.sites...)
	forged.sites[0].ordinal = 1
	if witnessAccepts(t, before, after, &forged, m) {
		t.Fatal("forged call site accepted")
	}
	forged.sites = append([]inlineSite(nil), log.sites...)
	forged.sites[0].cont = forged.sites[0].labels[1]
	if witnessAccepts(t, before, after, &forged, m) {
		t.Fatal("forged continuation accepted")
	}
}

// A callee whose highest registers are its parameters, inlined twice:
// the inlined code substitutes the parameters away, but the reference
// expansion copies them into registers, which the second call's
// registers must not reuse.
func TestWitnessInlineParameterRegisters(t *testing.T) {
	m := &Module{Entry: "g", Functions: []Function{
		*witnessFunc(t, `func "g" (int) -> int`, `
block "entry":
  param v0 _ #0 _ _
  call v1 _ _ _ _ @"h" (v0 #5)
  call v2 _ _ _ _ @"h" (v1 v0)
  ret v2
`),
		*witnessFunc(t, `func "h" (int, int) -> int`, `
block "entry":
  param v8 _ #0 _ _
  param v9 _ #1 _ _
  sub v0 v8 v9 _ _
  ret v0
`),
	}}
	in := newInliner(m, callGraphSCCs(m), positionMap{})
	before := cloneFunction(&m.Functions[0])
	after, log := witnessRun(t, before, func(fn *Function) bool {
		for range 2 {
			callee := m.Functions[1]
			bi := slices.IndexFunc(fn.Blocks, func(b Block) bool {
				return slices.ContainsFunc(b.Insts, func(in Inst) bool { return in.Op == OpCall })
			})
			in.splice(fn, bi, slices.IndexFunc(fn.Blocks[bi].Insts, func(in Inst) bool { return in.Op == OpCall }), &callee)
		}
		return true
	})
	if !witnessAccepts(t, before, after, log, m) {
		t.Fatalf("inlining refused: %v\n%s", witnessError(before, after, log, m), after.appendText(nil))
	}
	bad := mutate(after, func(fn *Function) {
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				if in := &fn.Blocks[bi].Insts[ii]; in.Op == OpSub {
					in.A, in.B = in.B, in.A
					return
				}
			}
		}
	})
	if witnessAccepts(t, before, bad, log, m) {
		t.Fatal("mutated inlining accepted")
	}
}

// forgeSync forges the partner of after's synchronization point at label.
func forgeSync(label, partner string) func(*simWitness) {
	return func(w *simWitness) {
		for i := range w.syncs {
			if w.syncs[i].after == label {
				w.syncs[i].before = partner
			}
		}
	}
}

func TestWitnessUnroll(t *testing.T) {
	before := witnessFunc(t, `func "u" (int) -> int`, `
block "entry":
  param v0 _ #0 _ _
  br "head"
block "head":
  phi v1 _ _ _ _ ["entry": #0, "body": v3]
  phi v2 _ _ _ _ ["entry": #0, "body": v4]
  if.lt v1 #3 "body" "done"
block "body":
  load v5 v0 v1 _ _
  add v4 v2 v5 _ _
  add v3 v1 #1 _ _
  br "head"
block "done":
  ret v2
`)
	after, log := witnessRun(t, before, func(fn *Function) bool { return unrollLoops(fn, &Report{}) })
	if !witnessAccepts(t, before, after, log, nil) {
		t.Fatalf("unrolling refused: %v\n%s", witnessError(before, after, log, nil), after.appendText(nil))
	}
	// The second peeled iteration adds the wrong element.
	bad := mutate(after, func(fn *Function) {
		for _, in := range blockOf(fn, "body.peel1").Insts {
			if in.Op == OpLoad {
				in.B = immediate(0)
				blockOf(fn, "body.peel1").Insts[0] = in
				return
			}
		}
	})
	if witnessAccepts(t, before, bad, log, nil) {
		t.Fatal("mutated unrolling accepted")
	}
	// The iterations' register maps exchanged, or a peeled header paired
	// with the loop body.
	if err := forgeSimulation(t, before, after, log, nil, func(w *simWitness) {
		w.maps[0], w.maps[1] = w.maps[1], w.maps[0]
	}); err == nil {
		t.Fatal("forged iteration maps accepted")
	}
	if err := forgeSimulation(t, before, after, log, nil, forgeSync("head.peel1", "body")); err == nil {
		t.Fatal("forged peeled header accepted")
	}
}

// A loop whose body joins two arms in a phi that takes a header phi on
// one side (pow's acc ← even ? acc : acc·base) is unrolled twice: the
// copy's join reads the first copy's value once renamed, so the result is
// SSA and its witness holds.
func TestWitnessUnrollTwice(t *testing.T) {
	before := witnessFunc(t, `func "p" (int, int) -> int`, `
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  br "head"
block "head":
  phi v2 _ _ _ _ ["entry": v1, "join": v8]
  phi v3 _ _ _ _ ["entry": #1, "join": v7]
  phi v4 _ _ _ _ ["entry": v0, "join": v9]
  if.gt v2 #0 "body" "done"
block "body":
  and v5 v2 #1 _ _
  if.nz v5 _ "odd" "join"
block "odd":
  mul v6 v3 v4 _ _
  br "join"
block "join":
  phi v7 _ _ _ _ ["body": v3, "odd": v6]
  sar v8 v2 #1 _ _
  mul v9 v4 v4 _ _
  br "head"
block "done":
  ret v3
`)
	after, log := witnessRun(t, before, func(fn *Function) bool { return unrollLoops(fn, &Report{}) })
	if err := verifySSA(after); err != nil {
		t.Fatalf("%v\n%s", err, after.appendText(nil))
	}
	if !witnessAccepts(t, before, after, log, nil) {
		t.Fatalf("unrolling refused: %v\n%s", witnessError(before, after, log, nil), after.appendText(nil))
	}
}

func TestWitnessCFG(t *testing.T) {
	before := witnessFunc(t, `func "c" (int, int) -> int`, `
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  br "head"
block "head":
  phi v2 _ _ _ _ ["entry": v1, "next": v7]
  if.eq v2 #0 "out" "test"
block "test":
  loadb v3 v0 v2 _ _
  if.eq v3 #32 "yes" "chk"
block "chk":
  if.eq v3 #9 "yes" "no"
block "yes":
  br "join"
block "no":
  br "join"
block "join":
  phi v4 _ _ _ _ ["yes": #1, "no": #0]
  if.nz v4 _ "next" "out2"
block "next":
  sub v7 v2 #1 _ _
  br "head"
block "out":
  ret #0
block "out2":
  ret v2
`)
	after, log := witnessRun(t, before, func(fn *Function) bool { return simplifyCFG(fn, &Report{}) })
	if blockOf(after, "yes") != nil || blockOf(after, "next") != nil {
		t.Fatalf("join not threaded\n%s", after.appendText(nil))
	}
	if !witnessAccepts(t, before, after, log, nil) {
		t.Fatalf("threading refused: %v\n%s", witnessError(before, after, log, nil), after.appendText(nil))
	}
	// A threaded edge that skips the second test.
	bad := mutate(after, func(fn *Function) {
		b := blockOf(fn, "test")
		b.Term.B = immediate(33)
	})
	if witnessAccepts(t, before, bad, log, nil) {
		t.Fatal("mutated threading accepted")
	}
	if err := forgeSimulation(t, before, after, log, nil, forgeSync("head", "test")); err == nil {
		t.Fatal("forged loop header accepted")
	}
}

func TestWitnessMemory(t *testing.T) {
	before := witnessFunc(t, `func "m" (int, int) -> int`, `
block "entry":
  param v0 _ #0 _ _
  param v1 _ #1 _ _
  br "head"
block "head":
  phi v2 _ _ _ _ ["entry": #0, "body": v6]
  phi v3 _ _ _ _ ["entry": #0, "body": v7]
  load v4 v0 #-1 _ _
  if.lt v2 v4 "body" "done"
block "body":
  load v5 v0 #-1 _ _
  store _ v1 v2 v5 _
  add v7 v3 v5 _ _
  add v6 v2 #1 _ _
  br "head"
block "done":
  ret v3
`)
	after, log := witnessRun(t, before, func(fn *Function) bool { return optimizeMemory(fn, nil, &Report{}) })
	if !witnessAccepts(t, before, after, log, nil) {
		t.Fatalf("forwarding refused: %v\n%s", witnessError(before, after, log, nil), after.appendText(nil))
	}
	// The load forwarded from the wrong value.
	bad := mutate(after, func(fn *Function) {
		b := blockOf(fn, "body")
		for ii := range b.Insts {
			if b.Insts[ii].Op == OpMov {
				b.Insts[ii].A = regValue(3)
			}
		}
	})
	if witnessAccepts(t, before, bad, log, nil) {
		t.Fatal("mutated forwarding accepted")
	}
	if err := forgeSimulation(t, before, after, log, nil, func(w *simWitness) {
		if w.global == nil {
			w.global = map[int]Value{}
		}
		w.global[3] = regValue(2)
	}); err == nil {
		t.Fatal("forged loop relation accepted")
	}
}

// TestWitnessFreshBlocks: two calls of a total allocating callee return
// distinct blocks, so merging them changes which blocks the result
// shares. Each obligation alone holds modulo the blocks its roots do not
// reach (vg's dead allocation erasure); the check proves them together.
func TestWitnessFreshBlocks(t *testing.T) {
	before := witnessFunc(t, `func "f" () -> int`, `
block "entry":
  call v0 _ _ _ _ @"two" (#0 #0)
  alloc v1 #2 _ _ _
  store _ v1 #0 v0 _
  call v2 _ _ _ _ @"two" (#0 #0)
  store _ v1 #1 v2 _
  ret v1
`)
	after := witnessFunc(t, `func "f" () -> int`, `
block "entry":
  call v0 _ _ _ _ @"two" (#0 #0)
  alloc v1 #2 _ _ _
  store _ v1 #0 v0 _
  store _ v1 #1 v0 _
  ret v1
`)
	calls := callSummaries{"two": {total: true}}
	w, ok := buildSimWitness(before, after, &witnessLog{})
	if !ok {
		t.Fatal("no witness")
	}
	if err := checkSimulation(before, after, w, calls); err == nil {
		t.Fatal("merged allocating calls accepted")
	}
}

// TestWitnessAtomicDataWord: a program's atomic access may publish
// another thread's write of a data symbol's word, so a load of the word
// past it is not the load before it — also at a constant displacement
// from the symbol. A word of a parameter's block is.
func TestWitnessAtomicDataWord(t *testing.T) {
	for _, tc := range []struct {
		name, base string
		accept     bool
	}{
		{"param", "  add v2 v0 #8 _ _\n", true},
		{"data", "  dataaddr v1 _ _ _ _ @\"sym\"\n  add v2 v1 #8 _ _\n", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := func(second string) string {
				return "\nblock \"entry\":\n  param v0 _ #0 _ _\n" + tc.base +
					"  load v3 v2 #0 _ _\n  atomic v4 _ _ _ _ @\"get\" (v0 #0)\n" + second +
					"  ret v6\n"
			}
			before := witnessFunc(t, `func "f" (int) -> int`, body("  load v5 v2 #0 _ _\n  add v6 v3 v5 _ _\n"))
			after := witnessFunc(t, `func "f" (int) -> int`, body("  add v6 v3 v3 _ _\n"))
			w, ok := buildSimWitness(before, after, &witnessLog{})
			if !ok {
				t.Fatal("no witness")
			}
			err := checkSimulation(before, after, w, nil)
			if tc.accept && err != nil {
				t.Fatalf("load past the atomic not forwarded: %v", err)
			}
			if !tc.accept && err == nil {
				t.Fatal("load of a data word forwarded past an atomic")
			}
		})
	}
}
