package backend

import (
	"strconv"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// evacModule elaborates src, runs the mid-end and lowers it through the
// backend's verified pipeline (Lower: the regions and reclamation checks,
// the build's reference-lowering proofs, opt 3).
func evacModule(t *testing.T, src string) (*Module, Report) {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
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
	mod, rep, err := Lower(md, hash.Bytes([]byte(src)), Options{Target: X86_64, Opt: 3}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	return mod, rep
}

// runEvac interprets m on arg and returns its result (the exit status)
// and the memory pages the run touched.
func runEvac(t *testing.T, m *Module, arg uint64) (uint64, int) {
	t.Helper()
	in := newInterpreter(m, []uint64{arg})
	got, err := runResult(in)
	if err != nil {
		t.Fatal(err)
	}
	return got.value, len(in.mem) + 1
}

// nativeEvac runs m as an x86-64 executable on arg, when the host is one.
func nativeEvac(t *testing.T, m *Module, arg uint64) (int, bool) {
	t.Helper()
	if !runtimeIsX86Linux() {
		return 0, false
	}
	var rep Report
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	if _, err := Allocate(m, 3); err != nil {
		t.Fatal(err)
	}
	if _, err := ValidateModule(m); err != nil {
		t.Fatal(err)
	}
	code, err := Encode(m)
	if err != nil {
		t.Fatal(err)
	}
	return runX86(t, code, strconv.FormatUint(arg, 10)), true
}

const evacListSrc = `module m where
  data L where
    Nil : L
    Cons : Int -> L -> L
  total fn build (n : Int) (acc : L) : L = if n ≤ 0 then acc else build (n - 1) (Cons n acc)
  total fn sum (xs : L) : Int
    = match xs with
      | Nil => 0
      | Cons h t => h + sum t
  total fn firstTwo (xs : L) : L
    = match xs with
      | Nil => Nil
      | Cons h t => match t with
        | Nil => Cons h Nil
        | Cons h2 u => Cons h (Cons h2 Nil)
  total fn step (k : Int) : L = region r where let l = firstTwo (build k Nil) in let u = drop r in l
  total fn loop (i : Int) (acc : Int) : Int = if i ≤ 0 then acc else loop (i - 1) (acc + sum (step 2000))
  total fn main (n : Int) : Int = loop n 0
`

// A region whose result is a list it allocated among much garbage ends by
// evacuating the result: the arena's high-water mark is one region's
// garbage plus the surviving copies, not the garbage of every iteration.
func TestRegionEvacuationBoundsArena(t *testing.T) {
	m, rep := evacModule(t, evacListSrc)
	if rep.RegionResets == 0 {
		t.Fatal("no region was reset")
	}
	for _, v := range rep.Validation {
		if strings.HasPrefix(v.Function, "hi%") && v.Pass == stageBuild && v.Unverified != "" {
			t.Errorf("%s: %s", v.Function, v.Unverified)
		}
	}
	const iterations = 200
	got, pages := runEvac(t, m, iterations)
	if want := uint64(iterations * 3 % 256); got&0xff != want {
		t.Fatalf("exit %d, want %d", got, want)
	}
	// One region's garbage: 2000 three-word cells (47 KiB, 12 pages), its
	// bitmap and the copies; without reclamation each iteration would
	// keep its 47 KiB (2300 pages over the run).
	if pages > 24 {
		t.Fatalf("the run touched %d arena pages: the regions' garbage was not reclaimed", pages)
	}
	if code, ok := nativeEvac(t, m, iterations); ok && code != int(iterations*3%256) {
		t.Fatalf("native exit %d, want %d", code, iterations*3%256)
	}
}

// Evacuation copies a shared object once: a tree whose two children are
// one node at every level, 2^60 paths deep, is copied in 60 cells.
func TestEvacuationPreservesSharing(t *testing.T) {
	src := `module m where
  data T where
    Leaf : Int -> T
    Node : T -> T -> T
  total fn dup (n : Int) (t : T) : T = if n ≤ 0 then t else let s = dup (n - 1) t in Node s s
  total fn depth (t : T) : Int
    = match t with
      | Leaf k => k
      | Node a b => 1 + depth b
  total fn grow (n : Int) : T = region r where let t = dup n (Leaf 7) in let u = drop r in t
  total fn main (n : Int) : Int = depth (grow n)
`
	m, _ := evacModule(t, src)
	got, pages := runEvac(t, m, 60)
	if got != 67 {
		t.Fatalf("exit %d, want 67", got)
	}
	if pages > 4 {
		t.Fatalf("the run touched %d arena pages: the shared tree was copied per path", pages)
	}
	if code, ok := nativeEvac(t, m, 60); ok && code != 67 {
		t.Fatalf("native exit %d, want 67", code)
	}
}

// Every layout's evacuation functions are their reference forms, and the
// layouts follow the data representations: arrays of lists, strings,
// pairs inside sums, trees, and none for closures.
func TestEvacuationRuntimeHasReferenceForms(t *testing.T) {
	src := `module m where
  data L where
    Nil : L
    Cons : Int -> L -> L
  data T where
    Leaf : Int -> T
    Node : T -> Int -> T -> T
  data Box where
    MkBox : L -> Box
  total fn mk (n : Int) : (L ** String) + Int = if n > 0 then inl (Nil, "x") else inr n
  total fn main (n : Int) : Int = n
`
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	layout, err := buildDataLayout(md)
	if err != nil {
		t.Fatal(err)
	}
	con := func(name string, args ...*core.Term) *core.Term {
		return &core.Term{Kind: core.KCon, Name: name, Args: args}
	}
	var mk *core.Term
	for i := range md.Decls {
		if md.Decls[i].Name == "mk" {
			mk = md.Decls[i].Result
		}
	}
	cases := []struct {
		ty  *core.Term
		key string
	}{
		{con("L"), "L"},
		{con("T"), "T"},
		{con("Box"), "L"}, // unboxed: the list itself
		{mk, "+[(,)[L,String],w]"},
		{con("Array", con("L")), "Array[L]"},
		{con("Array", con("String")), "Array[String]"},
		{con("Matrix"), "Matrix"},
		{con("Int"), "w"},
	}
	for _, c := range cases {
		s, ok := layout.evacShapeOf(c.ty)
		if !ok || s.key != c.key {
			t.Fatalf("%v: layout %v %v, want %s", c.ty, s, ok, c.key)
		}
	}
	fn := &core.Term{Kind: core.KPi, Binds: []*core.Binding{{Name: "x", Type: con("Int")}}, Args: []*core.Term{con("Int")}}
	if _, ok := layout.evacShapeOf(con("Array", fn)); ok {
		t.Fatal("an array of closures has a layout")
	}
	if spine := layout.evac["T"].spine(1); spine != 2 {
		t.Fatalf("a node's right child is field %d, want 2", spine)
	}
	for key, s := range layout.evac {
		if s.kind == evacWord {
			continue
		}
		for _, name := range []string{rtRegionPrefix + key, rtEvacPrefix + key} {
			built, ok := runtimeFunction(name, layout, false, X86_64)
			if !ok {
				t.Fatalf("%s: no runtime function", name)
			}
			ref, ok := refRuntimeFunction(name, layout, false, X86_64)
			if !ok {
				t.Fatalf("%s: no reference form", name)
			}
			if !provedByReference(&ref, &built) {
				t.Errorf("%s is not proved equal to its reference form", name)
			}
		}
	}
}

// The regions check accepts an evacuation as its region's exit and
// rejects a use of the region's memory after it; the reclamation checks
// count it as the region's reset.
func TestVerifyRegionsEvacuation(t *testing.T) {
	r := regValue
	region := func(after ...Inst) *Function {
		insts := []Inst{
			{Op: OpRegionEnter, Dst: r(0)},
			{Op: OpAlloc, Dst: r(1), A: immediate(2)},
			{Op: OpCall, Dst: r(2), Target: rtRegionPrefix + "L", Args: []Value{r(1), r(0)}},
		}
		return &Function{Name: "f", Blocks: []Block{{Label: "entry", Insts: append(insts, after...), Term: Term{Kind: TermReturn, Value: r(2)}}}}
	}
	fn := region(Inst{Op: OpLoad, Dst: r(3), A: r(2), B: immediate(0)})
	if _, err := verifyRegions(fn, nil); err != nil {
		t.Fatalf("a use of the evacuated copy: %v", err)
	}
	m := &Module{Functions: []Function{*fn, {Name: rtRegionPrefix + "L", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: immediate(0)}}}}}}
	if _, err := verifyReclaim(m, nil); err != nil {
		t.Fatalf("reclamation: %v", err)
	}
	bad := region(Inst{Op: OpLoad, Dst: r(3), A: r(1), B: immediate(0)})
	if _, err := verifyRegions(bad, nil); err == nil || !strings.Contains(err.Error(), "used after its exit") {
		t.Fatalf("a use of the region's object after its evacuation: %v", err)
	}
	twice := region(Inst{Op: OpRegionExit, A: r(0)})
	m.Functions[0] = *twice
	if _, err := verifyReclaim(m, nil); err == nil || !strings.Contains(err.Error(), "not open") {
		t.Fatalf("a reset after the evacuation: %v", err)
	}
}

// A region whose result is a closure evacuates it with what it captured:
// the closure's fields are typed by their values after
// defunctionalization, so the captured list is copied and the region's
// garbage reclaimed.
func TestEvacuationOfClosure(t *testing.T) {
	src := `module m where
  data L where
    Nil : L
    Cons : Int -> L -> L
  total fn build (n : Int) (acc : L) : L = if n ≤ 0 then acc else build (n - 1) (Cons n acc)
  total fn sum (xs : L) : Int
    = match xs with
      | Nil => 0
      | Cons h t => h + sum t
  total fn firstTwo (xs : L) : L
    = match xs with
      | Nil => Nil
      | Cons h t => match t with
        | Nil => Cons h Nil
        | Cons h2 u => Cons h (Cons h2 Nil)
  total fn adder (k : Int) : Int -> Int = region r where let l = firstTwo (build k Nil) in let u = drop r in fn (x : Int) => x + sum l
  total fn loop (i : Int) (acc : Int) : Int = if i ≤ 0 then acc else loop (i - 1) (acc + (adder 2000) i)
  total fn main (n : Int) : Int = loop n 0
`
	m, _ := evacModule(t, src)
	evacuates := false
	for i := range m.Functions {
		evacuates = evacuates || strings.HasPrefix(m.Functions[i].Name, rtRegionPrefix)
	}
	if !evacuates {
		t.Fatal("the closure's region is not evacuated")
	}
	const iterations = 100
	want := uint64(iterations*(iterations+1)/2+3*iterations) & 0xff
	got, pages := runEvac(t, m, iterations)
	if got&0xff != want {
		t.Fatalf("exit %d, want %d", got&0xff, want)
	}
	if pages > 24 {
		t.Fatalf("the run touched %d arena pages: the regions' garbage was not reclaimed", pages)
	}
	if code, ok := nativeEvac(t, m, iterations); ok && uint64(code) != want {
		t.Fatalf("native exit %d, want %d", code, want)
	}
}
