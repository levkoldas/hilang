package backend

import (
	"maps"
	"strings"
	"testing"

	"hilang/internal/vg"
)

// summaryModule parses functions given as "name pure|impure body…".
func summaryModule(t *testing.T, fns ...string) *Module {
	t.Helper()
	m := &Module{}
	for _, text := range fns {
		name, rest, _ := strings.Cut(text, "\n")
		fields := strings.Fields(name)
		header := "func \"" + fields[0] + "\" (int, int) -> int\nfacts pure=" + fields[1] +
			" open=false effects=[] slots={} const=_ cold=[] secret=[] flowsecret=[] noalloc=false size=0\nblock \"entry\":\n" +
			"  param v0 _ #0 _ _\n  param v1 _ #1 _ _\n"
		fn, err := ParseFunction(header + rest)
		if err != nil {
			t.Fatalf("%s: %v", fields[0], err)
		}
		m.Functions = append(m.Functions, *fn)
	}
	return m
}

func TestCallSummaries(t *testing.T) {
	m := summaryModule(t,
		// Writes its second parameter's block in place.
		"set1 true\n  store _ v1 #0 v0 _\n  ret v0\n",
		// Writes through a pointer it loaded: any block.
		"deep false\n  load v2 v0 #0 _ _\n  store _ v2 #0 v1 _\n  ret v0\n",
		// Reads only: a value of its arguments and memory.
		"get true\n  load v2 v0 v1 _ _\n  ret v2\n",
		// Arithmetic only, recursive: a value of its arguments.
		"arith true\n  add v2 v0 v1 _ _\n  call v3 _ _ _ _ @\"arith\" (v2 v1)\n  ret v3\n",
		// May exit: no value.
		"trap true\n  if.eq v0 #0 \"t\" \"f\"\nblock \"t\":\n  exit #70\nblock \"f\":\n  ret v0\n",
		// Allocates: no value.
		"box true\n  alloc v2 #1 _ _ _\n  ret v2\n",
		// Passes its first parameter to set1's written one.
		"via false\n  call v2 _ _ _ _ @\"set1\" (v1 v0)\n  ret v2\n",
		// Calls a function outside the module: anything.
		"ext true\n  call v2 _ _ _ _ @\"elsewhere\" (v0)\n  ret v2\n",
		// An effect row that is not empty: no value, writes nothing.
		"impure false\n  add v2 v0 v1 _ _\n  ret v2\n",
		// Flushes through a function outside the module and writes its
		// first parameter's block only on its way to exit: the caller
		// sees neither, as the call does not return.
		"flushexit false\n  if.eq v0 #0 \"t\" \"f\"\nblock \"t\":\n  call v2 _ _ _ _ @\"elsewhere\" (v0)\n  store _ v0 #0 v1 _\n  exit #74\nblock \"f\":\n  ret v0\n",
		// The same write on a path that may still return counts.
		"maybeexit false\n  store _ v0 #0 v1 _\n  if.eq v1 #0 \"t\" \"f\"\nblock \"t\":\n  exit #74\nblock \"f\":\n  ret v0\n",
		// A loop that may return before an exit: its writes count.
		"loopexit false\n  br \"h\"\nblock \"h\":\n  store _ v0 #0 v1 _\n  if.eq v1 #0 \"h\" \"x\"\nblock \"x\":\n  if.eq v0 #0 \"out\" \"e\"\nblock \"out\":\n  ret v0\nblock \"e\":\n  exit #1\n",
		// Spills to its frame at a variable index, which exits outside
		// the frame block: writes nothing the caller sees, not total.
		"spill true\n  framestore _ v0 #16 v1 #2\n  ret v1\n",
		// Stores into its second parameter's block at a variable index,
		// which exits outside the block's words.
		"bstore true\n  blockstore _ v0 v1 v0 #2\n  ret v0\n",
		// Returns its second parameter or a constant as its first is
		// zero: the condition is not retained.
		"pick true\n  select v2 v0 _ v1 #0\n  ret v2\n",
	)
	cs := computeCallSummaries(m)
	want := map[string]callSummary{
		"set1":      {writes: 2, total: true, retains: 1},
		"deep":      {any: true, retains: 3},
		"get":       {value: true, reads: true, total: true},
		"arith":     {value: true, total: true},
		"trap":      {retains: 1},
		"box":       {total: true},
		"via":       {writes: 1, retains: 2},
		"ext":       {any: true, retains: 1},
		"impure":    {retains: 3},
		"flushexit": {retains: 3},
		"maybeexit": {writes: 1, retains: 3},
		"loopexit":  {writes: 1, retains: 3},
		"spill":     {retains: 2},
		"bstore":    {writes: 2, retains: 1},
		"pick":      {value: true, total: true, retains: 2},
	}
	for name, w := range want {
		if got := cs[name]; got != w {
			t.Errorf("%s: summary %s, want %s", name, got, w)
		}
	}
	if err := checkCallSummaries(m, cs); err != nil {
		t.Fatal(err)
	}
	// A declared summary that leaves out a write, or claims a value or a
	// total callee that is not one, fails the check.
	for _, tc := range []struct {
		name  string
		wrong callSummary
	}{
		{"set1", callSummary{writes: 1}},
		{"via", callSummary{}},
		{"trap", callSummary{value: true}},
		{"get", callSummary{value: true}},
		{"deep", callSummary{writes: 3}},
		{"maybeexit", callSummary{}},
		{"loopexit", callSummary{}},
		// May exit, or calls a function outside the module: not total.
		{"trap", callSummary{total: true}},
		{"ext", callSummary{any: true, total: true}},
		{"set1", callSummary{writes: 2, total: true, value: true}},
		{"spill", callSummary{total: true}},
		{"bstore", callSummary{writes: 2, total: true}},
		// Leaves out a retained parameter: one it stores, one it passes
		// to a retaining callee, one it returns.
		{"set1", callSummary{writes: 2, total: true}},
		{"via", callSummary{writes: 1}},
		{"trap", callSummary{}},
	} {
		bad := maps.Clone(cs)
		bad[tc.name] = tc.wrong
		if err := checkCallSummaries(m, bad); err == nil {
			t.Errorf("%s: summary %s accepted", tc.name, tc.wrong)
		}
	}
	// The claim's payload re-checks; another function, or a summary the
	// function exceeds, does not.
	fn := &m.Functions[6] // via
	h := fn.Hash()
	if err := checkCallSummaryPayload(h, h, callSummaryPayload(fn, cs)); err != nil {
		t.Fatalf("payload: %v", err)
	}
	other := m.Functions[0].Hash()
	if err := checkCallSummaryPayload(other, other, callSummaryPayload(fn, cs)); err == nil {
		t.Error("payload of another function accepted")
	}
	bad := maps.Clone(cs)
	bad["set1"] = callSummary{writes: 2 | 1}
	if err := checkCallSummaryPayload(h, h, callSummaryPayload(fn, bad)); err == nil {
		t.Error("payload with a callee writing more than the caller's summary accepted")
	}
}

// With the summaries, a load past a call that writes another block is
// the load before it, and a call of a value whose result is unused is
// no effect; without them neither is proved.
func TestSummarizedCallsInValueGraphs(t *testing.T) {
	m := summaryModule(t,
		"set1 true\n  store _ v1 #0 v0 _\n  ret v0\n",
		"get true\n  load v2 v0 v1 _ _\n  ret v2\n",
		// Loads its first parameter's block around a call writing the
		// second's block, then calls get and drops the result.
		"user false\n  load v2 v0 #0 _ _\n  alloc v3 #1 _ _ _\n  call v4 _ _ _ _ @\"set1\" (v0 v3)\n  load v5 v0 #0 _ _\n  call v6 _ _ _ _ @\"get\" (v0 v1)\n  add v7 v2 v5 _ _\n  ret v7\n",
		"forwarded false\n  load v2 v0 #0 _ _\n  alloc v3 #1 _ _ _\n  call v4 _ _ _ _ @\"set1\" (v0 v3)\n  add v7 v2 v2 _ _\n  ret v7\n",
		// Writes the loaded block: the load is not forwarded.
		"aliased false\n  load v2 v0 #0 _ _\n  call v4 _ _ _ _ @\"set1\" (v1 v0)\n  load v5 v0 #0 _ _\n  add v7 v2 v5 _ _\n  ret v7\n",
		"aliasedForwarded false\n  load v2 v0 #0 _ _\n  call v4 _ _ _ _ @\"set1\" (v1 v0)\n  add v7 v2 v2 _ _\n  ret v7\n",
	)
	cs := computeCallSummaries(m)
	prove := func(a, b *Function, calls callSummaries) bool {
		g := &vg.Graph{}
		ra, ok1 := valueGraph(g, a, calls)
		rb, ok2 := valueGraph(g, b, calls)
		return ok1 && ok2 && vg.Prove(g, ra, rb, vgBudget)
	}
	user, forwarded := &m.Functions[2], &m.Functions[3]
	if !prove(user, forwarded, cs) {
		t.Error("load past a call writing another block not proved with summaries")
	}
	if prove(user, forwarded, nil) {
		t.Error("load past a call proved without summaries")
	}
	if prove(&m.Functions[4], &m.Functions[5], cs) {
		t.Error("load past a call writing the loaded block proved")
	}
}

// A call of a total callee that writes no block it did not allocate is
// dropped when its result is unused; one that may exit is not, nor is one
// whose result (its argument's block) a store writes through.
func TestUnusedTotalCallsInValueGraphs(t *testing.T) {
	m := summaryModule(t,
		// Allocates and fills a fresh block: total.
		"box true\n  alloc v2 #1 _ _ _\n  store _ v2 #0 v0 _\n  ret v2\n",
		// Allocates and returns its first argument: total.
		"selfbox true\n  alloc v2 #1 _ _ _\n  ret v0\n",
		// May exit: not total.
		"trap true\n  alloc v2 #1 _ _ _\n  if.eq v0 #0 \"t\" \"f\"\nblock \"t\":\n  exit #70\nblock \"f\":\n  ret v2\n",
		"dropbox false\n  call v2 _ _ _ _ @\"box\" (v0 v1)\n  load v3 v0 #0 _ _\n  ret v3\n",
		"droptrap false\n  call v2 _ _ _ _ @\"trap\" (v0 v1)\n  load v3 v0 #0 _ _\n  ret v3\n",
		"alias false\n  call v2 _ _ _ _ @\"selfbox\" (v0 v1)\n  store _ v2 #0 #5 _\n  load v3 v0 #0 _ _\n  ret v3\n",
		"plain false\n  load v3 v0 #0 _ _\n  ret v3\n",
	)
	cs := computeCallSummaries(m)
	prove := func(a, b *Function, calls callSummaries) bool {
		g := &vg.Graph{}
		ra, ok1 := valueGraph(g, a, calls)
		rb, ok2 := valueGraph(g, b, calls)
		return ok1 && ok2 && vg.Prove(g, ra, rb, vgBudget)
	}
	plain := &m.Functions[6]
	if !prove(&m.Functions[3], plain, cs) {
		t.Error("unused call of a total allocating callee not dropped")
	}
	if prove(&m.Functions[3], plain, nil) {
		t.Error("unused call dropped without summaries")
	}
	if prove(&m.Functions[4], plain, cs) {
		t.Error("unused call of a callee that may exit dropped")
	}
	if prove(&m.Functions[5], plain, cs) {
		t.Error("call dropped with a store through its result")
	}
}

// A load past a call that may write anything is the load before it when
// its block is fresh and passed only to callees that do not retain it;
// not when a callee retains it (and the later call may write it through
// the retained pointer), nor when the call itself receives it.
func TestNonRetainedArgumentsStaySealed(t *testing.T) {
	m := summaryModule(t,
		// Writes its first parameter's block, retains only the second.
		"fill false\n  store _ v0 #0 v1 _\n  ret v1\n",
		// Stores its first parameter into the second's block: retains it.
		"keep false\n  store _ v1 #0 v0 _\n  ret v1\n",
		// Writes anything.
		"any false\n  call v2 _ _ _ _ @\"elsewhere\" (v1)\n  ret v1\n",
		"sealed false\n  alloc v2 #1 _ _ _\n  call v3 _ _ _ _ @\"fill\" (v2 v0)\n  load v4 v2 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v0 v1)\n  load v6 v2 #0 _ _\n  add v7 v4 v6 _ _\n  ret v7\n",
		"sealedFwd false\n  alloc v2 #1 _ _ _\n  call v3 _ _ _ _ @\"fill\" (v2 v0)\n  load v4 v2 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v0 v1)\n  add v7 v4 v4 _ _\n  ret v7\n",
		"kept false\n  alloc v2 #1 _ _ _\n  call v3 _ _ _ _ @\"keep\" (v2 v1)\n  load v4 v2 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v0 v1)\n  load v6 v2 #0 _ _\n  add v7 v4 v6 _ _\n  ret v7\n",
		"keptFwd false\n  alloc v2 #1 _ _ _\n  call v3 _ _ _ _ @\"keep\" (v2 v1)\n  load v4 v2 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v0 v1)\n  add v7 v4 v4 _ _\n  ret v7\n",
		"passed false\n  alloc v2 #1 _ _ _\n  call v3 _ _ _ _ @\"fill\" (v2 v0)\n  load v4 v2 #0 _ _\n  call v5 _ _ _ _ @\"fill\" (v2 v1)\n  load v6 v2 #0 _ _\n  add v7 v4 v6 _ _\n  ret v7\n",
		// A choice of two fresh blocks is sealed; one of a fresh block and
		// a parameter's is not.
		"twoFresh false\n  alloc v2 #1 _ _ _\n  alloc v8 #1 _ _ _\n  if.eq v1 #0 \"a\" \"b\"\nblock \"a\":\n  br \"j\"\nblock \"b\":\n  br \"j\"\nblock \"j\":\n  phi v3 _ _ _ _ [\"a\": v2, \"b\": v8]\n  load v4 v3 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v0 v1)\n  load v6 v3 #0 _ _\n  add v7 v4 v6 _ _\n  ret v7\n",
		"twoFreshFwd false\n  alloc v2 #1 _ _ _\n  alloc v8 #1 _ _ _\n  if.eq v1 #0 \"a\" \"b\"\nblock \"a\":\n  br \"j\"\nblock \"b\":\n  br \"j\"\nblock \"j\":\n  phi v3 _ _ _ _ [\"a\": v2, \"b\": v8]\n  load v4 v3 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v0 v1)\n  add v7 v4 v4 _ _\n  ret v7\n",
		"mixed false\n  alloc v2 #1 _ _ _\n  if.eq v1 #0 \"a\" \"b\"\nblock \"a\":\n  br \"j\"\nblock \"b\":\n  br \"j\"\nblock \"j\":\n  phi v3 _ _ _ _ [\"a\": v2, \"b\": v0]\n  load v4 v3 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v1 v1)\n  load v6 v3 #0 _ _\n  add v7 v4 v6 _ _\n  ret v7\n",
		"mixedFwd false\n  alloc v2 #1 _ _ _\n  if.eq v1 #0 \"a\" \"b\"\nblock \"a\":\n  br \"j\"\nblock \"b\":\n  br \"j\"\nblock \"j\":\n  phi v3 _ _ _ _ [\"a\": v2, \"b\": v0]\n  load v4 v3 #0 _ _\n  call v5 _ _ _ _ @\"any\" (v1 v1)\n  add v7 v4 v4 _ _\n  ret v7\n",
		"passedFwd false\n  alloc v2 #1 _ _ _\n  call v3 _ _ _ _ @\"fill\" (v2 v0)\n  load v4 v2 #0 _ _\n  call v5 _ _ _ _ @\"fill\" (v2 v1)\n  add v7 v4 v4 _ _\n  ret v7\n",
	)
	cs := computeCallSummaries(m)
	if got := cs["fill"].retains; got != 2 {
		t.Fatalf("fill retains %b, want 10", got)
	}
	if got := cs["keep"].retains; got&1 == 0 {
		t.Fatalf("keep retains %b, want its first parameter", got)
	}
	prove := func(a, b *Function, calls callSummaries) bool {
		g := &vg.Graph{}
		ra, ok1 := valueGraph(g, a, calls)
		rb, ok2 := valueGraph(g, b, calls)
		return ok1 && ok2 && vg.Prove(g, ra, rb, vgBudget)
	}
	if !prove(&m.Functions[3], &m.Functions[4], cs) {
		t.Error("load of a block no callee retains not forwarded past a call writing anything")
	}
	if prove(&m.Functions[5], &m.Functions[6], cs) {
		t.Error("load of a block a callee retained forwarded past a call writing anything")
	}
	if !prove(&m.Functions[8], &m.Functions[9], cs) {
		t.Error("load of a choice of fresh blocks not forwarded past a call writing anything")
	}
	if prove(&m.Functions[10], &m.Functions[11], cs) {
		t.Error("load of a choice of a fresh block and a parameter's forwarded past a call writing anything")
	}
	if prove(&m.Functions[7], &m.Functions[12], cs) {
		t.Error("load forwarded past a call writing the loaded block")
	}
	wrong := maps.Clone(cs)
	wrong["keep"] = callSummary{writes: cs["keep"].writes}
	if err := checkCallSummaries(m, wrong); err == nil {
		t.Error("summary leaving out a retained parameter accepted")
	}
}
