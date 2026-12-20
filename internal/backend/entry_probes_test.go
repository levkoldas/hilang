package backend

import (
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// buildSource builds src for x86-64 Linux with the inputs its build
// record is checked against.
func buildSource(t *testing.T, src string) (*Module, buildInputs) {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	in := buildInputs{core: core.Encode(md), target: X86_64}
	mod, err := Build(md, X86_64, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	return mod, in
}

func entryWrapper(t *testing.T, m *Module) *Function {
	t.Helper()
	for i := range m.Functions {
		if m.Functions[i].Name == m.Entry {
			return &m.Functions[i]
		}
	}
	t.Fatalf("no entry wrapper %s", m.Entry)
	return nil
}

// An entry wrapper is validated on representative command lines, not
// only the empty one. A wrapper that exits 7 without parsing its argument
// (the constant-result shortcut that turned a malformed argument's exit
// 64 into 7) agrees with the real one on the empty command line, where
// the absent argument is 0: the build stage refuses it against the
// reference wrapper, and a pipeline change to it is refuted, on a
// malformed argument.
func TestEntryWrapperValidatedOnMalformedArguments(t *testing.T) {
	const src = "module t::w where\n  total fn main (a : Int) : Int = 7\n"
	m, in := buildSource(t, src)
	if err := recordBuild(m, in, hash.Hash{}, &Report{}); err != nil {
		t.Fatalf("the built wrapper: %v", err)
	}
	wrapper := entryWrapper(t, m)
	honest := cloneFunction(wrapper)
	shortcut := Function{Name: m.Entry, Blocks: []Block{{Label: "entry", Term: Term{Kind: TermExit, Value: immediate(7)}}}}
	desc, bad := interpretedDisproof(m, honest, &shortcut, hash.Hash{})
	if !bad || !strings.Contains(desc, "command line") {
		t.Fatalf("the pipeline disproof found %q, %v", desc, bad)
	}
	*wrapper = shortcut
	err := recordBuild(m, in, hash.Hash{}, &Report{})
	if err == nil || !strings.Contains(err.Error(), "command line") {
		t.Fatalf("the shortcut wrapper's build record: %v", err)
	}
}

// A wrapper checking a refinement off by one (v ≥ 2 for v ≥ 3) agrees
// with the real one on the empty command line and on 0, 1, −1, 5 and the
// word bounds: the refinement's boundary 2 refutes it.
func TestEntryWrapperValidatedAtRefinementBoundary(t *testing.T) {
	const tmpl = "module t::w where\n  total fn main (a : {v : Int | v ≥ N}) : Int = 7\n"
	m, in := buildSource(t, strings.Replace(tmpl, "N", "3", 1))
	if err := recordBuild(m, in, hash.Hash{}, &Report{}); err != nil {
		t.Fatalf("the built wrapper: %v", err)
	}
	loose, _ := buildSource(t, strings.Replace(tmpl, "N", "2", 1))
	*entryWrapper(t, m) = *cloneFunction(entryWrapper(t, loose))
	err := recordBuild(m, in, hash.Hash{}, &Report{})
	if err == nil || !strings.Contains(err.Error(), `["2"]`) {
		t.Fatalf("the v ≥ 2 wrapper in the v ≥ 3 module: %v", err)
	}
}
