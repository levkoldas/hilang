package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains/sl"
	"hilang/internal/domains/tal"
	"hilang/internal/domains/types"
)

func TestSeparationLogicPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/assurance.hi")
	arts := runDomainPasses(t, m, "sl-check", "pmem-check")
	if n, _ := arts.get("pmem-check").get("update").get("crash_states").uintValue(); n < 13 {
		t.Fatalf("%d crash states checked", n)
	}
	if arts.get("sl-check").get("pop").text == "" {
		t.Fatal("pop's final heap is missing")
	}
}

func TestTypeLevelPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/typelevel.hi")
	arts := runDomainPasses(t, m, "row-subtyping", "lens-law-check", "reversible-check", "cubical-check", "aara-infer")
	if got := arts.get("row-subtyping").get("Pixel").get("super").text; got != "Point" {
		t.Fatalf("Pixel's supertype %q", got)
	}
	// len and app are linear, suffixes quadratic: its binomial
	// coefficients reach degree 2. rev appends to its own result, whose
	// length the analysis does not track, so it gets no bound rather than
	// a wrong one.
	if n := len(arts.get("aara-infer").get("suffixes").items); n != 3 {
		t.Fatalf("suffixes' potential has %d coefficients, want degree 2", n)
	}
	if got := arts.get("aara-infer").get("rev").text; got == "" {
		t.Fatal("rev got a bound")
	}
	if n := len(arts.get("aara-infer").get("len").items); n != 2 {
		t.Fatalf("len's potential has %d coefficients, want degree 1", n)
	}
}

func TestSemanticsPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/semantics.hi")
	arts := runDomainPasses(t, m, "nbe-normalize", "absint-precheck", "symexec", "k-sem-gen")
	if got := arts.get("absint-precheck").get("distance").get("result").text; got != "[0, 50]" {
		t.Fatalf("distance's interval %s", got)
	}
	if n := len(arts.get("symexec").get("classify").get("paths").items); n != 3 {
		t.Fatalf("%d feasible paths of classify, want 3", n)
	}
	if n, _ := arts.get("k-sem-gen").get("oracle_runs").uintValue(); n != 3 {
		t.Fatalf("%d oracle runs", n)
	}
}

func TestMachineAssurancePasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/pcc.hi")
	arts := runDomainPasses(t, m, "tal-check", "pcc-emit")
	if n, _ := arts.get("tal-check").get("functions").uintValue(); n < 2 {
		t.Fatalf("%d functions checked", n)
	}
	if arts.get("pcc-emit").get("chain").text == "" {
		t.Fatal("no certificate chain in the PCC note")
	}
}

// Machine code that breaks its typed interface is rejected: a pushed
// callee-saved register not restored, and a jump to a label of another
// function (the compiler never emits either, so the code is tampered).
func TestTALRejectsTamperedCode(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/pcc.hi")
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	code, err := tal.Compile(&md, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tal.Check(code); err != nil {
		t.Fatal(err)
	}
	for _, tamper := range []func(f *tal.Func) bool{
		func(f *tal.Func) bool { // drop the pop before a ret
			for i, l := range f.Lines {
				if l.Inst == "pop rbx" {
					f.Lines = append(f.Lines[:i:i], f.Lines[i+1:]...)
					return true
				}
			}
			return false
		},
		func(f *tal.Func) bool { // a jump without a static target
			for i, l := range f.Lines {
				if l.Inst != "" && l.Inst[0] == 'j' {
					f.Lines[i].Inst = "jmp rax"
					return true
				}
			}
			return false
		},
	} {
		bad := code
		bad.Funcs = nil
		tampered := false
		for _, f := range code.Funcs {
			c := f
			c.Lines = append([]tal.Line(nil), f.Lines...)
			if !tampered && !c.Entry && tamper(&c) {
				tampered = true
			}
			bad.Funcs = append(bad.Funcs, c)
		}
		if !tampered {
			t.Fatal("nothing to tamper with")
		}
		if _, err := tal.Check(bad); err == nil {
			t.Fatal("tal-check accepted tampered code")
		}
	}
}

func TestFormalFoundationsRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/sl_pop.hi", "sl-check", sl.DiagCode, "perform Heap.load(x)")
	rejectedAt(t, "../../testdata/reject/pmem_fence.hi", "pmem-check", sl.DiagCode, "perform Pmem.store(1, 1)")
	rejectedAt(t, "../../testdata/reject/types_subtype.hi", "row-subtyping", types.DiagCode, "@[subtype(Point)]…")
	rejectedAt(t, "../../testdata/reject/types_lens.hi", "lens-law-check", types.DiagCode, "total fn xLens : Lens Point Int = Lens.mk getX setX")
	rejectedAt(t, "../../testdata/reject/types_reversible.hi", "reversible-check", types.DiagCode, "@[reversible(unshear)]…")
	rejectedAt(t, "../../testdata/reject/types_quotient.hi", "cubical-check", types.DiagCode, "@[quotient(sameDiff)]…")
}
