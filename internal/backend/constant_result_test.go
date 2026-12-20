package backend

import "testing"

// A frontend-proved constant result replaces what the function returns,
// never a process exit's status: an entry's argument trap still exits 64.
func TestSpecializeConstantResultKeepsExits(t *testing.T) {
	seven := uint64(7)
	fn := &Function{Name: "main", Facts: Facts{Constant: &seven}, Blocks: []Block{
		{Label: "entry", Term: Term{Kind: TermIf, Cmp: CondNZ, A: regValue(0), Then: "bad", Else: "ok"}},
		{Label: "bad", Cold: true, Term: Term{Kind: TermExit, Value: immediate(argumentExitCode)}},
		{Label: "ok", Term: Term{Kind: TermReturn, Value: regValue(0)}},
	}}
	var rep Report
	if !specializeConstantResult(fn, &rep) {
		t.Fatal("the return was not specialized")
	}
	if got := fn.Blocks[1].Term.Value; got != immediate(argumentExitCode) {
		t.Errorf("trap exit became %v", got)
	}
	if got := fn.Blocks[2].Term.Value; got != immediate(7) {
		t.Errorf("return is %v, want 7", got)
	}
}
