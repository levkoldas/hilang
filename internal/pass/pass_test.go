package pass

import (
	"bytes"
	"errors"
	"slices"
	"strings"
	"testing"

	"hilang/internal/hash"
	"hilang/internal/ir"
)

// fake is a pass with a scripted outcome.
type fake struct {
	name    string
	deps    []string
	pre     []Invariant
	post    []Invariant
	rewrite Relation
	run     func(ir.Module) (Outcome, error)
}

func (f *fake) Name() string                                 { return f.name }
func (f *fake) In() ir.IRKind                                { return ir.CORE }
func (f *fake) Out() ir.IRKind                               { return ir.CORE }
func (f *fake) DependsOn() []string                          { return f.deps }
func (f *fake) Preconditions() []Invariant                   { return f.pre }
func (f *fake) Postconditions() []Invariant                  { return f.post }
func (f *fake) Rewrites() Relation                           { return f.rewrite }
func (f *fake) Run(_ *Context, m ir.Module) (Outcome, error) { return f.run(m) }

func module(data string) ir.Module {
	return ir.Module{IR: ir.CORE, Data: []byte(data), Hash: Address([]byte(data))}
}

func checks(m ir.Module) (Outcome, error) {
	return Outcome{Module: m, Status: Checked, Artifact: []byte("fact")}, nil
}

func TestOrderIsTopologicalWithRankTieBreak(t *testing.T) {
	r := NewRegistry()
	for _, p := range []struct {
		name string
		deps []string
		rank int
	}{{"c", []string{"a"}, 0}, {"a", nil, 2}, {"b", nil, 1}, {"d", []string{"b", "c"}, 3}} {
		if err := r.Register(&fake{name: p.name, deps: p.deps, run: checks}, p.rank); err != nil {
			t.Fatal(err)
		}
	}
	order, err := r.Order()
	if err != nil {
		t.Fatal(err)
	}
	// b and a are ready first (b ranks lower); c becomes ready after a.
	if want := []string{"b", "a", "c", "d"}; !slices.Equal(order, want) {
		t.Fatalf("order %v, want %v", order, want)
	}
	if err := r.Register(&fake{name: "a", run: checks}, 0); err == nil {
		t.Fatal("duplicate pass registered")
	}
}

func TestOrderRejectsCyclesAndUnknownDependencies(t *testing.T) {
	r := NewRegistry()
	_ = r.Register(&fake{name: "x", deps: []string{"y"}, run: checks}, 0)
	_ = r.Register(&fake{name: "y", deps: []string{"x"}, run: checks}, 1)
	_ = r.Register(&fake{name: "z", run: checks}, 2)
	if _, err := r.Order(); err == nil || !strings.Contains(err.Error(), "cycle among x, y") {
		t.Fatalf("cycle accepted: %v", err)
	}
	u := NewRegistry()
	_ = u.Register(&fake{name: "x", deps: []string{"missing"}, run: checks}, 0)
	if _, err := u.Order(); err == nil || !strings.Contains(err.Error(), "unknown pass missing") {
		t.Fatalf("unknown dependency accepted: %v", err)
	}
}

func TestExecuteChecksInvariants(t *testing.T) {
	bad := errors.New("violated")
	failing := Invariant{"never", func(*Context, ir.Module) error { return bad }}
	m := module("input")
	if _, err := Execute(&Context{}, &fake{name: "p", pre: []Invariant{failing}, run: checks}, m); !errors.Is(err, bad) ||
		!strings.Contains(err.Error(), "precondition never") {
		t.Fatalf("precondition not checked: %v", err)
	}
	if _, err := Execute(&Context{}, &fake{name: "p", post: []Invariant{failing}, run: checks}, m); !errors.Is(err, bad) ||
		!strings.Contains(err.Error(), "postcondition never") {
		t.Fatalf("postcondition not checked: %v", err)
	}
	misaddressed := m
	misaddressed.Hash = hash.Hash{1}
	if _, err := Execute(&Context{}, &fake{name: "p", pre: []Invariant{Addressed}, run: checks}, misaddressed); err == nil {
		t.Fatal("a misaddressed module passed the addressed invariant")
	}
}

// The framework, not the pass, decides what a result proves: a "check"
// that changed the module, a rewrite without a relation, and a silent
// decline are rejected, and a rewrite whose relation fails is refused.
func TestExecuteRejectsOverstatedOutcomes(t *testing.T) {
	m := module("input")
	changedCheck := &fake{name: "p", run: func(ir.Module) (Outcome, error) {
		return Outcome{Module: module("other"), Status: Checked}, nil
	}}
	if _, err := Execute(&Context{}, changedCheck, m); err == nil || !strings.Contains(err.Error(), "identity") {
		t.Fatalf("a check that changed the module was certified: %v", err)
	}
	unrelated := &fake{name: "p", run: func(ir.Module) (Outcome, error) {
		return Outcome{Module: module("other"), Status: Transformed}, nil
	}}
	if _, err := Execute(&Context{}, unrelated, m); err == nil {
		t.Fatal("a rewrite without a relation was certified")
	}
	silent := &fake{name: "p", run: func(m ir.Module) (Outcome, error) { return Outcome{Module: m, Status: Declined}, nil }}
	if _, err := Execute(&Context{}, silent, m); err == nil {
		t.Fatal("a decline without a reason was accepted")
	}
	sneaky := &fake{name: "p", run: func(ir.Module) (Outcome, error) {
		return Outcome{Module: module("other"), Status: Declined, Reason: "nothing to do"}, nil
	}}
	if _, err := Execute(&Context{}, sneaky, m); err == nil {
		t.Fatal("a declining pass changed the module")
	}
	garbage := &fake{name: "p", rewrite: KernelReadmitted, run: func(ir.Module) (Outcome, error) {
		return Outcome{Module: module("not CORE"), Status: Transformed}, nil
	}}
	res, err := Execute(&Context{}, garbage, m)
	if err != nil || res.Status != Declined || !strings.Contains(res.Reason, "rewrite refused: kernel re-admission") ||
		!bytes.Equal(res.Module.Data, m.Data) || res.Certificate.Goal != (hash.Hash{}) {
		t.Fatalf("a rewrite the kernel does not admit was not refused: %s %q %v", res.Status, res.Reason, err)
	}
}

// A certificate is checked against the goal recomputed from the input,
// output and artifact: any change to them fails it.
func TestCertificateGoalIsRecomputed(t *testing.T) {
	m := module("input")
	res, err := Execute(&Context{}, &fake{name: "p", run: checks}, m)
	if err != nil {
		t.Fatal(err)
	}
	if res.Status != Checked || res.Relation != Identity {
		t.Fatalf("result %s %s", res.Status, res.Relation)
	}
	if err := Check("p", Identity, m, m, res.Artifact, res.Certificate); err != nil {
		t.Fatal(err)
	}
	for what, err := range map[string]error{
		"pass":     Check("q", Identity, m, m, res.Artifact, res.Certificate),
		"artifact": Check("p", Identity, m, m, []byte("other fact"), res.Certificate),
		"output":   Check("p", Identity, m, module("inpuT"), res.Artifact, res.Certificate),
		"relation": Check("p", KernelReadmitted, m, m, res.Artifact, res.Certificate),
	} {
		if err == nil {
			t.Fatalf("certificate checked with a different %s", what)
		}
	}
	forged := res.Certificate
	forged.Proof = bytes.Clone(forged.Proof)
	forged.Proof[len(forged.Proof)-1] ^= 1
	if err := Check("p", Identity, m, m, res.Artifact, forged); err == nil {
		t.Fatal("a forged proof checked")
	}
}

// The pipeline remembers the addresses of the payloads it hashed, by their
// bytes: a payload changed in place after it was addressed no longer has
// that address.
func TestAddressFollowsPayloadChanges(t *testing.T) {
	c := &Context{}
	m := module("input")
	p := &fake{name: "p", pre: []Invariant{Addressed}, post: []Invariant{Addressed}, run: checks}
	if _, err := Execute(c, p, m); err != nil {
		t.Fatal(err)
	}
	m.Data[0] = 'I'
	if _, err := Execute(c, p, m); err == nil || !strings.Contains(err.Error(), "precondition addressed") {
		t.Fatalf("a payload changed in place kept its old address: %v", err)
	}
	m.Hash = Address(m.Data)
	if _, err := Execute(c, p, m); err != nil {
		t.Fatal(err)
	}
}
