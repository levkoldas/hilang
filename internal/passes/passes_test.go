package passes

import (
	"bytes"
	"os"
	"slices"
	"strings"
	"testing"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
)

// The committed passes.json is the canonical rendering of the document's
// pass tables, with the audited 20 + 509 passes.
func TestInventoryMatchesDocument(t *testing.T) {
	doc, err := os.ReadFile("../../docs/spec/implementation.md")
	if err != nil {
		t.Fatal(err)
	}
	extracted, err := ExtractSpecs(doc)
	if err != nil {
		t.Fatal(err)
	}
	want, err := CanonicalJSON(extracted)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(want, passesJSON) {
		t.Fatal("passes.json is stale: run go generate ./internal/passes")
	}
	if len(FrontendNames()) != FrontendCount || len(MidendNames()) != MidendCount || len(AllNames()) != 529 {
		t.Fatalf("inventory has %d frontend + %d mid-end passes, want 20 + 509",
			len(FrontendNames()), len(MidendNames()))
	}
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	if r.Len() != 529 {
		t.Fatalf("registry has %d passes, want 529", r.Len())
	}
	for _, name := range AllNames() {
		if _, ok := Explain(name); !ok {
			t.Fatalf("no documented text for %q", name)
		}
	}
}

func TestClassificationIsGenerated(t *testing.T) {
	committed, err := os.ReadFile("../../docs/reference/pass-classification.md")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(committed, Classification(passSpecs)) {
		t.Fatal("docs/reference/pass-classification.md is stale: run go generate ./internal/passes")
	}
}

// §4.3 rule 1: every pass runs after the passes it depends on, the
// frontend in F1…F20 order, the CORE mid-end in its order with erasure
// last, and the backend after the mid-end.
func TestRegistryOrderFollowsDependencies(t *testing.T) {
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	order, err := r.Order()
	if err != nil {
		t.Fatal(err)
	}
	pos := map[string]int{}
	for i, name := range order {
		pos[name] = i
	}
	for _, name := range order {
		p, _ := r.Get(name)
		for _, dep := range p.DependsOn() {
			if pos[dep] >= pos[name] {
				t.Fatalf("%s runs before its dependency %s", name, dep)
			}
		}
	}
	front := FrontendNames()
	for i := 1; i < len(front); i++ {
		if pos[front[i-1]] >= pos[front[i]] {
			t.Fatalf("frontend %s runs before %s", front[i], front[i-1])
		}
	}
	for i := 1; i < len(core.MidendPasses); i++ {
		if pos[core.MidendPasses[i-1]] >= pos[core.MidendPasses[i]] {
			t.Fatalf("mid-end %s runs before %s", core.MidendPasses[i], core.MidendPasses[i-1])
		}
	}
	for _, name := range AllNames() {
		if MechanismOf(name) == Core && name != erasurePass && pos[name] >= pos[erasurePass] {
			t.Fatalf("core pass %s runs after %s", name, erasurePass)
		}
	}
	for _, name := range BackendPassNames() {
		if pos[name] <= pos[erasurePass] {
			t.Fatalf("backend pass %s runs before %s", name, erasurePass)
		}
	}
	if pos[erasurePass] <= pos[core.MidendPasses[len(core.MidendPasses)-1]] {
		t.Fatal("proof erasure runs before the mid-end ends")
	}
}

// A level's plan is the single statement of what runs: checks at every
// level, the in-place update (a lowering fixing asymptotic cost) at every
// level, the other CORE rewrites from opt 1, a backend pass exactly when the backend
// runs one of its stages, and unimplemented passes never.
func TestPlanLevels(t *testing.T) {
	for opt := 0; opt <= 4; opt++ {
		plan, err := Plan(opt)
		if err != nil {
			t.Fatal(err)
		}
		if len(plan) != 529 {
			t.Fatalf("opt %d plan has %d passes", opt, len(plan))
		}
		for _, s := range plan {
			mech := MechanismOf(s.Name)
			var want bool
			switch mech {
			case Frontend, Domain:
				want = true
			case Core:
				want = opt >= 1 || s.Name == erasurePass || midendImplementation(s.Name) == inplacePass
			case Backend:
				want = slices.Contains(LevelNames(opt), s.Name)
			case None:
				want = false
			}
			if s.Enabled != want || !s.Enabled && s.Reason == "" {
				t.Fatalf("opt %d: %s (%s) enabled=%v reason=%q", opt, s.Name, mech, s.Enabled, s.Reason)
			}
		}
	}
	at := func(opt int, name string) bool { return slices.Contains(LevelNames(opt), name) }
	if at(0, "superopt-block") || at(2, "superopt-block") || !at(3, "superopt-block") {
		t.Fatal("superopt-block must run exactly when the backend superoptimizes (opt ≥ 3)")
	}
	if at(0, "licm") || !at(1, "licm") {
		t.Fatal("licm must run exactly when the backend optimizes (opt ≥ 1)")
	}
	if !at(0, "inplace-update") || !at(0, "fp2-inplace") {
		t.Fatal("the in-place update runs at every level")
	}
	if !at(0, "no-alloc-verify") || at(0, "proof-rewrite") || !at(1, "proof-rewrite") {
		t.Fatal("checks run at every level and CORE rewrites from opt 1")
	}
	names := LevelNames(1)
	names[0] = "caller-owned"
	if LevelNames(1)[0] == "caller-owned" {
		t.Fatal("a returned level list aliases the plan")
	}
}

func elaborate(t *testing.T, src string) ir.Module {
	t.Helper()
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	m.Hash = pass.Address(m.Data)
	return m
}

// runPass executes one registered pass with the framework's checks.
func runPass(t *testing.T, ctx *pass.Context, name string, m ir.Module) pass.Result {
	t.Helper()
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	p, ok := r.Get(name)
	if !ok {
		t.Fatalf("%s is not registered", name)
	}
	res, err := pass.Execute(ctx, p, m)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return res
}

const proofModule = "module example::proof where\n  theorem t : Int := 1\n  total fn run : Int = 1\n"

// check-erasure rewrites CORE; its certificate holds only for the input's
// erasure, and fails for a tampered output.
func TestErasureIsKernelReadmittedAndTamperFails(t *testing.T) {
	m := elaborate(t, proofModule)
	res := runPass(t, &pass.Context{}, erasurePass, m)
	if res.Status != pass.Transformed || res.Relation != pass.ProofErased {
		t.Fatalf("check-erasure: %s %s", res.Status, res.Relation)
	}
	after, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range after.Decls {
		if d.Proof != nil {
			t.Fatalf("proof term survived check-erasure in %q", d.Name)
		}
	}
	if err := pass.Check(erasurePass, res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
		t.Fatalf("certificate does not check: %v", err)
	}

	// A tampered output no longer matches the certificate's goal.
	tampered := res.Module
	tampered.Data = bytes.Clone(res.Module.Data)
	i := bytes.Index(tampered.Data, []byte("run"))
	if i < 0 {
		t.Fatal("output has no declaration name to tamper with")
	}
	tampered.Data[i] = 'f'
	tampered.Hash = pass.Address(tampered.Data)
	if err := pass.Check(erasurePass, res.Relation, m, tampered, res.Artifact, res.Certificate); err == nil {
		t.Fatal("certificate accepted a tampered output")
	}
	// A certificate reissued for a corrupted output fails the relation.
	corrupt := ir.Module{IR: res.Module.IR, Data: res.Module.Data[:len(res.Module.Data)-1]}
	corrupt.Hash = pass.Address(corrupt.Data)
	recert := pass.Certify(erasurePass, res.Relation, m, corrupt, res.Artifact)
	if err := pass.Check(erasurePass, res.Relation, m, corrupt, res.Artifact, recert); err == nil ||
		!strings.Contains(err.Error(), "not the input with its proofs erased") {
		t.Fatalf("proof erasure accepted a corrupted output: %v", err)
	}
}

// A check or analysis pass must leave the module byte-identical: its
// certificate fails for any other output.
func TestIdentityCertificateRejectsChangedOutput(t *testing.T) {
	m := elaborate(t, proofModule)
	res := runPass(t, &pass.Context{}, "termination", m)
	if res.Status != pass.Checked || res.Relation != pass.Identity || !bytes.Equal(res.Module.Data, m.Data) {
		t.Fatalf("termination: %s %s", res.Status, res.Relation)
	}
	changed := ir.Module{IR: m.IR, Data: append(bytes.Clone(m.Data), 0)}
	changed.Hash = pass.Address(changed.Data)
	recert := pass.Certify("termination", pass.Identity, m, changed, res.Artifact)
	if err := pass.Check("termination", pass.Identity, m, changed, res.Artifact, recert); err == nil {
		t.Fatal("identity relation accepted a changed module")
	}
	if err := pass.Check("termination", pass.Identity, m, m, res.Artifact, res.Certificate); err != nil {
		t.Fatal(err)
	}
	if err := pass.Check("coverage", pass.Identity, m, m, res.Artifact, res.Certificate); err == nil {
		t.Fatal("a certificate checked for another pass")
	}
}

func TestUnimplementedPassDeclines(t *testing.T) {
	m := elaborate(t, proofModule)
	// cf-protect is now implemented in the native backend.
	if MechanismOf("cf-protect") != Backend {
		t.Fatalf("cf-protect mechanism = %s, want backend", MechanismOf("cf-protect"))
	}
	res := runPass(t, &pass.Context{}, "cf-protect", m)
	if res.Status != pass.Declined || !strings.Contains(res.Reason, "native backend") || !bytes.Equal(res.Module.Data, m.Data) {
		t.Fatalf("cf-protect: %s %q", res.Status, res.Reason)
	}
	if res.Certificate.Goal != (hash.Hash{}) {
		t.Fatal("a declined pass was certified")
	}
	// A pass no supported target can implement says why.
	for name, why := range map[string]string{"rdma-lower": "vendor user-space provider", "nic-offload": "no supported target declares a NIC"} {
		res = runPass(t, &pass.Context{}, name, m)
		if res.Status != pass.Declined || !strings.Contains(res.Reason, why) {
			t.Fatalf("%s: %s %q", name, res.Status, res.Reason)
		}
		if res.Certificate.Goal != (hash.Hash{}) {
			t.Fatalf("%s: declined pass was certified", name)
		}
	}
	res = runPass(t, &pass.Context{}, "dfg-extract", m)
	if res.Status != pass.Declined || !strings.Contains(res.Reason, "no @[cgra] kernel") {
		t.Fatalf("dfg-extract without a CGRA program: %s %q", res.Status, res.Reason)
	}
}

func TestPreconditionRejectsMisaddressedModule(t *testing.T) {
	m := elaborate(t, proofModule)
	m.Hash = hash.Hash{1}
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	p, _ := r.Get("termination")
	if _, err := pass.Execute(&pass.Context{}, p, m); err == nil || !strings.Contains(err.Error(), "precondition addressed") {
		t.Fatalf("misaddressed module accepted: %v", err)
	}
}

// Running a level's plan on CORE twice gives the same module and
// certificates, and every result checks.
func TestPlanRunIsDeterministic(t *testing.T) {
	src, err := os.ReadFile("../../testdata/datatypes.hi")
	if err != nil {
		t.Fatal(err)
	}
	m0 := elaborate(t, string(src))
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	plan, err := Plan(2)
	if err != nil {
		t.Fatal(err)
	}
	run := func() (ir.Module, []hash.Hash) {
		ctx := &pass.Context{}
		m := m0
		var certs []hash.Hash
		for _, s := range plan {
			if !s.Enabled || MechanismOf(s.Name) == Backend {
				continue
			}
			p, _ := r.Get(s.Name)
			res, err := pass.Execute(ctx, p, m)
			if err != nil {
				t.Fatal(err)
			}
			if res.Status != pass.Declined {
				if err := pass.Check(s.Name, res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
					t.Fatalf("%s: %v", s.Name, err)
				}
			}
			certs = append(certs, res.Certificate.Hash())
			m = res.Module
		}
		return m, certs
	}
	a, ca := run()
	b, cb := run()
	if !bytes.Equal(a.Data, b.Data) || !slices.Equal(ca, cb) {
		t.Fatal("the pass plan is not deterministic")
	}
	if _, err := core.CheckAndDecode(a, nil); err != nil {
		t.Fatalf("the plan's output is not admitted: %v", err)
	}
}

func TestMechanismsAreIndexed(t *testing.T) {
	for _, name := range AllNames() {
		where, ok := ImplementationFor(name)
		if (MechanismOf(name) == None) == ok || ok && where == "" {
			t.Fatalf("%s (%s): implementation %q", name, MechanismOf(name), where)
		}
	}
}
