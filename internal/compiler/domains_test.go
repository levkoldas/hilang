package compiler

import (
	"encoding/json"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"hilang/internal/cbor"
	"hilang/internal/pass"
	"hilang/pkg/manifest"
)

// Domain programs lower to their artifacts through --emit: OpenQASM 3,
// R1CS and PLONKish JSON, and Verilog, each checked by the compiler.
func TestDomainEmits(t *testing.T) {
	t.Parallel()
	compile := func(file, emit string) string {
		t.Helper()
		src, err := os.ReadFile("../../testdata/" + file)
		if err != nil {
			t.Fatal(err)
		}
		out, rep, err := Compile(src, Options{Emit: emit, Solver: "z3"})
		if err != nil {
			t.Fatalf("%s %s: %v (%v)", file, emit, err, rep.Diagnostics)
		}
		return string(out)
	}
	if q := compile("quantum.hi", "qasm"); !strings.Contains(q, "OPENQASM 3.0;") || !strings.Contains(q, "cx q[0], q[1];") {
		t.Fatalf("qasm:\n%s", q)
	}
	if v := compile("fir.hi", "verilog"); !strings.HasPrefix(v, "module fir(") || !strings.Contains(v, "endmodule") {
		t.Fatalf("verilog:\n%s", v)
	}
	var r1cs struct {
		Prime       string
		Constraints [][3]map[string]string
	}
	if err := json.Unmarshal([]byte(compile("zkfn.hi", "r1cs")), &r1cs); err != nil || len(r1cs.Constraints) != 3 {
		t.Fatalf("r1cs of a @[zk] function: %v %+v", err, r1cs)
	}
	var plonk struct {
		Gates []map[string]any
		Sigma []int
	}
	if err := json.Unmarshal([]byte(compile("zkfn.hi", "plonk")), &plonk); err != nil || len(plonk.Sigma) != 3*len(plonk.Gates) {
		t.Fatalf("plonk: %v %+v", err, plonk)
	}
	for file, emits := range map[string][]string{"crypto.hi": {"ivc", "fhe", "mpc"}, "cgra.hi": {"cgra"}, "fir.hi": {"mealy"}, "hwmac.hi": {"verilog"}} {
		for _, emit := range emits {
			if out := compile(file, emit); !json.Valid([]byte(out)) && emit != "verilog" {
				t.Fatalf("%s --emit %s:\n%s", file, emit, out)
			}
		}
	}
	src, _ := os.ReadFile("../../testdata/crypto.hi")
	if _, _, err := Compile(src, Options{Emit: "plonk", Solver: "z3"}); err == nil || !strings.Contains(err.Error(), "exactly one @[zk] function") {
		t.Fatalf("no circuit: %v", err)
	}
	if !slices.Contains(EmitModes(), "qasm") || !slices.Contains(EmitModes(), "elf") {
		t.Fatalf("emit modes %v", EmitModes())
	}
}

// The domain pass classes in a compilation: a transform rewrites the
// module the backend compiles, a report's fields are in the manifest, and
// a failed check is an error at the source span.
func TestDomainPassClassesInCompilation(t *testing.T) {
	t.Parallel()
	read := func(file string) []byte {
		t.Helper()
		src, err := os.ReadFile("../../testdata/" + file)
		if err != nil {
			t.Fatal(err)
		}
		return src
	}
	// At --opt=0 no optimization rewrites the module: the rewrites are the
	// domain transforms the program's declarations ask for (its LTL
	// monitor and shield, ranked data, supervisor and QoS monitor) and
	// check-erasure, which erases proofs at every level.
	runtimeManifest, rep, err := Compile(read("runtime.hi"), Options{Emit: "check", Solver: "z3", Opt: 0, OptSet: true})
	if err != nil {
		t.Fatalf("runtime.hi: %v (%v)", err, rep.Diagnostics)
	}
	m, err := manifest.Decode(runtimeManifest)
	if err != nil {
		t.Fatal(err)
	}
	var rewrites []string
	for _, e := range m.Validation.Entries {
		if e.Status == string(pass.Transformed) {
			rewrites = append(rewrites, e.Pass)
		}
	}
	slices.Sort(rewrites)
	if want := []string{"check-erasure", "ltl-monitor-gen", "qos-monitor-gen", "rank-infer", "shield-gen", "supervisor-lower"}; !slices.Equal(rewrites, want) || rep.Passes.Transformed != len(want) {
		t.Fatalf("runtime.hi at --opt=0 rewrote with %v (%s), want %v", rewrites, rep.Passes, want)
	}

	out, rep, err := Compile(read("quantum.hi"), Options{Emit: "check", Solver: "z3"})
	if err != nil {
		t.Fatalf("quantum.hi: %v (%v)", err, rep.Diagnostics)
	}
	fields, err := cbor.Decode(out)
	if err != nil {
		t.Fatal(err)
	}
	reports, _ := fields.(map[string]any)["domain_reports"].(map[string]any)
	grade, _ := reports["qft-resource-grade"].(map[string]any)
	if bell, _ := grade["bell"].(map[string]any); bell["logical_qubits"] != uint64(2) {
		t.Fatalf("domain_reports %v", reports)
	}

	src := read("reject/ltl_unmonitorable.hi")
	_, rep, err = Compile(src, Options{Emit: "check", Solver: "z3", SourcePath: "reject/ltl_unmonitorable.hi"})
	if err == nil || !strings.Contains(err.Error(), "not monitorable") {
		t.Fatalf("unmonitorable property: %v", err)
	}
	line := strconv.Itoa(1 + strings.Count(string(src[:strings.Index(string(src), "Always (Eventually")]), "\n"))
	if d := strings.Join(rep.Diagnostics, "\n"); !strings.Contains(d, "domain-ltl") || !strings.Contains(d, `"line":`+line) {
		t.Fatalf("diagnostics at line %s: %s", line, d)
	}
}

// poly-extract's interchanged nest computes what the original computes:
// the program run with the rewrite (`@[poly]`) and without it (the
// attribute removed) exits alike, and only the first is rewritten.
func TestPolyExtractPreservesResult(t *testing.T) {
	t.Parallel()
	src, err := os.ReadFile("../../testdata/polyhedral.hi")
	if err != nil {
		t.Fatal(err)
	}
	plain := strings.Replace(string(src), "  @[poly]\n", "", 1)
	if plain == string(src) {
		t.Fatal("no @[poly] nest in polyhedral.hi")
	}
	opts := Options{Target: "x86_64-unknown-linux-gnu", Emit: "elf", Solver: "z3"}
	rewritten, rep, err := Interpret(src, opts, []uint64{5}, 1<<26, nil)
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	original, rep, err := Interpret([]byte(plain), opts, []uint64{5}, 1<<26, nil)
	if err != nil {
		t.Fatalf("%v (%v)", err, rep.Diagnostics)
	}
	if rewritten.Trapped || rewritten.Exit != original.Exit {
		t.Fatalf("rewritten nest exits %+v, the original %+v", rewritten, original)
	}
	rewrites := func(src []byte) int {
		t.Helper()
		_, rep, err := Compile(src, Options{Emit: "check", Solver: "z3", Opt: 0, OptSet: true})
		if err != nil {
			t.Fatalf("%v (%v)", err, rep.Diagnostics)
		}
		return rep.Passes.Transformed
	}
	if with, without := rewrites(src), rewrites([]byte(plain)); with != without+1 {
		t.Fatalf("%d rewrites with @[poly], %d without", with, without)
	}
}
