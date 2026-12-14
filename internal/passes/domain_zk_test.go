package passes

import (
	"encoding/json"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
)

func TestCryptoLowerings(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/crypto.hi")
	arts := runDomainPasses(t, m, "ivc-lower", "fhe-lower", "mpc-lower")
	// fib after ten steps from (0, 1): (55, 89).
	if f := arts.get("ivc-lower").items[0].get("result").get("final"); len(f.items) != 2 || f.items[1].text != "89" {
		t.Fatalf("IVC final %+v", f)
	}
	// The multiplexer y ⊕ s·(a ⊕ y): one multiplication, validated on all
	// eight inputs.
	fr := arts.get("fhe-lower").items[0].get("result")
	if d, _ := fr.get("depth").uintValue(); d != 1 {
		t.Fatalf("fhe depth %d", d)
	}
	if n, _ := fr.get("validated_inputs").uintValue(); n != 8 {
		t.Fatalf("fhe validated %d inputs", n)
	}
	// (bid1 + bid2)·w and (bid2 − bid1)²: two Beaver triples, both in the
	// first round, then the output opening.
	mr := arts.get("mpc-lower").items[0].get("result")
	if tr, _ := mr.get("triples").uintValue(); tr != 2 {
		t.Fatalf("mpc triples %d", tr)
	}
	if r, _ := mr.get("rounds").uintValue(); r != 2 {
		t.Fatalf("mpc rounds %d", r)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	for _, emit := range []string{"ivc", "fhe", "mpc"} {
		out, err := EmitDomain(emit, v)
		if err != nil || !json.Valid(out) {
			t.Fatalf("--emit %s: %v", emit, err)
		}
	}
}

// The artifact class end to end: an ordinary `@[zk]` function is lowered
// to a checked circuit by the registered pass, and --emit r1cs writes its
// constraint system.
func TestZKFunctionCircuitArtifact(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/zkfn.hi")
	if c, _ := DomainClassOf("zk-circuit-lower"); c != Artifact {
		t.Fatalf("zk-circuit-lower is %s", c)
	}
	arts := runDomainPasses(t, m, "zk-circuit-lower")
	cube := arts.get("zk-circuit-lower").items[0]
	if cube.get("decl").text != "cube" {
		t.Fatalf("circuit of %s", cube.get("decl").text)
	}
	// x·x, (x·x)·x: two multiplications, one output assignment.
	if n, _ := cube.get("result").get("Constraints").uintValue(); n != 3 {
		t.Fatalf("constraints %d", n)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	out, err := EmitDomain("r1cs", domains.Load(&md))
	if err != nil {
		t.Fatal(err)
	}
	var r1cs struct {
		Public      []string
		Constraints [][3]map[string]string
	}
	if err := json.Unmarshal(out, &r1cs); err != nil || len(r1cs.Constraints) != 3 || len(r1cs.Public) != 1 {
		t.Fatalf("r1cs %v %s", err, out)
	}
	if !IsDomainEmit("plonk") || IsDomainEmit("elf") {
		t.Fatal("emit table")
	}
}
