package passes

import (
	"slices"
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains/datalayout"
	"hilang/internal/domains/linmem"
	"hilang/internal/pass"
)

func TestMemoryLayoutIOPasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/systems13.hi")
	arts := runDomainPasses(t, m, "footprint-grade", "field-hotness", "aos-to-soa", "tagged-repr", "zero-copy-lower")
	var table *cval
	for _, f := range arts.get("footprint-grade").items {
		if f.get("Decl").text == "table" {
			table = f
		}
	}
	// One array of 8 words and its length word; sumAll allocates nothing
	// at any depth.
	if n, _ := table.get("Bytes").uintValue(); n != 72 {
		t.Fatalf("table footprint %+v", table)
	}
	order := arts.get("field-hotness").items[0].get("Order").items
	if got := []string{order[0].text, order[1].text, order[2].text, order[3].text}; !slices.Equal(got, []string{"vx", "x", "id", "flags"}) {
		t.Fatalf("hot order %v", got)
	}
	soa := arts.get("aos-to-soa").items[0]
	unpacked := soa.get("Unpacked")
	// The scan takes only the column it reads; fill takes every column.
	if c := unpacked.get("sumX").items; len(c) != 1 || c[0].text != "a$x" {
		t.Fatalf("sumX columns %+v", c)
	}
	if c := unpacked.get("fill").items; len(c) != 4 {
		t.Fatalf("fill columns %+v", c)
	}
	if r := arts.get("tagged-repr").items[0].get("Repr").text; r != "repr(sentinel, 0)" {
		t.Fatalf("Small repr %q", r)
	}
	if g := arts.get("zero-copy-lower").items; len(g) != 1 || g[0].get("Decl").text != "greet" {
		t.Fatalf("gathers %+v", g)
	}
}

// aos-to-soa leaves no `Array Particle` and no column structure inside the
// loops: sumX and fill take column arrays.
func TestAosToSoaUnpacksColumns(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/systems13.hi")
	res := runPass(t, &pass.Context{}, "aos-to-soa", m)
	if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
		t.Fatalf("aos-to-soa: %s %s (%s)", res.Status, res.Relation, res.Reason)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range md.Decls {
		switch d.Name {
		case "sumX", "fill":
			for _, p := range d.Params {
				if p.Type.Kind == core.KCon && (p.Type.Name == "Particle.Soa" || p.Type.Name == "Array" && p.Type.Args[0].Name == "Particle") {
					t.Fatalf("%s still takes %s %s", d.Name, p.Name, p.Type)
				}
			}
		}
	}
}

func TestMemoryLayoutRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/footprint_budget.hi", "footprint-grade", linmem.DiagCode, "@[footprint(64)]…")
	rejectedAt(t, "../../testdata/reject/soa_param.hi", "aos-to-soa", datalayout.DiagCode, "@[layout(soa)]…")
	rejectedAt(t, "../../testdata/reject/tagged_unbounded.hi", "tagged-repr", datalayout.DiagCode, "@[layout(tagged)]…")
	rejectedAt(t, "../../testdata/reject/hot_unknown.hi", "field-hotness", datalayout.DiagCode, "@[hot_fields(speed)]…")
}
