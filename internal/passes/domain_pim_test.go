package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dataflow"
	"hilang/internal/domains/pim"
	"hilang/internal/domains/sparse"
	"hilang/internal/pass"
)

func TestPIMDataflowSparsePasses(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/kernels.hi")
	arts := runDomainPasses(t, m, "pim-place", "pim-codegen", "pim-verify", "transfer-budget-check", "progress-verify",
		"incremental-grade", "dataflow-linear-check", "metamorphic-check", "sparse-format-check", "sparse-lower",
		"sparse-composition", "density-grade")
	place := arts.get("pim-place").items[0].get("result")
	// Filtering where the table lives moves only the mask.
	if s := place.get("sides").items; len(s) != 3 || s[0].text != "pim" {
		t.Fatalf("placement %+v", s)
	}
	if n, _ := arts.get("progress-verify").items[0].get("result").get("notifications").uintValue(); n != 1 {
		t.Fatalf("notifications %d", n)
	}
	if n, _ := arts.get("incremental-grade").items[0].get("result").get("incremental").uintValue(); n != 4 {
		t.Fatalf("incremental work %d", n)
	}
	if mm := arts.get("metamorphic-check").items; len(mm) != 2 {
		t.Fatalf("metamorphic %+v", mm)
	}
	f := arts.get("sparse-format-check").items[0].get("result")
	if r, _ := f.get("rows").uintValue(); r != 3 {
		t.Fatalf("matrix rows %d", r)
	}
	low := arts.get("sparse-lower").items
	if len(low) != 1 || low[0].get("Decl").text != "repeat" || !low[0].get("Hoisted").b {
		t.Fatalf("lowered %+v", low)
	}
}

// sparse-lower passes the compressed rows to the loop: repeat takes them
// as a parameter, and spmvMain builds them once.
func TestSparseLowerHoistsCompressedRows(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/kernels.hi")
	res := runPass(t, &pass.Context{}, "sparse-lower", m)
	if res.Status != pass.Transformed || res.Relation != pass.KernelReadmitted {
		t.Fatalf("sparse-lower: %s %s (%s)", res.Status, res.Relation, res.Reason)
	}
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	v := domains.Load(&md)
	rep := v.Decl("repeat")
	if len(rep.Params) != 5 || rep.Params[1].Name != "a$csr" {
		t.Fatalf("repeat params %v", rep.Params)
	}
	calls := map[string]int{}
	for _, d := range []string{"repeat", "spmvMain"} {
		var walk func(x *core.Term)
		walk = func(x *core.Term) {
			if x == nil {
				return
			}
			if x.Kind == core.KVar {
				calls[d+" "+x.Name]++
			}
			for _, a := range x.Args {
				walk(a)
			}
			for _, c := range x.Cases {
				walk(c.Body)
			}
		}
		walk(v.Decl(d).Body)
	}
	if calls["repeat std::sparse::spmv"] != 0 || calls["repeat std::sparse::csrSpmv"] != 1 || calls["repeat std::sparse::csrGet"] != 1 ||
		calls["repeat std::sparse::toCsr"] != 0 || calls["spmvMain std::sparse::toCsr"] != 1 {
		t.Fatalf("calls after the lowering %v", calls)
	}
}

func TestPIMDataflowSparseRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/pim_budget.hi", "transfer-budget-check", pim.DiagCode, "perform offload(tight)")
	rejectedAt(t, "../../testdata/reject/dataflow_progress.hi", "progress-verify", dataflow.DiagCode, `Notify "out" 0`)
	rejectedAt(t, "../../testdata/reject/dataflow_linear.hi", "dataflow-linear-check", dataflow.DiagCode, `Take "edges" "a" 0`)
	rejectedAt(t, "../../testdata/reject/sparse_duplicate.hi", "sparse-format-check", sparse.DiagCode, "MkEntry (Coord.mk 0 1) 9")
	rejectedAt(t, "../../testdata/reject/metamorphic_violation.hi", "metamorphic-check", sparse.DiagCode, "@[metamorphic(permute)]…")
}
