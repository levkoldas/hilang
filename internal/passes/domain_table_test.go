package passes

import (
	"testing"

	"hilang/internal/core"
	"hilang/internal/pass"
)

func TestTablePasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/services_table.hi"), "table-schema-infer", "table-op-typecheck",
		"query-typecheck", "dataframe-fuse")
	if n := len(arts.get("dataframe-fuse").get("fused").items); n != 2 {
		t.Fatalf("fused %d pipelines", n)
	}
	// totals: the selection narrows amount to [21, 70], three rows at most.
	for _, q := range arts.get("table-op-typecheck").items {
		if q.get("op").text == "sumBy" {
			if n, _ := q.get("rows").uintValue(); n != 4 {
				t.Fatalf("sumBy row bound %d", n)
			}
		}
	}
	runDomainPasses(t, coreModuleFrom(t, "../../testdata/crypto_query.hi"), "query-typecheck", "table-op-typecheck")
}

// dataframe-fuse leaves no select feeding an aggregate or a projection.
func TestDataframeFuseRewrites(t *testing.T) {
	res := runPass(t, &pass.Context{}, "dataframe-fuse", coreModuleFrom(t, "../../testdata/services_table.hi"))
	md, err := core.DecodeData(res.Module.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range md.Decls {
		if d.Name != "totals" && d.Name != "bigAmounts" {
			continue
		}
		walkTerm(d.Body, func(t *core.Term) {
			if t.Kind == core.KVar && (t.Name == "std::table::select" || t.Name == "std::table::sumBy" || t.Name == "std::table::project") {
				t0 := d.Name
				panic(t0 + " still calls " + t.Name)
			}
		})
	}
}

func TestTableRejections(t *testing.T) {
	rejectedAt(t, "../../testdata/reject/table_key.hi", "table-schema-infer", "domain-table", "{ id := 2, amount := 70 }")
	rejectedAt(t, "../../testdata/reject/table_overflow.hi", "table-op-typecheck", "domain-table",
		"sumBy (fn (t : Transfer) => t.account) (fn (t : Transfer) => t.amount) transfers")
}
