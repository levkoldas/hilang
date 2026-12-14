package passes

import "testing"

func TestRepoPasses(t *testing.T) {
	arts := runDomainPasses(t, coreModuleFrom(t, "../../testdata/switch_repo.hi"), "repo-graph-build", "spec-index",
		"proof-state-retrieve", "lsp-verify-loop")
	// An edit of len invalidates the lemmas about it, not double's.
	inv := arts.get("repo-graph-build").get("invalidates").get("len").items
	var names []string
	for _, x := range inv {
		names = append(names, x.text)
	}
	if len(names) != 3 || names[0] != "len" || names[1] != "len_nonneg" || names[2] != "len_cons" {
		t.Fatalf("len invalidates %v", names)
	}
	if ls := arts.get("spec-index").get("double").items; len(ls) != 2 {
		t.Fatalf("lemmas about double %+v", ls)
	}
	// len_cons is about len: the retrieval ranks len_nonneg first.
	if top := arts.get("proof-state-retrieve").get("len_cons").items; len(top) == 0 || top[0].text != "len_nonneg" {
		t.Fatalf("retrieved %+v", top)
	}
	for goal, s := range arts.get("lsp-verify-loop").fields {
		if s.get("proved").kind != cBool || !s.get("proved").b {
			t.Fatalf("%s not repaired: %+v", goal, s)
		}
	}
}
