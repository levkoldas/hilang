package passes

import (
	"hilang/internal/domains"
	"hilang/internal/domains/repo"
)

// repoReport runs fn on the module as a proof-aware repository; the
// result is also the manifest's report.
func repoReport(fn func(*repo.Repo) map[string]any) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		r, ok, err := repo.Extract(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		out := fn(r)
		return domainOutcome{artifact: out, fields: out}, true, nil
	}
}

// The proof-aware repository passes (§28.4) read the module's
// declarations, theorems and kernel (internal/domains/repo).
var repoDomain = domainTable{
	location: "internal/domains/repo",
	subject:  "theorem for this pass",
	passes: map[string]domainPass{
		"repo-graph-build": {class: Report, run: repoReport(func(r *repo.Repo) map[string]any {
			g := r.Build()
			return map[string]any{"modules": stringsMap(g.Modules), "digests": g.Digests, "invalidates": stringsMap(g.Invalidates)}
		})},
		"spec-index": {class: Report, run: repoReport(func(r *repo.Repo) map[string]any { return stringsMap(r.Index()) })},
		"proof-state-retrieve": {class: Report, run: repoReport(func(r *repo.Repo) map[string]any {
			out := map[string]any{}
			for goal, hits := range r.Retrieve() {
				names := make([]string, len(hits))
				for i, h := range hits {
					names[i] = h.Lemma
				}
				out[goal] = names
			}
			return out
		})},
		"lsp-verify-loop": {class: Report, run: repoReport(func(r *repo.Repo) map[string]any {
			out := map[string]any{}
			for _, s := range r.Loop() {
				out[s.Goal] = map[string]any{"rounds": uint64(s.Rounds), "proved": s.Proved, "script": s.Script, "diagnostics": s.Diagnostics}
			}
			return out
		})},
	},
}

func stringsMap(m map[string][]string) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = nonNilStrings(v)
	}
	return out
}
