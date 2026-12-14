// Package repo implements the proof-aware repository passes of §28.4 over
// the module's real declarations, theorems and kernel: the declaration
// and module dependency graph with the declarations an edit invalidates,
// the index of lemmas by the declarations and operators their formal
// statements mention, TF-IDF retrieval of the lemmas relevant to each
// goal, and an edit–check–repair session per goal driven by the kernel's
// diagnostics and the retrieved lemmas.
package repo

import (
	"cmp"
	"math"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/proof"
	"hilang/internal/domains/typed"
	"hilang/internal/hash"
)

// DiagCode is the diagnostic code of the repository passes.
const DiagCode = "domain-repo"

// Repo is the module as a repository.
type Repo struct {
	View *domains.View
	Lib  *proof.Library
	// Deps are each declaration's dependencies (the declarations its
	// type, body and proof mention).
	Deps map[string][]string
	// Lemmas are the local theorems in declaration order.
	Lemmas []proof.Theorem
}

// Extract reads the module's declarations and theorems; ok is false when
// it has no theorem.
func Extract(v *domains.View) (*Repo, bool, error) {
	lib, ok, err := proof.Extract(v)
	if err != nil || !ok {
		return nil, ok, err
	}
	r := &Repo{View: v, Lib: lib, Deps: map[string][]string{}}
	for _, t := range lib.Theorems {
		if t.Local {
			r.Lemmas = append(r.Lemmas, t)
		}
	}
	if len(r.Lemmas) == 0 {
		return nil, false, nil
	}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		r.Deps[d.Name] = r.references(d)
	}
	for _, t := range r.Lemmas {
		r.Deps[t.Decl.Name] = sorted(append(slices.Clone(r.Deps[t.Decl.Name]), append(t.TypeDeps, t.ProofDeps...)...))
	}
	return r, true, nil
}

func sorted(xs []string) []string {
	slices.Sort(xs)
	return slices.Compact(xs)
}

// references are the declarations d's type and body mention.
func (r *Repo) references(d *core.Decl) []string {
	var out []string
	visit := func(t *core.Term) {
		typed.Walk(t, func(s *core.Term) {
			if s.Kind == core.KVar && s.Name != d.Name && r.View.Decl(s.Name) != nil {
				out = append(out, s.Name)
			}
		})
	}
	for _, p := range d.Params {
		if p != nil {
			visit(p.Type)
		}
	}
	visit(d.Result)
	visit(d.Body)
	return sorted(out)
}

// module is the module a declaration belongs to: its path, or the
// module's own for a local declaration.
func (r *Repo) module(name string) string {
	if i := strings.LastIndex(name, "::"); i >= 0 {
		return name[:i]
	}
	return r.View.Module
}

// Graph is repo-graph-build's result.
type Graph struct {
	// Modules maps each module to the modules its declarations use.
	Modules map[string][]string `json:"modules"`
	// Digests are the content addresses of the local declarations.
	Digests map[string]string `json:"digests"`
	// Invalidates maps each local declaration to the local declarations
	// an edit of it makes the kernel recheck (itself and everything that
	// reaches it), in declaration order.
	Invalidates map[string][]string `json:"invalidates"`
}

// Build builds the declaration and module graph ("repo-graph-build"):
// module edges from the declarations' references, a content address per
// local declaration, and for each one the reverse-reachable set an edit
// invalidates.
func (r *Repo) Build() Graph {
	g := Graph{Modules: map[string][]string{}, Digests: map[string]string{}, Invalidates: map[string][]string{}}
	rev := map[string][]string{}
	var local []string
	for i := range r.View.Data.Decls {
		d := &r.View.Data.Decls[i]
		from := r.module(d.Name)
		if _, ok := g.Modules[from]; !ok {
			g.Modules[from] = []string{}
		}
		for _, dep := range r.Deps[d.Name] {
			if to := r.module(dep); to != from {
				g.Modules[from] = append(g.Modules[from], to)
			}
			rev[dep] = append(rev[dep], d.Name)
		}
		if !strings.Contains(d.Name, "::") {
			local = append(local, d.Name)
			body := ""
			if d.Body != nil {
				body = d.Body.String()
			}
			if d.Proof != nil {
				body += proof.RenderProof(d.Proof)
			}
			g.Digests[d.Name] = hash.From(map[string]any{"name": d.Name, "kind": d.Kind, "type": typeOf(d), "body": body, "deps": r.Deps[d.Name]}).String()
		}
	}
	for m := range g.Modules {
		g.Modules[m] = sorted(g.Modules[m])
	}
	for _, name := range local {
		seen := map[string]bool{name: true}
		work := []string{name}
		for len(work) > 0 {
			x := work[len(work)-1]
			work = work[:len(work)-1]
			for _, u := range rev[x] {
				if !seen[u] {
					seen[u] = true
					work = append(work, u)
				}
			}
		}
		var out []string
		for _, l := range local {
			if seen[l] {
				out = append(out, l)
			}
		}
		g.Invalidates[name] = out
	}
	return g
}

func typeOf(d *core.Decl) string {
	var b strings.Builder
	for _, p := range d.Params {
		if p != nil {
			b.WriteString(p.Name + ":" + p.Type.String() + " ")
		}
	}
	if d.Result != nil {
		b.WriteString(d.Result.String())
	}
	return b.String()
}

// operators are the operator tokens of a canonical statement.
var operators = []string{"≤", "≥", "≠", "<", ">", "=", "+", "-", "*", "/", "%", "∧", "∨", "¬", "→"}

// terms is the bag of index terms of a statement: the declarations it
// mentions and the operators it uses.
func (r *Repo) terms(t proof.Theorem) []string {
	out := slices.Clone(t.TypeDeps)
	for _, op := range operators {
		for range strings.Count(t.Statement, op) {
			out = append(out, op)
		}
	}
	return out
}

// Index indexes the lemmas by their terms ("spec-index"): each
// declaration or operator a statement mentions maps to the lemmas whose
// statements mention it.
func (r *Repo) Index() map[string][]string {
	inv := map[string][]string{}
	for _, t := range r.Lemmas {
		for _, w := range sorted(r.terms(t)) {
			inv[w] = append(inv[w], t.Decl.Name)
		}
	}
	return inv
}

// idf is the inverse document frequency of each term over the lemmas.
func (r *Repo) idf() map[string]float64 {
	df := map[string]int{}
	for _, t := range r.Lemmas {
		for _, w := range sorted(r.terms(t)) {
			df[w]++
		}
	}
	n := float64(len(r.Lemmas))
	out := map[string]float64{}
	for w, d := range df {
		out[w] = math.Log((n+1)/(float64(d)+1)) + 1
	}
	return out
}

func vector(words []string, idf map[string]float64) map[string]float64 {
	v := map[string]float64{}
	for _, w := range words {
		v[w] += idf[w]
	}
	return v
}

func cosine(a, b map[string]float64) float64 {
	dot, na, nb := 0.0, 0.0, 0.0
	for w, x := range a {
		dot += x * b[w]
		na += x * x
	}
	for _, x := range b {
		nb += x * x
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / math.Sqrt(na*nb)
}

// Hit is one retrieved lemma.
type Hit struct {
	Lemma string  `json:"lemma"`
	Score float64 `json:"score"`
}

// TopK is the number of lemmas retrieved per goal.
const TopK = 3

// Retrieve ranks, for each goal (each local theorem), the other lemmas
// declared before it by TF-IDF cosine similarity of their statements'
// terms (Salton & Buckley 1988) and keeps the best TopK with a nonzero
// score ("proof-state-retrieve").
func (r *Repo) Retrieve() map[string][]Hit {
	idf := r.idf()
	out := map[string][]Hit{}
	for gi, goal := range r.Lemmas {
		q := vector(r.terms(goal), idf)
		var hits []Hit
		for _, l := range r.Lemmas[:gi] {
			if s := cosine(q, vector(r.terms(l), idf)); s > 0 {
				hits = append(hits, Hit{Lemma: l.Decl.Name, Score: math.Round(s*1000) / 1000})
			}
		}
		slices.SortStableFunc(hits, func(a, b Hit) int {
			if c := cmp.Compare(b.Score, a.Score); c != 0 {
				return c
			}
			return strings.Compare(a.Lemma, b.Lemma)
		})
		out[goal.Decl.Name] = hits[:min(len(hits), TopK)]
	}
	return out
}

// Session is one goal's edit–check–repair session.
type Session struct {
	Goal        string   `json:"goal"`
	Rounds      int      `json:"rounds"`
	Diagnostics []string `json:"diagnostics"`
	Script      string   `json:"script"`
	Proved      bool     `json:"proved"`
}

// Loop drives an agent's edit–check–repair session on every goal
// ("lsp-verify-loop"): each round edits the goal's proof script and asks
// the kernel to check it; a rejected script's diagnostic is recorded and
// the next round repairs with the next candidate: the automation alone,
// then the retrieved lemmas as rewrite rules, then induction on each
// parameter of inductive type followed by the automation with each lemma. The session ends
// at the first script the kernel accepts, within a bound of rounds.
func (r *Repo) Loop() []Session {
	prover := r.Lib.Prover()
	hits := r.Retrieve()
	var out []Session
	for _, t := range r.Lemmas {
		s := Session{Goal: t.Decl.Name, Diagnostics: []string{}}
		var candidates [][]core.Tactic
		candidates = append(candidates, nil)
		for _, h := range hits[t.Decl.Name] {
			candidates = append(candidates, []core.Tactic{{Name: "simp", Args: []string{h.Lemma}}})
		}
		for _, p := range t.Decl.Params {
			if p == nil || p.Type == nil {
				continue
			}
			if d := r.View.Decl(typed.Head(p.Type)); d == nil || d.Kind != "data" {
				continue // induction is over inductive data
			}
			candidates = append(candidates, []core.Tactic{{Name: "induction", Args: []string{p.Name}}, {Name: "simp"}})
		}
		for _, c := range candidates {
			s.Rounds++
			if _, err := prover.Prove(t.Decl.Name, c); err != nil {
				s.Diagnostics = append(s.Diagnostics, err.Error())
				continue
			}
			s.Script, s.Proved = render(c), true
			break
		}
		out = append(out, s)
	}
	return out
}

func render(ts []core.Tactic) string {
	if len(ts) == 0 {
		return "(automation)"
	}
	parts := make([]string, len(ts))
	for i, t := range ts {
		parts[i] = strings.Join(append([]string{t.Name}, t.Args...), " ")
	}
	return strings.Join(parts, "; ")
}
