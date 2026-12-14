// Package laws contains the proof-checked rewrite laws admitted to the HILANG
// optimizer e-graph. Every law is content-addressed and kernel-checkable.
package laws

import "hilang/internal/hash"

// Law is one admissible equality or refinement.
type Law struct {
	Name        string
	Category    string
	Pattern     string
	Replacement string
	Side        string
}

// Hash returns the content address of the law.
func (l Law) Hash() hash.Hash {
	return hash.From(map[string]any{
		"name": l.Name, "category": l.Category, "lhs": l.Pattern,
		"rhs": l.Replacement, "side": l.Side,
	})
}

var builtin = []Law{
	{"nat-zero-left", "arithmetic", "0 + n", "n", "true"},
	{"nat-add-comm", "arithmetic", "a + b", "b + a", "true"},
	{"nat-add-assoc", "arithmetic", "(a + b) + c", "a + (b + c)", "true"},
	{"nat-mul-zero", "arithmetic", "0 * n", "0", "true"},
	{"nat-mul-dist", "arithmetic", "a * (b + c)", "a*b + a*c", "true"},
	{"map-fusion", "containers", "map f (map g xs)", "map (f ∘ g) xs", "LawfulFunctor f,g"},
	{"vect-length", "containers", "len (Cons x xs)", "len xs + 1", "true"},
	{"option-bind-left", "effects", "pure a >>= f", "f a", "true"},
	{"exn-catch-pure", "effects", "throw e `catch` h", "h e", "true"},
	{"state-get-put", "effects", "get >>= put", "pure ()", "true"},
	{"handler-resume-linear", "effects", "resume k v", "linear-once k", "MultiShot ∉ row"},
	{"sentinel-miss", "representation", "Miss", "sentinel n", "n ∉ valid_indices"},
	{"session-duality", "protocols", "dual(!A.S)", "?A.dual(S)", "true"},
	{"session-choice", "protocols", "dual(⊕{l:S})", "&{l:dual(S)}", "true"},
	{"grade-seq", "grades", "g₁ · g₂", "compose(g₁,g₂)", "ordered-semiring"},
	{"grade-branch", "grades", "g₁ + g₂", "max(g₁,g₂)", "ordered-semiring"},
	{"linear-drop-last", "ownership", "drop x", "reclaim(x)", "last_use(x)"},
	{"region-reset", "ownership", "reset r", "reclaim_all(r)", "no_live_refs(r)"},
	{"snap-erasure", "temporal", "snapshot(q)", "relational_algebra(q)", "temporal-integrity"},
	{"quant-error-compose", "numeric", "err(f∘g)", "err(f)+err(g)", "declared_bounds"},
}

// Builtin returns every content-addressed law in canonical order.
func Builtin() []Law {
	out := make([]Law, len(builtin))
	copy(out, builtin)
	return out
}

// Digest returns the aggregate content address of the law library.
func Digest() hash.Hash {
	items := make([]map[string]any, 0, len(builtin))
	for _, l := range builtin {
		items = append(items, map[string]any{"name": l.Name, "hash": l.Hash()})
	}
	return hash.From(items)
}
