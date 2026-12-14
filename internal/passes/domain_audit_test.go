package passes

import (
	"strings"
	"testing"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/pass"
	"hilang/internal/query"
)

func TestIsabelleExportPassRuns(t *testing.T) {
	m := coreModuleFrom(t, "../../testdata/lemmas.hi")
	res := runPass(t, &pass.Context{}, "isabelle-export", m)
	if res.Status != pass.Domain {
		t.Fatalf("isabelle-export status = %s (%q), want domain", res.Status, res.Reason)
	}
	if len(res.Artifact) == 0 {
		t.Fatal("isabelle-export produced empty artifact")
	}
}

func TestOnlineChecksRejectUncoveredCases(t *testing.T) {
	cases := []struct {
		name string
		pass string
		src  string
	}{
		{
			name: "belady_no_lookahead",
			pass: "lookahead-grade",
			src: `module example::bad_lookahead where
  @[open] import std::online
  total fn pager : Unit ! {Online}
    = let a = perform pager({ policy := Belady, cacheSize := 2, lookahead := 0, ratioPermille := 1000, additive := 0 }) in
      perform requests(Cons 1 (Cons 2 (Cons 3 Nil)))
`,
		},
		{
			name: "working_set_exceeded",
			pass: "env-assumption-check",
			src: `module example::bad_ws where
  @[open] import std::online
  total fn pager : Unit ! {Online}
    = let a = perform pager({ policy := Lru, cacheSize := 2, lookahead := 0, ratioPermille := 2000, additive := 0 }) in
      let b = perform workingSet({ pages := 2, window := 3 }) in
      perform requests(Cons 1 (Cons 2 (Cons 3 Nil)))
`,
		},
		{
			name: "lower_bound_violated",
			pass: "lower-bound-check",
			src: `module example::bad_lb where
  @[open] import std::online
  total fn pager : Unit ! {Online}
    = let a = perform pager({ policy := Lru, cacheSize := 3, lookahead := 0, ratioPermille := 2000, additive := 0 }) in
      perform requests(Cons 1 (Cons 2 (Cons 3 (Cons 4 Nil))))
`,
		},
		{
			name: "prob_competitive_below_2Hk",
			pass: "prob-competitive-check",
			src: `module example::bad_prob where
  @[open] import std::online
  total fn pager : Unit ! {Online}
    = let a = perform pager({ policy := RandomMarking, cacheSize := 4, lookahead := 0, ratioPermille := 1000, additive := 0 }) in
      perform requests(Cons 1 (Cons 2 (Cons 3 (Cons 4 (Cons 5 Nil)))))
`,
		},
	}
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := elaborate(t, tc.src)
			p, ok := r.Get(tc.pass)
			if !ok {
				t.Fatalf("missing pass %s", tc.pass)
			}
			if _, err := pass.Execute(&pass.Context{}, p, m); err == nil {
				t.Fatalf("expected %s to reject %s", tc.pass, tc.name)
			}
		})
	}
}

func TestCFProtectCertifiedWithAndWithoutIBT(t *testing.T) {
	src := `module example::cfp where
  total fn main (n : Int) : Int = n + 1
`
	m, err := core.Elaborate([]byte(src), hash.Bytes([]byte(src)))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.DecodeData(m.Data)
	if err != nil {
		t.Fatal(err)
	}
	for _, spec := range []string{"x86-64", "x86-64,+ibt,+shstk"} {
		cpu, err := backend.ParseCPU(backend.X86_64, spec, nil)
		if err != nil {
			t.Fatal(err)
		}
		store, err := query.NewStore("")
		if err != nil {
			t.Fatal(err)
		}
		eng := query.NewEngine(store)
		backend.RegisterQueries(eng)
		_, rep, err := backend.Emit(md, m.Hash, backend.Options{
			Target: backend.X86_64,
			CPU:    cpu,
			Opt:    4,
		}, eng)
		if err != nil {
			t.Fatalf("Emit(%s): %v", spec, err)
		}
		found := false
		for _, v := range rep.Validation {
			if v.Pass == "cf-protect" {
				found = true
				if v.Unverified != "" {
					t.Fatalf("cf-protect unverified for %s: %s", spec, v.Unverified)
				}
			}
		}
		if !found {
			t.Fatalf("no cf-protect validation record for %s", spec)
		}
	}
	// Verify classification markdown lists cf-protect as backend.
	cls := string(Classification(passSpecs))
	if !strings.Contains(cls, "| `cf-protect` | 4.4 | backend |") {
		t.Fatalf("cf-protect not classified as backend in pass-classification.md")
	}
}
