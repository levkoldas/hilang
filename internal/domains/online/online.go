// Package online implements the online-algorithm passes of §33.4 for
// paging: competitive analysis against Belady's offline optimum,
// lookahead discipline, workload assumptions, phase (dual) witnesses,
// randomized-marking bounds and adversarial lower bounds.
//
// The problems are the program's std::online `Online` operations: a
// `Pager` (policy, cache size, lookahead, claimed ratio), its request
// sequence and a `WorkingSet` assumption.
package online

import (
	"fmt"
	"strconv"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected online algorithm.
const DiagCode = "domain-online"

type Problem struct {
	Decl      string
	Span      ir.Span // the pager declaration
	Algorithm string
	K         int
	Lookahead int
	Alpha     float64
	Additive  int
	Requests  []string
	WS, Win   int
}

var policies = map[string]string{"Lru": "lru", "Fifo": "fifo", "RandomMarking": "marking", "Belady": "belady"}

// Extract reads the std::online `Online` operations of each declaration:
// its pager, request sequence and working-set assumption.
func Extract(v *domains.View) ([]Problem, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Problem
	for _, t := range v.Events("Online") {
		pr := Problem{Decl: t.Decl, Span: t.Span}
		active := false
		for _, ev := range t.Events {
			if len(ev.Values) != 1 {
				continue
			}
			x := ev.Values[0]
			switch ev.Op {
			case "pager":
				pr.Span = ev.Span
				pol, err := r.Field(x, "policy", ev.Span)
				if err != nil {
					return nil, err
				}
				pr.Algorithm = policies[typed.Ctor(pol)]
				for name, dst := range map[string]*int{"cacheSize": &pr.K, "lookahead": &pr.Lookahead, "additive": &pr.Additive} {
					n, err := r.IntField(x, name, ev.Span)
					if err != nil {
						return nil, err
					}
					*dst = int(n)
				}
				ratio, err := r.IntField(x, "ratioPermille", ev.Span)
				if err != nil {
					return nil, err
				}
				pr.Alpha = float64(ratio) / 1000
			case "requests":
				pages, err := r.Ints(x, ev.Span, "the requested pages")
				if err != nil {
					return nil, err
				}
				for _, p := range pages {
					pr.Requests = append(pr.Requests, strconv.FormatInt(p, 10))
				}
			case "workingSet":
				ws, err := r.IntField(x, "pages", ev.Span)
				if err != nil {
					return nil, err
				}
				win, err := r.IntField(x, "window", ev.Span)
				if err != nil {
					return nil, err
				}
				pr.WS, pr.Win = int(ws), int(win)
			default:
				continue
			}
			active = true
		}
		if active {
			out = append(out, pr)
		}
	}
	return out, nil
}

// Faults runs a paging algorithm and counts misses. Belady evicts the
// page requested furthest in the future, which is optimal (Belady 1966).
// Marking evicts an unmarked page chosen by the seeded generator (random
// marking, Fiat et al. 1991); with rng nil it evicts the least recently
// used unmarked page.
func Faults(alg string, k int, reqs []string, rng func(int) int) (int, error) {
	cache := map[string]int{} // page → last use / insertion time
	marked := map[string]bool{}
	faults := 0
	for t, p := range reqs {
		if _, hit := cache[p]; hit {
			if alg == "lru" || alg == "marking" {
				cache[p] = t
			}
			marked[p] = true
			continue
		}
		faults++
		if len(cache) == k {
			var victim string
			switch alg {
			case "lru", "fifo":
				best := -1
				for q, at := range cache {
					if best < 0 || at < best || (at == best && q < victim) {
						victim, best = q, at
					}
				}
			case "belady":
				far := -1
				for q := range cache {
					next := len(reqs) + 1
					for u := t + 1; u < len(reqs); u++ {
						if reqs[u] == q {
							next = u
							break
						}
					}
					if next > far || (next == far && q < victim) {
						victim, far = q, next
					}
				}
			case "marking":
				var unmarked []string
				for q := range cache {
					if !marked[q] {
						unmarked = append(unmarked, q)
					}
				}
				if len(unmarked) == 0 {
					marked = map[string]bool{} // new phase
					for q := range cache {
						unmarked = append(unmarked, q)
					}
				}
				sortStrings(unmarked)
				if rng != nil {
					victim = unmarked[rng(len(unmarked))]
				} else {
					best := -1
					for _, q := range unmarked {
						if best < 0 || cache[q] < best {
							victim, best = q, cache[q]
						}
					}
				}
			default:
				return 0, fmt.Errorf("online: unknown algorithm %q", alg)
			}
			delete(cache, victim)
			delete(marked, victim)
		}
		cache[p] = t
		marked[p] = true
	}
	return faults, nil
}

func sortStrings(xs []string) {
	for i := 1; i < len(xs); i++ {
		for j := i; j > 0 && xs[j] < xs[j-1]; j-- {
			xs[j], xs[j-1] = xs[j-1], xs[j]
		}
	}
}

// CheckLookahead prevents use of future requests in online mode
// ("lookahead-grade"): Belady reads the whole future, so it is admissible
// only with unbounded lookahead (declared −1 means none granted).
func (p Problem) CheckLookahead() (string, error) {
	if p.Lookahead < -1 {
		return "", domains.Diagnostic(DiagCode, p.Span, "%s: invalid lookahead %d", p.Decl, p.Lookahead)
	}
	switch p.Algorithm {
	case "belady":
		if p.Lookahead < len(p.Requests) {
			return "", domains.Diagnostic(DiagCode, p.Span, "%s: belady reads the future but lookahead is %d", p.Decl, p.Lookahead)
		}
		return "offline", nil
	case "lru", "fifo", "marking":
		return "online", nil
	}
	return "", domains.Diagnostic(DiagCode, p.Span, "%s: unknown algorithm %q", p.Decl, p.Algorithm)
}

// TheoreticalRatio is the tight competitive ratio: k for LRU/FIFO
// (Sleator & Tarjan 1985) and deterministic marking, 2H_k for random
// marking, 1 for Belady.
func (p Problem) TheoreticalRatio(randomized bool) float64 {
	switch p.Algorithm {
	case "belady":
		return 1
	case "marking":
		if randomized {
			return 2 * harmonic(p.K)
		}
	}
	return float64(p.K)
}

func harmonic(k int) float64 {
	h := 0.0
	for i := 1; i <= k; i++ {
		h += 1 / float64(i)
	}
	return h
}

// CheckCompetitive proves the relational bound ALG ≤ α·OPT + β
// ("competitive-type-check"): α must be at least the algorithm's tight
// ratio and the trace must satisfy it against Belady.
func (p Problem) CheckCompetitive() (int, int, error) {
	if p.K < 1 {
		return 0, 0, domains.Diagnostic(DiagCode, p.Span, "%s: cache size must be positive", p.Decl)
	}
	randomized := p.Algorithm == "marking"
	if p.Alpha < p.TheoreticalRatio(randomized)-1e-9 {
		return 0, 0, domains.Diagnostic(DiagCode, p.Span, "%s: claimed ratio %.3f below the tight bound %.3f", p.Decl, p.Alpha, p.TheoreticalRatio(randomized))
	}
	alg, err := Faults(p.Algorithm, p.K, p.Requests, nil)
	if err != nil {
		return 0, 0, err
	}
	opt, _ := Faults("belady", p.K, p.Requests, nil)
	if float64(alg) > p.Alpha*float64(opt)+float64(p.Additive) {
		return alg, opt, domains.Diagnostic(DiagCode, p.Span, "%s: %d faults exceed %.3f·%d + %d", p.Decl, alg, p.Alpha, opt, p.Additive)
	}
	return alg, opt, nil
}

// CheckWorkload verifies the workload assumption ("env-assumption-check").
func (p Problem) CheckWorkload() error {
	if p.Win <= 0 {
		return nil
	}
	for i := 0; i+p.Win <= len(p.Requests); i++ {
		set := map[string]bool{}
		for _, r := range p.Requests[i : i+p.Win] {
			set[r] = true
		}
		if len(set) > p.WS {
			return domains.Diagnostic(DiagCode, p.Span, "%s: window at %d touches %d pages > %d", p.Decl, i, len(set), p.WS)
		}
	}
	return nil
}

// Phases synthesizes the dual witness of the k-competitiveness proof
// ("potential-dual-synth"): the k-phase partition (each phase is a maximal
// run with k distinct pages). Any marking-class algorithm (LRU included)
// faults at most k times per phase, while OPT faults at least once per
// phase after the first, since each phase plus the next request touches
// k+1 distinct pages. The witness is checked against both counts.
func (p Problem) Phases() ([]int, error) {
	var starts []int
	set := map[string]bool{}
	for i, r := range p.Requests {
		if !set[r] && len(set) == p.K {
			set = map[string]bool{}
		}
		if len(set) == 0 {
			starts = append(starts, i)
		}
		set[r] = true
	}
	alg, err := Faults(p.Algorithm, p.K, p.Requests, nil)
	if err != nil {
		return nil, err
	}
	opt, _ := Faults("belady", p.K, p.Requests, nil)
	phases := len(starts)
	if p.Algorithm != "fifo" && p.Algorithm != "belady" && alg > p.K*phases {
		return starts, domains.Diagnostic(DiagCode, p.Span, "%s: %d faults exceed k per phase (%d phases)", p.Decl, alg, phases)
	}
	if phases > 0 && opt < phases-1 {
		return starts, domains.Diagnostic(DiagCode, p.Span, "%s: OPT %d below the phase lower bound %d", p.Decl, opt, phases-1)
	}
	return starts, nil
}

// ExpectedMarkingBound bounds randomized marking's expected faults
// ("prob-competitive-check"): phase i with m_i new pages costs at most
// m_i·(H_k − H_{m_i} + 1) in expectation (Fiat et al., J. Alg. 1991), and
// OPT ≥ ½·Σ m_i, giving the 2H_k ratio. Returns the bound and OPT's lower
// bound, and checks a 64-seed empirical mean against the bound.
func (p Problem) ExpectedMarkingBound() (float64, float64, error) {
	if p.K < 1 {
		return 0, 0, domains.Diagnostic(DiagCode, p.Span, "%s: cache size must be positive", p.Decl)
	}
	if p.Algorithm == "marking" && p.Alpha > 0 && p.Alpha < p.TheoreticalRatio(true)-1e-9 {
		return 0, 0, domains.Diagnostic(DiagCode, p.Span, "%s: claimed randomized ratio %.3f below 2H_%d = %.3f", p.Decl, p.Alpha, p.K, p.TheoreticalRatio(true))
	}
	var bound, newTotal float64
	prev := map[string]bool{}
	cur := map[string]bool{}
	m := 0
	flush := func() {
		bound += float64(m) * (harmonic(p.K) - harmonic(m) + 1)
		newTotal += float64(m)
	}
	for _, r := range p.Requests {
		if !cur[r] && len(cur) == p.K {
			flush()
			prev, cur, m = cur, map[string]bool{}, 0
		}
		if !cur[r] {
			cur[r] = true
			if !prev[r] {
				m++
			}
		}
	}
	flush()
	var mean float64
	for seed := range 64 {
		s := uint64(seed)*0x9E3779B97F4A7C15 + 1
		f, err := Faults("marking", p.K, p.Requests, func(n int) int {
			s ^= s << 13
			s ^= s >> 7
			s ^= s << 17
			return int(s % uint64(n))
		})
		if err != nil {
			return 0, 0, err
		}
		mean += float64(f) / 64
	}
	if mean > bound+1e-9 {
		return bound, newTotal / 2, domains.Diagnostic(DiagCode, p.Span, "%s: random marking averaged %.2f faults above the bound %.2f", p.Decl, mean, bound)
	}
	return bound, newTotal / 2, nil
}

// LowerBound certifies the optimal-ratio lower bound for deterministic
// algorithms ("lower-bound-check"): the adversary over k+1 pages always
// requests the page the algorithm lacks, so ALG faults on every request
// while OPT (Belady) faults at most once per k; the measured ratio tends
// to k, and a claimed α below it is ill-typed.
func (p Problem) LowerBound() (float64, error) {
	if p.Algorithm == "belady" || p.K < 1 {
		return 1, nil
	}
	if p.Algorithm == "marking" {
		// Randomized paging lower bound: H_k (Fiat et al. 1991).
		lb := harmonic(p.K)
		if p.Alpha > 0 && p.Alpha < lb-1e-9 {
			return lb, domains.Diagnostic(DiagCode, p.Span, "%s: claimed randomized ratio %.3f below lower bound H_%d = %.3f", p.Decl, p.Alpha, p.K, lb)
		}
		return lb, nil
	}
	pages := make([]string, p.K+1)
	for i := range pages {
		pages[i] = fmt.Sprintf("a%d", i)
	}
	var reqs []string
	n := 40 * p.K
	for len(reqs) < n {
		// Find the page the algorithm is missing after the prefix.
		f1, err := Faults(p.Algorithm, p.K, reqs, nil)
		if err != nil {
			return 0, err
		}
		progressed := false
		for _, q := range pages {
			f2, err := Faults(p.Algorithm, p.K, append(append([]string(nil), reqs...), q), nil)
			if err != nil {
				return 0, err
			}
			if f2 > f1 {
				reqs = append(reqs, q)
				progressed = true
				break
			}
		}
		if !progressed {
			break
		}
	}
	alg, _ := Faults(p.Algorithm, p.K, reqs, nil)
	opt, _ := Faults("belady", p.K, reqs, nil)
	// Both pay k compulsory misses; the rest is the steady-state ratio.
	ratio := float64(alg-p.K) / float64(max(opt-p.K, 1))
	if p.Alpha > 0 && p.Alpha < ratio-1e-9 {
		return ratio, domains.Diagnostic(DiagCode, p.Span, "%s: claimed ratio %.3f below the certified lower bound %.3f", p.Decl, p.Alpha, ratio)
	}
	return ratio, nil
}
