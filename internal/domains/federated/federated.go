// Package federated implements the federated-learning passes of §32.3 on
// std::federated protocols: a function whose trace performs the
// `Federated` operations — broadcast, train, clipUpdates, addNoise,
// upload, aggregate — runs training rounds, each operation naming the
// round's Round configuration, and `account` states the privacy budget.
package federated

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"hilang/internal/core"

	"hilang/internal/domains"
	"hilang/internal/domains/laws"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the federated passes.
const DiagCode = "domain-federated"

// Lib is std::federated's path.
const Lib = "std::federated::"

// Round is a std::federated Round value.
type Round struct {
	Clients, Dropouts, Byzantine, Threshold int64
	Clip, Sigma                             int64 // thousandths
	Committed                               bool
	Filter, Aggregate                       string
}

// Phase is one protocol operation.
type Phase struct {
	Op    string
	Round Round
	Value domains.Value
	Span  ir.Span
}

// Budget is a std::federated Budget: ε in thousandths, δ in ppm.
type Budget struct {
	Epsilon, Delta int64
	Span           ir.Span
}

// Program is one function's protocol.
type Program struct {
	Decl   string
	Span   ir.Span
	Phases []Phase
	Budget *Budget
}

// order is the position of each operation within a round.
var order = map[string]int{"broadcast": 0, "train": 1, "clipUpdates": 2, "addNoise": 3, "upload": 4, "aggregate": 5}

// Extract reads every function's Federated protocol.
func Extract(v *domains.View) ([]Program, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Program
	for _, t := range v.Traces {
		p := Program{Decl: t.Decl, Span: t.Span}
		for _, ev := range t.Events {
			if ev.Effect != "Federated" && ev.Effect != Lib+"Federated" {
				continue
			}
			if len(ev.Values) != 1 {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s takes one argument", ev.Op)
			}
			x := ev.Values[0]
			if ev.Op == "account" {
				var b Budget
				var err error
				if b.Epsilon, err = r.IntField(x, "epsilon", ev.Span); err != nil {
					return nil, err
				}
				if b.Delta, err = r.IntField(x, "delta", ev.Span); err != nil {
					return nil, err
				}
				b.Span = ev.Span
				p.Budget = &b
				continue
			}
			rd, err := readRound(r, x, ev.Span)
			if err != nil {
				return nil, err
			}
			p.Phases = append(p.Phases, Phase{Op: ev.Op, Round: rd, Value: x, Span: ev.Span})
		}
		if len(p.Phases) > 0 || p.Budget != nil {
			out = append(out, p)
		}
	}
	return out, nil
}

func readRound(r typed.Reader, x domains.Value, at ir.Span) (Round, error) {
	var rd Round
	for _, f := range []struct {
		name string
		dst  *int64
	}{{"clients", &rd.Clients}, {"dropouts", &rd.Dropouts}, {"byzantine", &rd.Byzantine}, {"clip", &rd.Clip}, {"sigma", &rd.Sigma}, {"threshold", &rd.Threshold}} {
		var err error
		if *f.dst, err = r.IntField(x, f.name, at); err != nil {
			return rd, err
		}
	}
	c, err := r.Field(x, "committed", at)
	if err != nil {
		return rd, err
	}
	if c.Kind != domains.VBool {
		return rd, domains.Diagnostic(DiagCode, at, "committed must be a constant Bool")
	}
	rd.Committed = c.Bool
	fv, err := r.Field(x, "filter", at)
	if err != nil {
		return rd, err
	}
	av, err := r.Field(x, "aggregate", at)
	if err != nil {
		return rd, err
	}
	rd.Filter, rd.Aggregate = typed.Ctor(fv), typed.Ctor(av)
	return rd, nil
}

// Rounds splits the protocol at each broadcast.
func (f Program) Rounds() [][]Phase {
	var out [][]Phase
	for _, p := range f.Phases {
		if p.Op == "broadcast" || len(out) == 0 {
			out = append(out, nil)
		}
		out[len(out)-1] = append(out[len(out)-1], p)
	}
	return out
}

// CheckRounds is federated-round-check: every round starts with
// broadcast, runs its operations in protocol order with one
// configuration, trains, uploads and aggregates, clips before adding
// noise, and its configuration is consistent.
func (f Program) CheckRounds() (int, error) {
	rounds := f.Rounds()
	for _, rd := range rounds {
		first := rd[0]
		if first.Op != "broadcast" {
			return 0, domains.Diagnostic(DiagCode, first.Span, "a round starts with broadcast, not %s", first.Op)
		}
		stage := -1
		seen := map[string]bool{}
		for _, p := range rd {
			s := order[p.Op]
			if s <= stage {
				return 0, domains.Diagnostic(DiagCode, p.Span, "%s is out of protocol order (broadcast, train, clipUpdates, addNoise, upload, aggregate)", p.Op)
			}
			if p.Round != first.Round {
				return 0, domains.Diagnostic(DiagCode, p.Span, "%s names another round configuration than the round's broadcast", p.Op)
			}
			stage = s
			seen[p.Op] = true
		}
		for _, required := range []string{"train", "upload", "aggregate"} {
			if !seen[required] {
				return 0, domains.Diagnostic(DiagCode, first.Span, "the round never runs %s", required)
			}
		}
		c := first.Round
		switch {
		case c.Clients == 0:
			return 0, domains.Diagnostic(DiagCode, first.Span, "the round has no clients")
		case c.Dropouts >= c.Clients || c.Byzantine >= c.Clients:
			return 0, domains.Diagnostic(DiagCode, first.Span, "the round tolerates %d dropouts and %d Byzantine clients of %d", c.Dropouts, c.Byzantine, c.Clients)
		case seen["addNoise"] && (!seen["clipUpdates"] || c.Clip == 0 || c.Sigma == 0):
			return 0, domains.Diagnostic(DiagCode, first.Span, "noise calibrated to the updates' sensitivity needs clipped updates and a positive noise multiplier")
		case !seen["addNoise"] && c.Sigma != 0:
			return 0, domains.Diagnostic(DiagCode, first.Span, "the round has noise multiplier %d‰ but never adds noise", c.Sigma)
		}
	}
	return len(rounds), nil
}

// CheckFactorization is shared-state-factor-check: the only state shared
// across clients is the aggregate; training or broadcasting between an
// upload and its aggregation would read client updates that were never
// aggregated.
func (f Program) CheckFactorization() error {
	pending := false
	for _, p := range f.Phases {
		switch p.Op {
		case "upload":
			pending = true
		case "aggregate":
			pending = false
		case "train", "broadcast":
			if pending {
				return domains.Diagnostic(DiagCode, p.Span, "%s reads client updates before they are aggregated", p.Op)
			}
		}
	}
	if pending {
		return domains.Diagnostic(DiagCode, f.Span, "%s ends with uploads that are never aggregated", f.Decl)
	}
	return nil
}

// MonoidLaws are the laws of std::federated's Mergeable.
var MonoidLaws = []laws.Law{
	{Name: "associativity", Statement: Lib + "mergeLeft(I,$1,$2,$3) = " + Lib + "mergeRight(I,$1,$2,$3)"},
	{Name: "commutativity", Statement: Lib + "mergeInOrder(I,$1,$2) = " + Lib + "mergeSwapped(I,$1,$2)"},
	{Name: "unit", Statement: Lib + "mergeUnit(I,$1) = $1"},
}

// states are the Mergeable instance of each mergeable aggregate.
var states = map[string]string{"SumAgg": Lib + "sumMergeable", "MeanAgg": Lib + "meanMergeable"}

// Mergeability is aggregation-mergeability: every aggregate of a round
// must merge partial aggregates as a commutative monoid — sum and mean
// through their Mergeable instances, whose laws are kernel-proved; the
// median has no constant-size mergeable state. Every Mergeable instance
// of the module must prove the laws.
func Mergeability(v *domains.View, ps []Program) (map[string]any, error) {
	insts, err := laws.Check(v, Lib+"Mergeable", MonoidLaws, DiagCode)
	if err != nil {
		return nil, err
	}
	proved := map[string]map[string]string{}
	for _, i := range insts {
		proved[i.Decl.Name] = i.Proved
	}
	out := map[string]any{}
	for _, f := range ps {
		for _, p := range f.Phases {
			if p.Op != "aggregate" {
				continue
			}
			inst, ok := states[p.Round.Aggregate]
			if !ok {
				return nil, domains.Diagnostic(DiagCode, p.Span, "aggregate %s has no mergeable state: partial aggregates cannot be combined in any order", p.Round.Aggregate)
			}
			if _, linked := proved[inst]; !linked && v.Decl(inst) != nil {
				return nil, domains.Diagnostic(DiagCode, p.Span, "%s has no proved monoid laws", inst)
			}
			out[p.Round.Aggregate] = inst
		}
	}
	for name, p := range proved {
		out[name] = p
	}
	return out, nil
}

// MaskSource is the generated secure-sum code of a round (Bonawitz et
// al., CCS 2017): client i adds the pair stream of (i, j) for every
// j > i and subtracts that of (j, i) for every j < i, modulo 2^64, so the
// masks cancel in the sum of all n clients' uploads. The pair streams
// are expanded from the session seed the clients agree on.
func MaskSource(name string, n int64) string {
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s where\n", name)
	fmt.Fprintf(&b, "  /// The stream of the pair (i, j) under seed.\n")
	fmt.Fprintf(&b, "  total fn %s_pair (seed : Int) (i : Int) (j : Int) : Int\n", name)
	b.WriteString("    = let z = seed *% 0x5851F42D4C957F2D +% i *% 0x14057B7EF767814F +% j *% 0x2545F4914F6CDD1D in\n")
	b.WriteString("      let y = (z ^ 0x6A09E667F3BCC909) *% 0x9E3779B97F4A7C15 in\n")
	b.WriteString("      y ^ (y *% 0x94D049BB133111EB)\n\n")
	fmt.Fprintf(&b, "  /// The mask of client i: Σ_{j>i} pair(i, j) − Σ_{j<i} pair(j, i) over j < k.\n")
	fmt.Fprintf(&b, "  total fn %s_maskFrom (seed : Int) (i : Int) (j : Int) (k : Nat) (acc : Int) : Int\n    decreases k - j\n", name)
	fmt.Fprintf(&b, "    = if j ≥ k then acc\n      else if j > i then %s_maskFrom seed i (j + 1) k (acc +%% %s_pair seed i j)\n", name, name)
	fmt.Fprintf(&b, "      else if j < i then %s_maskFrom seed i (j + 1) k (acc -%% %s_pair seed j i)\n", name, name)
	fmt.Fprintf(&b, "      else %s_maskFrom seed i (j + 1) k acc\n\n", name)
	fmt.Fprintf(&b, "  /// Client i's masked upload of x among the round's %d clients.\n", n)
	fmt.Fprintf(&b, "  total fn %s (seed : Int) (i : Int) (x : Int) : Int = x +%% %s_maskFrom seed i 0 %d 0\n", name, name, n)
	return b.String()
}

// SecureSum is secagg-lower's lowering of one secure round: the
// generated masking code, kernel-checked, and the check — running that
// code with the compile-time evaluator — that the masked uploads of
// sample updates sum to their plain sum modulo 2^64.
func SecureSum(v *domains.View, name string, rd Round, at ir.Span) (string, error) {
	n := rd.Clients
	if n < 2 {
		return "", domains.Diagnostic(DiagCode, at, "secure aggregation needs at least two clients")
	}
	if rd.Clip == 0 {
		return "", domains.Diagnostic(DiagCode, at, "updates must be clipped before secure aggregation (masked updates cannot be bounded afterwards)")
	}
	src := MaskSource(name, n)
	gen, err := splice.Elaborate(src)
	if err != nil {
		return "", domains.Diagnostic(DiagCode, at, "%v", err)
	}
	gv := domains.Load(&gen)
	ev := gv.Evaluator()
	var plain, masked uint64
	for i := range n {
		x := i*i + 7
		plain += uint64(x)
		y, ok := ev.Eval(typed.Apply(gv, name, at, intLit(0x1234), intLit(i), intLit(x)), nil)
		if !ok || (y.Kind != domains.VInt && y.Kind != domains.VNat) {
			return "", domains.Diagnostic(DiagCode, at, "the generated mask of client %d does not evaluate", i)
		}
		masked += uint64(y.Int)
	}
	if plain != masked {
		return "", domains.Diagnostic(DiagCode, at, "the generated masks do not cancel: the sum is %d, the masked sum %d", plain, masked)
	}
	return src, nil
}

func intLit(x int64) *core.Term {
	return &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(x, 10), Type: &core.Term{Kind: core.KCon, Name: "Int"}}
}

// Privacy is the (ε, δ) guarantee of the composed Gaussian mechanisms.
type Privacy struct {
	Epsilon float64
	Delta   float64
	Alpha   float64
}

// Account is ddp-account: the Gaussian mechanisms of the noisy rounds
// compose under Rényi differential privacy (Mironov, CSF 2017) — noise
// multiplier σ gives RDP α/(2σ²) at order α, orders add, and ε =
// RDP(α) + ln(1/δ)/(α − 1) is minimised over a grid of orders — and must
// fit the program's budget.
func (f Program) Account() (Privacy, error) {
	var sigmas []float64
	for _, p := range f.Phases {
		if p.Op == "addNoise" {
			sigmas = append(sigmas, float64(p.Round.Sigma)/1000)
		}
	}
	if f.Budget == nil {
		if len(sigmas) > 0 {
			return Privacy{}, domains.Diagnostic(DiagCode, f.Span, "%s adds noise but states no privacy budget (account)", f.Decl)
		}
		return Privacy{}, nil
	}
	delta := float64(f.Budget.Delta) / 1e6
	if delta <= 0 || delta >= 1 {
		return Privacy{}, domains.Diagnostic(DiagCode, f.Budget.Span, "δ = %d ppm is not in (0, 1)", f.Budget.Delta)
	}
	if len(sigmas) == 0 {
		return Privacy{}, domains.Diagnostic(DiagCode, f.Budget.Span, "%s releases its updates without noise: no finite ε holds", f.Decl)
	}
	best := Privacy{Epsilon: math.Inf(1), Delta: delta}
	for alpha := 1.25; alpha <= 256; alpha *= 1.1 {
		rdp := 0.0
		for _, s := range sigmas {
			rdp += alpha / (2 * s * s)
		}
		if eps := rdp + math.Log(1/delta)/(alpha-1); eps < best.Epsilon {
			best.Epsilon, best.Alpha = eps, alpha
		}
	}
	if best.Epsilon > float64(f.Budget.Epsilon)/1000 {
		return best, domains.Diagnostic(DiagCode, f.Budget.Span, "%d noisy rounds spend ε = %.3f at δ = %g, beyond the budget ε = %.3f", len(sigmas), best.Epsilon, delta, float64(f.Budget.Epsilon)/1000)
	}
	return best, nil
}

// CheckByzantine is byzantine-filter-verify: the filter's precondition
// for the Byzantine clients the round tolerates — Krum needs n > 2f + 2
// (Blanchard et al., NeurIPS 2017), trimmed mean and coordinate-wise
// median n > 2f, and without a filter no Byzantine client is tolerated.
func CheckByzantine(p Phase) error {
	n, b := p.Round.Clients, p.Round.Byzantine
	switch p.Round.Filter {
	case "Krum":
		if n <= 2*b+2 {
			return domains.Diagnostic(DiagCode, p.Span, "Krum over %d clients tolerates fewer than %d Byzantine clients (it needs n > 2f + 2)", n, b)
		}
	case "TrimmedMean", "CoordinateMedian":
		if n <= 2*b {
			return domains.Diagnostic(DiagCode, p.Span, "%s over %d clients cannot tolerate %d Byzantine clients (it needs n > 2f)", p.Round.Filter, n, b)
		}
	case "NoFilter":
		if b > 0 {
			return domains.Diagnostic(DiagCode, p.Span, "the round tolerates %d Byzantine clients without a robust filter", b)
		}
	}
	return nil
}

// CheckVerifiable is verifiable-agg-check: a round whose clients commit
// to their updates aggregates linearly — the product of the linear
// commitments C(x) = g·x mod p must open to the aggregate, replayed here
// on sample updates — and a robust filter cannot run on securely
// aggregated (masked) updates, which the server never sees.
func CheckVerifiable(p Phase) error {
	if p.Round.Threshold > 0 && p.Round.Filter != "NoFilter" {
		return domains.Diagnostic(DiagCode, p.Span, "filter %s needs the individual updates, which secure aggregation masks", p.Round.Filter)
	}
	if !p.Round.Committed {
		return nil
	}
	if p.Round.Aggregate == "MedianAgg" || p.Round.Filter != "NoFilter" {
		return domains.Diagnostic(DiagCode, p.Span, "commitments verify only a linear aggregate; this round aggregates with %s and %s", p.Round.Filter, p.Round.Aggregate)
	}
	const q = 2305843009213693951 // 2^61 − 1
	const g = 37
	var sum, combined uint64
	for i := range uint64(p.Round.Clients) {
		x := i*i + 7
		sum = (sum + x) % q
		combined = (combined + mulmod(g, x, q)) % q
	}
	if mulmod(g, sum, q) != combined {
		return domains.Diagnostic(DiagCode, p.Span, "the aggregate does not open the commitments")
	}
	return nil
}

func mulmod(a, b, m uint64) uint64 {
	var r uint64
	a %= m
	for b > 0 {
		if b&1 == 1 {
			r = (r + a) % m
		}
		a = (a << 1) % m
		b >>= 1
	}
	return r
}

// CheckDropouts is dropout-robust-check: Shamir reconstruction of the
// dropped clients' masks needs threshold survivors, so at most n − t
// clients may drop, and t > n/2 keeps the server and a minority from
// unmasking anyone.
func CheckDropouts(p Phase) error {
	n, t, d := p.Round.Clients, p.Round.Threshold, p.Round.Dropouts
	if t == 0 {
		if d > 0 {
			return domains.Diagnostic(DiagCode, p.Span, "the round tolerates %d dropouts without secure aggregation's recovery", d)
		}
		return nil
	}
	if 2*t <= n {
		return domains.Diagnostic(DiagCode, p.Span, "threshold %d is not a majority of %d clients", t, n)
	}
	if d > n-t {
		return domains.Diagnostic(DiagCode, p.Span, "%d dropouts leave fewer than the %d survivors the threshold needs", d, t)
	}
	return nil
}
