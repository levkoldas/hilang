// Package quant implements the quantized-network passes of §36.3 on
// std::nn's Quantization targets: the program names a network, its input
// range, the samples it must keep classifying, a weight-storage budget, a
// tolerance and an accumulator width, and runs the network through
// `std::nn::infer target x`. The passes allocate a bit width (4, 8 or 16)
// per dense layer, build the quantized network as std::nn QNetwork code
// whose weights are std::quantized `Quantized Int bits Saturating 0`
// codes, prove its output error and accumulator range over the whole
// input range by exact integer interval analysis, and replace the
// program's `infer` calls by it.
package quant

import (
	"fmt"
	"math"
	"math/big"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/nn"
	"hilang/internal/domains/splice"
	"hilang/internal/domains/typed"
)

// DiagCode is the diagnostic code of the quantization passes.
const DiagCode = "domain-quant"

// Choices are the supported widths.
var Choices = []int{4, 8, 16}

// Target is a std::nn Quantization constant.
type Target struct {
	Decl        *core.Decl
	Net         nn.Network
	Lo, Hi      []int64
	Samples     [][]int64
	Budget      int64
	Tolerance   int64
	Accumulator int64
	Radius      int64
}

// Targets reads the module's Quantization constants.
func Targets(v *domains.View) ([]Target, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Target
	for _, g := range typed.Globals(v, nn.Lib+"Quantization") {
		at := g.Decl.Span
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, at, "%s : Quantization is not a constant", g.Decl.Name)
		}
		t := Target{Decl: g.Decl}
		netV, err := r.Field(g.Value, "network", at)
		if err != nil {
			return nil, err
		}
		if t.Net, err = nn.Read(r, netV, at); err != nil {
			return nil, err
		}
		for _, f := range []struct {
			name string
			dst  *[]int64
		}{{"lo", &t.Lo}, {"hi", &t.Hi}} {
			x, err := r.Field(g.Value, f.name, at)
			if err != nil {
				return nil, err
			}
			if *f.dst, err = r.Ints(x, at, f.name); err != nil {
				return nil, err
			}
		}
		sv, err := r.Field(g.Value, "samples", at)
		if err != nil {
			return nil, err
		}
		ss, err := r.List(sv, at, "samples")
		if err != nil {
			return nil, err
		}
		for _, s := range ss {
			x, err := r.Ints(s, at, "sample")
			if err != nil {
				return nil, err
			}
			t.Samples = append(t.Samples, x)
		}
		for _, f := range []struct {
			name string
			dst  *int64
		}{{"budget", &t.Budget}, {"tolerance", &t.Tolerance}, {"accumulator", &t.Accumulator}, {"radius", &t.Radius}} {
			if *f.dst, err = r.IntField(g.Value, f.name, at); err != nil {
				return nil, err
			}
		}
		if err := t.check(); err != nil {
			return nil, err
		}
		out = append(out, t)
	}
	return out, nil
}

func (t Target) fail(format string, args ...any) error {
	return domains.Diagnostic(DiagCode, t.Decl.Span, "%s: "+format, append([]any{t.Decl.Name}, args...)...)
}

func (t Target) check() error {
	if len(t.Lo) != t.Net.Inputs || len(t.Hi) != t.Net.Inputs {
		return t.fail("the input range does not have the network's %d inputs", t.Net.Inputs)
	}
	for i := range t.Lo {
		if t.Lo[i] > t.Hi[i] {
			return t.fail("input %d has the empty range %d … %d", i, t.Lo[i], t.Hi[i])
		}
	}
	for _, s := range t.Samples {
		if len(s) != t.Net.Inputs {
			return t.fail("sample %v does not have the network's %d inputs", s, t.Net.Inputs)
		}
	}
	if t.Accumulator < 2 || t.Accumulator > 64 {
		return t.fail("an accumulator of %d bits is not an Int accumulator (2 … 64)", t.Accumulator)
	}
	if t.Budget <= 0 {
		return t.fail("the weight budget must be positive")
	}
	return nil
}

// Layer is one quantized dense layer: its width, exponent and codes.
type Layer struct {
	Bits     int
	Exponent int
	Codes    [][]int64
}

func qmax(bits int) int64 { return 1<<(bits-1) - 1 }
func qmin(bits int) int64 { return -(1 << (bits - 1)) }

// quantize is the layer's codes at bits: the least exponent s whose
// grid c·2^s covers the largest weight, each weight rounded to the
// nearest code and saturated (std::quantized's quantize).
func quantize(l nn.Layer, bits int) Layer {
	var mx int64
	for _, row := range l.W {
		for _, w := range row {
			mx = max(mx, w, -w)
		}
	}
	s := 0
	for mx > qmax(bits)<<s {
		s++
	}
	q := Layer{Bits: bits, Exponent: s}
	for _, row := range l.W {
		codes := make([]int64, len(row))
		for j, w := range row {
			c := roundDiv(w, int64(1)<<s)
			codes[j] = min(max(c, qmin(bits)), qmax(bits))
		}
		q.Codes = append(q.Codes, codes)
	}
	return q
}

// roundDiv is a/b rounded to the nearest integer, halves away from zero.
func roundDiv(a, b int64) int64 {
	if a >= 0 {
		return (a + b/2) / b
	}
	return -((-a + b/2) / b)
}

// Plan is an allocation: a width per dense layer.
type Plan []int

// Quantized is the network the plan runs: each dense layer's weights
// replaced by code·2^exponent, which is exactly what std::nn's qaffine
// computes ((Σ c·x)·2^s/1000 = Σ (c·2^s)·x/1000).
func (t Target) Quantized(p Plan) (nn.Network, []Layer) {
	q := nn.Network{Inputs: t.Net.Inputs, Span: t.Net.Span}
	var ls []Layer
	i := 0
	for _, l := range t.Net.Layers {
		if l.Relu {
			q.Layers = append(q.Layers, l)
			continue
		}
		ql := quantize(l, p[i])
		i++
		ls = append(ls, ql)
		nl := nn.Layer{B: l.B}
		for _, codes := range ql.Codes {
			row := make([]int64, len(codes))
			for j, c := range codes {
				row[j] = c << ql.Exponent
			}
			nl.W = append(nl.W, row)
		}
		q.Layers = append(q.Layers, nl)
	}
	return q, ls
}

func (t Target) denseLayers() int {
	n := 0
	for _, l := range t.Net.Layers {
		if !l.Relu {
			n++
		}
	}
	return n
}

// Cost is the plan's weight storage in bits.
func (t Target) Cost(p Plan) int64 {
	var c int64
	i := 0
	for _, l := range t.Net.Layers {
		if l.Relu {
			continue
		}
		for _, row := range l.W {
			c += int64(len(row) * p[i])
		}
		i++
	}
	return c
}

// ErrorBound bounds |f_q(x) − f(x)|∞ over the input range: with the exact
// network's activations within ±X (interval analysis) and the error
// entering a dense layer at most E, its outputs differ by at most
// (Σ|w′ − w|·X + Σ|w′|·E)/1000 + 1 (the two truncations), and by 0 when
// the layer computes the same; ReLU does not increase it.
func (t Target) ErrorBound(p Plan) (int64, error) {
	q, _ := t.Quantized(p)
	lo, hi := slices.Clone(t.Lo), slices.Clone(t.Hi)
	var e int64
	for li, l := range t.Net.Layers {
		if l.Relu {
			for i := range lo {
				lo[i], hi[i] = max(lo[i], 0), max(hi[i], 0)
			}
			continue
		}
		ql := q.Layers[li]
		var worst int64
		for i, row := range l.W {
			acc := new(big.Int)
			for j, w := range row {
				x := max(abs(lo[j]), abs(hi[j]))
				d := new(big.Int).Mul(big.NewInt(abs(ql.W[i][j]-w)), big.NewInt(x))
				acc.Add(acc, d)
				acc.Add(acc, new(big.Int).Mul(big.NewInt(abs(ql.W[i][j])), big.NewInt(e)))
			}
			if acc.Sign() == 0 {
				continue
			}
			acc.Quo(acc, big.NewInt(1000))
			acc.Add(acc, big.NewInt(1))
			if !acc.IsInt64() {
				return 0, t.fail("the quantization error bound overflows Int")
			}
			worst = max(worst, acc.Int64())
		}
		e = worst
		single := nn.Network{Layers: []nn.Layer{l}, Inputs: len(lo)}
		var err error
		if lo, hi, err = single.Interval(lo, hi); err != nil {
			return 0, t.fail("the network overflows Int on the input range")
		}
	}
	return e, nil
}

func abs(a int64) int64 {
	if a < 0 {
		return -a
	}
	return a
}

// plans enumerates every allocation.
func (t Target) plans(fn func(Plan) error) error {
	n := t.denseLayers()
	p := make(Plan, n)
	var rec func(i int) error
	rec = func(i int) error {
		if i == n {
			return fn(slices.Clone(p))
		}
		for _, b := range Choices {
			p[i] = b
			if err := rec(i + 1); err != nil {
				return err
			}
		}
		return nil
	}
	return rec(0)
}

// Allocate is bitwidth-alloc's choice: of the allocations within the
// budget whose error bound is within the tolerance, the one with the
// least storage (then the least error); the error bound is returned. It
// fails when none is.
func (t Target) Allocate() (Plan, int64, error) {
	var best Plan
	var bestErr, bestCost int64
	var least int64 = -1
	err := t.plans(func(p Plan) error {
		c := t.Cost(p)
		if c > t.Budget {
			return nil
		}
		e, err := t.ErrorBound(p)
		if err != nil {
			return err
		}
		if least < 0 || e < least {
			least = e
		}
		if e > t.Tolerance {
			return nil
		}
		if best == nil || c < bestCost || c == bestCost && e < bestErr {
			best, bestErr, bestCost = p, e, c
		}
		return nil
	})
	if err != nil {
		return nil, 0, err
	}
	if best == nil {
		if least < 0 {
			return nil, 0, t.fail("no allocation of 4, 8 or 16 bits per weight fits the budget of %d bits", t.Budget)
		}
		return nil, least, t.fail("the least error bound of an allocation within %d bits is %d, above the tolerance %d", t.Budget, least, t.Tolerance)
	}
	return best, bestErr, nil
}

// Accumulators are the largest accumulator magnitudes of each quantized
// dense layer over the input range: |Σ c·x| for the activations the
// quantized network computes.
func (t Target) Accumulators(p Plan) ([]*big.Int, error) {
	q, ls := t.Quantized(p)
	lo, hi := slices.Clone(t.Lo), slices.Clone(t.Hi)
	var out []*big.Int
	k := 0
	for _, l := range q.Layers {
		if !l.Relu {
			worst := new(big.Int)
			for _, codes := range ls[k].Codes {
				acc := new(big.Int)
				for j, c := range codes {
					acc.Add(acc, new(big.Int).Mul(big.NewInt(abs(c)), big.NewInt(max(abs(lo[j]), abs(hi[j])))))
				}
				if acc.Cmp(worst) > 0 {
					worst = acc
				}
			}
			out = append(out, worst)
			k++
		}
		single := nn.Network{Layers: []nn.Layer{l}, Inputs: len(lo)}
		var err error
		if lo, hi, err = single.Interval(lo, hi); err != nil {
			return nil, t.fail("the quantized network overflows Int on the input range")
		}
	}
	return out, nil
}

// CheckOverflow is overflow-freedom-verify: every quantized accumulator
// stays below 2^(accumulator − 1) in magnitude on the whole input range.
func (t Target) CheckOverflow(p Plan) ([]string, error) {
	accs, err := t.Accumulators(p)
	if err != nil {
		return nil, err
	}
	limit := new(big.Int).Lsh(big.NewInt(1), uint(t.Accumulator-1))
	var out []string
	for i, a := range accs {
		if a.Cmp(limit) >= 0 {
			return nil, t.fail("dense layer %d accumulates up to %s, which needs more than the %d-bit accumulator", i+1, a, t.Accumulator)
		}
		out = append(out, a.String())
	}
	return out, nil
}

// CheckClassification is classification-preserve-check: on every sample
// the quantized network gives the network's class.
func (t Target) CheckClassification(p Plan) error {
	q, _ := t.Quantized(p)
	for _, x := range t.Samples {
		y, err := t.Net.Forward(x)
		if err != nil {
			return t.fail("the network overflows Int on sample %v", x)
		}
		yq, err := q.Forward(x)
		if err != nil {
			return t.fail("the quantized network overflows Int on sample %v", x)
		}
		if nn.Argmax(y) != nn.Argmax(yq) {
			return t.fail("on sample %v the quantized network gives class %d, the network %d", x, nn.Argmax(yq), nn.Argmax(y))
		}
	}
	return nil
}

// CheckRobust is certified-robust-quant: around every sample, every input
// within the radius gets the sample's class from the quantized network,
// by zonotope bounds with refinement.
func (t Target) CheckRobust(p Plan) (int, error) {
	q, _ := t.Quantized(p)
	boxes := 0
	for _, x := range t.Samples {
		y, err := t.Net.Forward(x)
		if err != nil {
			return 0, t.fail("the network overflows Int on sample %v", x)
		}
		lo, hi := nn.Ball(x, t.Radius)
		res, err := q.Refine(lo, hi, nn.Argmax(y))
		boxes += res.Boxes
		if res.Counterexample != nil {
			return 0, t.fail("the quantized network gives input %v, within %d of sample %v, another class than %d", res.Counterexample, t.Radius, x, nn.Argmax(y))
		}
		if err != nil {
			return 0, t.fail("%v", err)
		}
	}
	return boxes, nil
}

// Uniform reports hw-quant-select's candidates: the error bound and
// storage of each uniform width, and the narrowest uniform width within
// the tolerance and the budget (hardware runs one kernel width for the
// whole network), or 0.
func (t Target) Uniform() (map[string]any, int, error) {
	out := map[string]any{}
	chosen := 0
	for _, b := range Choices {
		p := make(Plan, t.denseLayers())
		for i := range p {
			p[i] = b
		}
		e, err := t.ErrorBound(p)
		if err != nil {
			return nil, 0, err
		}
		c := t.Cost(p)
		out[fmt.Sprintf("int%d", b)] = map[string]any{"error": uint64(e), "bits": uint64(c)}
		if chosen == 0 && e <= t.Tolerance && c <= t.Budget {
			chosen = b
		}
	}
	return out, chosen, nil
}

// qlayerCtor is the QLayer constructor of a width.
func qlayerCtor(bits int) string { return fmt.Sprintf("QAffine%d", bits) }

// Source is the generated std::nn QNetwork of the plan: every weight a
// `quantize bits c` code, as HILANG source.
func (t Target) Source(name string, p Plan) string {
	_, ls := t.Quantized(p)
	var b strings.Builder
	fmt.Fprintf(&b, "module generated::%s where\n  @[open] import std::list\n  @[open] import std::quantized\n  @[open] import std::nn\n\n", name)
	fmt.Fprintf(&b, "  total fn %s : QNetwork\n    = QNet (", name)
	k := 0
	closing := 0
	for _, l := range t.Net.Layers {
		closing++
		if l.Relu {
			b.WriteString("Cons QRelu (")
			continue
		}
		ql := ls[k]
		k++
		fmt.Fprintf(&b, "Cons (%s (QDense.mk ", qlayerCtor(ql.Bits))
		b.WriteString(nested(len(ql.Codes), func(i int) string {
			return nested(len(ql.Codes[i]), func(j int) string {
				return fmt.Sprintf("(quantize %d (%s))", ql.Bits, intTerm(ql.Codes[i][j]))
			})
		}))
		b.WriteString(" ")
		b.WriteString(nested(len(l.B), func(i int) string { return fmt.Sprintf("(%s)", intTerm(l.B[i])) }))
		fmt.Fprintf(&b, " %d)) (", ql.Exponent)
	}
	b.WriteString("Nil")
	b.WriteString(strings.Repeat(")", closing))
	b.WriteString(")\n")
	return b.String()
}

func intTerm(x int64) string {
	if x < 0 {
		return fmt.Sprintf("0 - %d", -x)
	}
	return fmt.Sprintf("%d", x)
}

// nested is the HILANG list of n elements.
func nested(n int, elem func(int) string) string {
	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, "(Cons %s ", elem(i))
	}
	b.WriteString("Nil")
	b.WriteString(strings.Repeat(")", n))
	return b.String()
}

// Lower is bitwidth-alloc: for every target it allocates the widths,
// generates the quantized network (kernel-checked, its codes std::
// quantized values) and replaces every `std::nn::infer target x` by
// `std::nn::qforward <target>_quantized x`.
func Lower(v *domains.View) (core.ModuleData, []any, error) {
	ts, err := Targets(v)
	if err != nil {
		return core.ModuleData{}, nil, err
	}
	out := *v.Data
	out.Decls = append([]core.Decl(nil), v.Data.Decls...)
	nets := map[string]*core.Decl{}
	var record []any
	for _, t := range ts {
		p, e, err := t.Allocate()
		if err != nil {
			return core.ModuleData{}, nil, err
		}
		if _, err := t.CheckOverflow(p); err != nil {
			return core.ModuleData{}, nil, err
		}
		name := domains.FreshName(&out, t.Decl.Name+"_quantized")
		gen, err := splice.Elaborate(t.Source(name, p))
		if err != nil {
			return core.ModuleData{}, nil, t.fail("%v", err)
		}
		if _, err := splice.Add(&out, gen, t.Decl.Span); err != nil {
			return core.ModuleData{}, nil, err
		}
		nets[t.Decl.Name] = typed.Decl(&out, name)
		record = append(record, map[string]any{"target": t.Decl.Name, "bits": intsOf(p), "error": uint64(e),
			"storage_bits": uint64(t.Cost(p)), "network": name})
	}
	if len(record) == 0 {
		return core.ModuleData{}, nil, nil
	}
	qforward := typed.Decl(&out, nn.Lib+"qforward")
	md, _ := typed.Rewrite(&out, func(t *core.Term) *core.Term {
		name, args := typed.Applied(t)
		if name != nn.Lib+"infer" || len(args) != 2 || args[0].Kind != core.KVar || nets[args[0].Name] == nil || qforward == nil {
			return t
		}
		return domains.Call(qforward, t.Span, domains.FnRef(nets[args[0].Name], t.Span), args[1])
	})
	if qforward == nil {
		return core.ModuleData{}, nil, fmt.Errorf("quant: std::nn::qforward is not linked")
	}
	return md, record, nil
}

func intsOf(p Plan) []uint64 {
	out := make([]uint64, len(p))
	for i, b := range p {
		out[i] = uint64(b)
	}
	return out
}

// Controller is a std::nn Controller: the scalar loop x′ = (a·x +
// b·u)/1000 with u = q(k)·x/1000, the gain quantized at bits.
type Controller struct {
	Decl               *core.Decl
	Plant, Input, Gain int64
	Bits               int
	Safe               int64
}

// Controllers reads the module's Controller constants.
func Controllers(v *domains.View) ([]Controller, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Controller
	for _, g := range typed.Globals(v, nn.Lib+"Controller") {
		at := g.Decl.Span
		if !g.Constant {
			return nil, domains.Diagnostic(DiagCode, at, "%s : Controller is not a constant", g.Decl.Name)
		}
		c := Controller{Decl: g.Decl}
		var bits int64
		for _, f := range []struct {
			name string
			dst  *int64
		}{{"plant", &c.Plant}, {"input", &c.Input}, {"gain", &c.Gain}, {"bits", &bits}, {"safe", &c.Safe}} {
			var err error
			if *f.dst, err = r.IntField(g.Value, f.name, at); err != nil {
				return nil, err
			}
		}
		if !slices.Contains(Choices, int(bits)) {
			return nil, domains.Diagnostic(DiagCode, at, "%s: the gain is quantized at 4, 8 or 16 bits, not %d", g.Decl.Name, bits)
		}
		c.Bits = int(bits)
		out = append(out, c)
	}
	return out, nil
}

// QuantizedGain is the gain the controller runs: the gain's code at the
// controller's width (least exponent, rounded, saturated) times
// 2^exponent.
func (c Controller) QuantizedGain() int64 {
	l := quantize(nn.Layer{W: [][]int64{{c.Gain}}}, c.Bits)
	return l.Codes[0][0] << l.Exponent
}

// Step is one step of the loop.
func (c Controller) Step(x int64) int64 {
	return (c.Plant*x + c.Input*(c.QuantizedGain()*x/1000)) / 1000
}

// CheckControl is precision-cps-check: the quantized loop keeps |x| ≤
// safe forever — every state of the safe interval steps back into it
// (each step is monotone in x on either side of 0, so the ends and the
// truncation's worst cases are checked exactly at every integer state).
func (c Controller) CheckControl() (int64, error) {
	if c.Safe > 1<<20 {
		return 0, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: the safe interval ±%d is too large to check state by state", c.Decl.Name, c.Safe)
	}
	var worst int64
	for x := -c.Safe; x <= c.Safe; x++ {
		n := c.Step(x)
		worst = max(worst, abs(n))
		if abs(n) > c.Safe {
			return worst, domains.Diagnostic(DiagCode, c.Decl.Span, "%s: with the gain quantized at %d bits to %d, state %d steps to %d, outside ±%d",
				c.Decl.Name, c.Bits, c.QuantizedGain(), x, n, c.Safe)
		}
	}
	return worst, nil
}

// MILP is qnn-verifier-lower's artifact: the robustness query of the
// quantized network around each sample as a mixed-integer linear program
// in CPLEX LP format (Tjeng et al., ICLR 2019): affine layers exact up to
// a truncation variable in (−1, 1), unstable ReLUs with a binary and
// big-M bounds from interval analysis. It minimises the margin of the
// sample's class over the next output: a negative optimum is a
// counterexample.
func (t Target) MILP(p Plan) (string, int, error) {
	q, _ := t.Quantized(p)
	if len(t.Samples) == 0 {
		return "", 0, t.fail("there is no sample to verify around")
	}
	var b strings.Builder
	binaries := 0
	var bounds, bins []string
	var cons []string
	for si, x := range t.Samples {
		y, err := t.Net.Forward(x)
		if err != nil {
			return "", 0, t.fail("the network overflows Int on sample %v", x)
		}
		want := nn.Argmax(y)
		lo, hi := nn.Ball(x, t.Radius)
		for i := range lo {
			bounds = append(bounds, fmt.Sprintf("%d <= s%d_x0_%d <= %d", lo[i], si, i, hi[i]))
		}
		layer := 0
		for _, l := range q.Layers {
			single := nn.Network{Layers: []nn.Layer{l}, Inputs: len(lo)}
			nlo, nhi, err := single.Interval(lo, hi)
			if err != nil {
				return "", 0, t.fail("the quantized network overflows Int around sample %v", x)
			}
			in, out := fmt.Sprintf("s%d_x%d", si, layer), fmt.Sprintf("s%d_x%d", si, layer+1)
			for i := range nlo {
				bounds = append(bounds, fmt.Sprintf("%d <= %s_%d <= %d", nlo[i], out, i, nhi[i]))
			}
			if l.Relu {
				for i := range nlo {
					switch {
					case lo[i] >= 0:
						cons = append(cons, fmt.Sprintf("%s_%d - %s_%d = 0", out, i, in, i))
					case hi[i] <= 0:
						cons = append(cons, fmt.Sprintf("%s_%d = 0", out, i))
					default:
						binaries++
						a := fmt.Sprintf("s%d_a%d_%d", si, layer, i)
						bins = append(bins, a)
						cons = append(cons,
							fmt.Sprintf("%s_%d - %s_%d >= 0", out, i, in, i),
							fmt.Sprintf("%s_%d - %s_%d - %d %s <= %d", out, i, in, i, -lo[i], a, -lo[i]),
							fmt.Sprintf("%s_%d - %d %s <= 0", out, i, hi[i], a))
					}
				}
			} else {
				for i, row := range l.W {
					tv := fmt.Sprintf("s%d_t%d_%d", si, layer, i)
					bounds = append(bounds, fmt.Sprintf("-0.999999 <= %s <= 0.999999", tv))
					var terms []string
					for j, w := range row {
						terms = append(terms, fmt.Sprintf("%s %s_%d", signed(-float64(w)/1000), in, j))
					}
					cons = append(cons, fmt.Sprintf("%s_%d %s - 1 %s = %d", out, i, strings.Join(terms, " "), tv, l.B[i]))
				}
			}
			lo, hi = nlo, nhi
			layer++
		}
		other := 1
		if want == 1 || len(lo) < 2 {
			other = 0
		}
		cons = append(cons, fmt.Sprintf("s%d_margin - s%d_x%d_%d + s%d_x%d_%d = 0", si, si, layer, want, si, layer, other))
		bounds = append(bounds, fmt.Sprintf("-1e18 <= s%d_margin <= 1e18", si))
	}
	fmt.Fprintf(&b, "\\ HILANG qnn-milp: %s, widths %v, radius %d\nMinimize\n obj:", t.Decl.Name, []int(p), t.Radius)
	for si := range t.Samples {
		fmt.Fprintf(&b, " + s%d_margin", si)
	}
	b.WriteString("\nSubject To\n")
	for i, c := range cons {
		fmt.Fprintf(&b, " c%d: %s\n", i+1, c)
	}
	b.WriteString("Bounds\n")
	for _, x := range bounds {
		fmt.Fprintf(&b, " %s\n", x)
	}
	if len(bins) > 0 {
		b.WriteString("Binaries\n")
		for _, x := range bins {
			fmt.Fprintf(&b, " %s\n", x)
		}
	}
	b.WriteString("End\n")
	return b.String(), binaries, nil
}

func signed(x float64) string {
	if x < 0 || math.Signbit(x) {
		return fmt.Sprintf("- %g", -x)
	}
	return fmt.Sprintf("+ %g", x)
}

// ValidateLP checks an LP artifact: its sections in order, every
// constraint named and relational, and every variable it uses bounded.
func ValidateLP(lp string) error {
	lines := strings.Split(strings.TrimSpace(lp), "\n")
	section := ""
	bounded := map[string]bool{}
	var used []string
	order := []string{"Minimize", "Subject To", "Bounds", "Binaries", "End"}
	next := 0
	for _, line := range lines {
		s := strings.TrimSpace(line)
		if s == "" || strings.HasPrefix(s, "\\") {
			continue
		}
		if i := slices.Index(order, s); i >= 0 {
			if i < next {
				return fmt.Errorf("qnn-milp: section %s out of order", s)
			}
			section, next = s, i+1
			continue
		}
		switch section {
		case "Minimize", "Subject To":
			name, body, ok := strings.Cut(s, ":")
			if !ok || strings.TrimSpace(name) == "" {
				return fmt.Errorf("qnn-milp: unnamed row %q", s)
			}
			if section == "Subject To" && !strings.ContainsAny(body, "=<>") {
				return fmt.Errorf("qnn-milp: row %q has no relation", s)
			}
			for _, f := range strings.Fields(body) {
				if isVar(f) {
					used = append(used, f)
				}
			}
		case "Bounds":
			fs := strings.Fields(s)
			if len(fs) != 5 || fs[1] != "<=" || fs[3] != "<=" || !isVar(fs[2]) {
				return fmt.Errorf("qnn-milp: malformed bound %q", s)
			}
			bounded[fs[2]] = true
		case "Binaries":
			if !isVar(s) {
				return fmt.Errorf("qnn-milp: malformed binary %q", s)
			}
			bounded[s] = true
		default:
			return fmt.Errorf("qnn-milp: %q outside a section", s)
		}
	}
	if section != "End" {
		return fmt.Errorf("qnn-milp: missing End")
	}
	for _, v := range used {
		if !bounded[v] {
			return fmt.Errorf("qnn-milp: variable %s is unbounded", v)
		}
	}
	return nil
}

func isVar(f string) bool {
	return f != "" && (f[0] >= 'a' && f[0] <= 'z' || f[0] >= 'A' && f[0] <= 'Z')
}
