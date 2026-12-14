// Package nn reads std::nn networks from a module and certifies them
// (§23.5, §36.3, §49.2). A network is a constant of the program —
// `Net [Affine { rows := …, bias := … }, Relu, …]` — and its semantics is
// std::nn's code: y = W·x/1000 + b per dense layer, the division
// truncating toward zero, ReLU elementwise, the class the first greatest
// output. Forward mirrors that code exactly (checked against the code
// itself by certifier-soundness-check); the certifiers propagate integer
// intervals and zonotopes through it.
package nn

import (
	"fmt"
	"math"
	"math/bits"
	"slices"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// Lib is std::nn's path.
const Lib = "std::nn::"

// Layer is a dense layer (W, B) or a ReLU.
type Layer struct {
	Relu bool
	W    [][]int64
	B    []int64
}

// Network is a std::nn Network value.
type Network struct {
	Layers []Layer
	Inputs int
	Span   ir.Span
}

// Outputs is the width of the network's output.
func (n Network) Outputs() int {
	w := n.Inputs
	for _, l := range n.Layers {
		if !l.Relu {
			w = len(l.W)
		}
	}
	return w
}

// Read decodes a Network value; every row of a dense layer has the width
// of the layer's input.
func Read(r typed.Reader, x domains.Value, at ir.Span) (Network, error) {
	if typed.Ctor(x) != "Net" || len(x.Fields) != 1 {
		return Network{}, domains.Diagnostic(r.Code, at, "%s is not a constant std::nn Network", x)
	}
	ls, err := r.List(x.Fields[0], at, "network layers")
	if err != nil {
		return Network{}, err
	}
	n := Network{Span: x.Span, Inputs: -1}
	width := -1
	for _, lv := range ls {
		switch typed.Ctor(lv) {
		case "Relu":
			n.Layers = append(n.Layers, Layer{Relu: true})
		case "Affine":
			d := lv.Fields[0]
			rowsV, err := r.Field(d, "rows", at)
			if err != nil {
				return Network{}, err
			}
			rows, err := r.List(rowsV, at, "layer rows")
			if err != nil {
				return Network{}, err
			}
			bv, err := r.Field(d, "bias", at)
			if err != nil {
				return Network{}, err
			}
			b, err := r.Ints(bv, at, "layer bias")
			if err != nil {
				return Network{}, err
			}
			l := Layer{B: b}
			for _, rv := range rows {
				w, err := r.Ints(rv, at, "layer row")
				if err != nil {
					return Network{}, err
				}
				if width >= 0 && len(w) != width {
					return Network{}, domains.Diagnostic(r.Code, at, "layer %d has a row of %d weights; its input has %d values", len(n.Layers)+1, len(w), width)
				}
				if width < 0 {
					width = len(w)
				}
				l.W = append(l.W, w)
			}
			if len(l.W) != len(l.B) || len(l.W) == 0 {
				return Network{}, domains.Diagnostic(r.Code, at, "layer %d has %d rows and %d biases", len(n.Layers)+1, len(l.W), len(l.B))
			}
			if n.Inputs < 0 {
				n.Inputs = width
			}
			width = len(l.W)
			n.Layers = append(n.Layers, l)
		default:
			return Network{}, domains.Diagnostic(r.Code, at, "%s is not a std::nn Layer", lv)
		}
	}
	if n.Inputs < 0 {
		return Network{}, domains.Diagnostic(r.Code, at, "the network has no dense layer")
	}
	return n, nil
}

// Compose is the network running n on the outputs of g.
func Compose(g, n Network) Network {
	return Network{Layers: append(slices.Clone(g.Layers), n.Layers...), Inputs: g.Inputs, Span: n.Span}
}

// ErrOverflow is returned when the network's Int arithmetic would trap.
var ErrOverflow = fmt.Errorf("Int overflow")

func mul(a, b int64) (int64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	hi, lo := bits.Mul64(uint64(abs(a)), uint64(abs(b)))
	if hi != 0 || lo > math.MaxInt64 || a == math.MinInt64 || b == math.MinInt64 {
		return 0, false
	}
	if (a < 0) != (b < 0) {
		return -int64(lo), true
	}
	return int64(lo), true
}

func add(a, b int64) (int64, bool) {
	s := a + b
	return s, (s > a) == (b > 0) || b == 0
}

func abs(a int64) int64 {
	if a < 0 {
		return -a
	}
	return a
}

// Forward runs the network as std::nn's code does; it fails where that
// code would trap on Int overflow.
func (n Network) Forward(x []int64) ([]int64, error) {
	for _, l := range n.Layers {
		if l.Relu {
			y := make([]int64, len(x))
			for i, v := range x {
				y[i] = max(v, 0)
			}
			x = y
			continue
		}
		y := make([]int64, len(l.W))
		for i, row := range l.W {
			var acc int64
			for j, w := range row {
				if j >= len(x) {
					break
				}
				p, ok := mul(w, x[j])
				if !ok {
					return nil, ErrOverflow
				}
				if acc, ok = add(acc, p); !ok {
					return nil, ErrOverflow
				}
			}
			v, ok := add(acc/1000, l.B[i])
			if !ok {
				return nil, ErrOverflow
			}
			y[i] = v
		}
		x = y
	}
	return x, nil
}

// Argmax is std::nn's argmax: the first greatest element.
func Argmax(v []int64) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// Interval propagates the integer box lo … hi through the network: each
// output's least and greatest value over the box's integer points
// (exact for one dense layer, sound through several).
func (n Network) Interval(lo, hi []int64) ([]int64, []int64, error) {
	lo, hi = slices.Clone(lo), slices.Clone(hi)
	for _, l := range n.Layers {
		if l.Relu {
			for i := range lo {
				lo[i], hi[i] = max(lo[i], 0), max(hi[i], 0)
			}
			continue
		}
		nlo, nhi := make([]int64, len(l.W)), make([]int64, len(l.W))
		for i, row := range l.W {
			var a, b int64
			for j, w := range row {
				p, ok1 := mul(w, lo[j])
				q, ok2 := mul(w, hi[j])
				if !ok1 || !ok2 {
					return nil, nil, ErrOverflow
				}
				var ok3, ok4 bool
				a, ok3 = add(a, min(p, q))
				b, ok4 = add(b, max(p, q))
				if !ok3 || !ok4 {
					return nil, nil, ErrOverflow
				}
			}
			// Truncating division is monotone, so the bounds map to bounds.
			nlo[i], nhi[i] = a/1000+l.B[i], b/1000+l.B[i]
		}
		lo, hi = nlo, nhi
	}
	return lo, hi, nil
}

// zonotope is an affine form c + Σ g_k·ε_k, ε_k ∈ [−1, 1], per value.
type zonotope struct {
	c []float64
	g [][]float64 // g[i][k]
}

func (z *zonotope) bounds(i int) (float64, float64) {
	r := 0.0
	for _, x := range z.g[i] {
		r += math.Abs(x)
	}
	// Outward by a relative margin for binary64 rounding.
	r = r*(1+1e-9) + 1e-9*math.Abs(z.c[i])
	return z.c[i] - r, z.c[i] + r
}

func (z *zonotope) fresh() int {
	k := len(z.g[0])
	for i := range z.g {
		z.g[i] = append(z.g[i], 0)
	}
	return k
}

// Zonotope propagates the box lo … hi through the network as zonotopes
// (DeepZ: Singh et al. 2018), with one more symbol per truncating
// division (its error is below 1) and per unstable ReLU, and returns the
// zonotope of the outputs.
func (n Network) zonotope(lo, hi []int64) zonotope {
	z := zonotope{c: make([]float64, len(lo)), g: make([][]float64, len(lo))}
	for i := range lo {
		z.c[i] = float64(lo[i]+hi[i]) / 2
		z.g[i] = make([]float64, len(lo))
		z.g[i][i] = float64(hi[i]-lo[i]) / 2
	}
	for _, l := range n.Layers {
		if l.Relu {
			for i := range z.c {
				a, b := z.bounds(i)
				switch {
				case a >= 0:
				case b <= 0:
					z.c[i] = 0
					for k := range z.g[i] {
						z.g[i][k] = 0
					}
				default:
					lambda := b / (b - a)
					mu := -lambda * a / 2
					z.c[i] = lambda*z.c[i] + mu
					for k := range z.g[i] {
						z.g[i][k] *= lambda
					}
					k := z.fresh()
					z.g[i][k] = mu
				}
			}
			continue
		}
		out := zonotope{c: make([]float64, len(l.W)), g: make([][]float64, len(l.W))}
		syms := len(z.g[0])
		for i, row := range l.W {
			out.g[i] = make([]float64, syms)
			c := 0.0
			for j, w := range row {
				c += float64(w) * z.c[j]
				for k := range syms {
					out.g[i][k] += float64(w) * z.g[j][k]
				}
			}
			out.c[i] = c/1000 + float64(l.B[i])
			for k := range syms {
				out.g[i][k] /= 1000
			}
		}
		z = out
		// The truncation moves each output by less than 1.
		for i := range z.c {
			k := z.fresh()
			z.g[i][k] = 1
		}
	}
	return z
}

// separated reports whether bounds prove class want for every point: an
// output before want is below it, one after it at most it (the first
// greatest wins).
func separated(want int, diffUpper func(k int) float64, outputs int) bool {
	for k := range outputs {
		if k == want {
			continue
		}
		u := diffUpper(k)
		if k < want && u >= 0 || k > want && u > 0 {
			return false
		}
	}
	return true
}

// ProveInterval proves the class is want on the box by interval bounds.
func (n Network) ProveInterval(lo, hi []int64, want int) (bool, error) {
	olo, ohi, err := n.Interval(lo, hi)
	if err != nil {
		return false, err
	}
	return separated(want, func(k int) float64 { return float64(ohi[k] - olo[want]) }, len(olo)), nil
}

// ProveZonotope proves the class is want on the box by zonotope bounds on
// the output differences.
func (n Network) ProveZonotope(lo, hi []int64, want int) (bool, error) {
	if _, _, err := n.Interval(lo, hi); err != nil {
		return false, err
	}
	z := n.zonotope(lo, hi)
	return separated(want, func(k int) float64 {
		d := z.c[k] - z.c[want]
		r := 0.0
		for s := range z.g[k] {
			r += math.Abs(z.g[k][s] - z.g[want][s])
		}
		return d + r*(1+1e-9) + 1e-9*math.Abs(d)
	}, len(z.c)), nil
}

// Result is the outcome of a refinement proof.
type Result struct {
	Boxes          int
	Counterexample []int64 // an input of another class, when found
}

// maxBoxes bounds a refinement proof.
const maxBoxes = 1 << 14

// Refine proves the class is want on the integer box by zonotope bounds
// with counterexample-guided refinement: a box the bounds cannot prove is
// searched for a counterexample at its centre and corners, then bisected
// along its widest side. A single integer point is decided by running the
// network.
func (n Network) Refine(lo, hi []int64, want int) (Result, error) {
	var res Result
	var prove func(lo, hi []int64) (bool, error)
	prove = func(lo, hi []int64) (bool, error) {
		res.Boxes++
		if res.Boxes > maxBoxes {
			return false, fmt.Errorf("the refinement budget of %d boxes is exhausted", maxBoxes)
		}
		if ok, err := n.ProveZonotope(lo, hi, want); err != nil || ok {
			return ok, err
		}
		for _, x := range probes(lo, hi) {
			y, err := n.Forward(x)
			if err != nil {
				return false, err
			}
			if Argmax(y) != want {
				res.Counterexample = x
				return false, nil
			}
		}
		wide := 0
		for i := range lo {
			if hi[i]-lo[i] > hi[wide]-lo[wide] {
				wide = i
			}
		}
		if hi[wide] == lo[wide] {
			return true, nil // a point, decided by the probes
		}
		mid := lo[wide] + (hi[wide]-lo[wide])/2
		lhi := slices.Clone(hi)
		lhi[wide] = mid
		rlo := slices.Clone(lo)
		rlo[wide] = mid + 1
		if ok, err := prove(lo, lhi); err != nil || !ok {
			return ok, err
		}
		return prove(rlo, hi)
	}
	ok, err := prove(lo, hi)
	if err == nil && !ok && res.Counterexample == nil {
		err = fmt.Errorf("not proved")
	}
	return res, err
}

// probes are the centre and the corners (up to 16) of a box.
func probes(lo, hi []int64) [][]int64 {
	c := make([]int64, len(lo))
	for i := range lo {
		c[i] = lo[i] + (hi[i]-lo[i])/2
	}
	out := [][]int64{c}
	for m := range 1 << min(len(lo), 4) {
		x := make([]int64, len(lo))
		for i := range lo {
			if i < 4 && m&(1<<i) != 0 {
				x[i] = hi[i]
			} else {
				x[i] = lo[i]
			}
		}
		out = append(out, x)
	}
	return out
}

// Ball is the L∞ box of radius r around c.
func Ball(c []int64, r int64) ([]int64, []int64) {
	lo, hi := make([]int64, len(c)), make([]int64, len(c))
	for i, x := range c {
		lo[i], hi[i] = x-r, x+r
	}
	return lo, hi
}

// LipschitzInf bounds how far the outputs move, in L∞, when the inputs
// move by d: each dense layer scales by its largest absolute row sum over
// 1000 and adds 1 for the truncation, ReLU does not stretch.
func (n Network) LipschitzInf(d float64) float64 {
	for _, l := range n.Layers {
		if l.Relu {
			continue
		}
		worst := 0.0
		for _, row := range l.W {
			s := 0.0
			for _, w := range row {
				s += math.Abs(float64(w))
			}
			worst = max(worst, s)
		}
		d = worst*d/1000 + 1
	}
	return d
}

// spectralNorm bounds a layer's L2 operator norm from above by the
// least of the Frobenius norm and √(‖W‖₁·‖W‖∞) (Hölder), both sound.
func spectralNorm(w [][]int64) float64 {
	frob, rows, cols := 0.0, 0.0, map[int]float64{}
	for _, row := range w {
		r := 0.0
		for j, x := range row {
			a := math.Abs(float64(x)) / 1000
			frob += a * a
			r += a
			cols[j] += a
		}
		rows = max(rows, r)
	}
	colMax := 0.0
	for _, c := range cols {
		colMax = max(colMax, c)
	}
	return min(math.Sqrt(frob), math.Sqrt(rows*colMax))
}

// Lipschitz2 is the product of the layers' L2 operator norms.
func (n Network) Lipschitz2() float64 {
	l := 1.0
	for _, layer := range n.Layers {
		if !layer.Relu {
			l *= spectralNorm(layer.W)
		}
	}
	return l
}

// LipschitzInfNorm is the product of the layers' L∞ operator norms (the
// real-arithmetic constant, without truncation).
func (n Network) LipschitzInfNorm() float64 {
	l := 1.0
	for _, layer := range n.Layers {
		if layer.Relu {
			continue
		}
		worst := 0.0
		for _, row := range layer.W {
			s := 0.0
			for _, w := range row {
				s += math.Abs(float64(w)) / 1000
			}
			worst = max(worst, s)
		}
		l *= worst
	}
	return l
}
