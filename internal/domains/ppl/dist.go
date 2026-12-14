package ppl

import (
	"fmt"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DistKind is a constructor of std::dist's Dist.
type DistKind uint8

const (
	Bernoulli DistKind = iota
	Categorical
	Uniform
)

// Dist is a std::dist Dist value.
type Dist struct {
	Kind    DistKind
	P       int64   // Bernoulli: P(1) in thousandths
	Weights []int64 // Categorical
	N       int64   // Uniform
}

func readDist(x domains.Value, at ir.Span) (Dist, error) {
	r := typed.Reader{Code: DiagCode}
	switch x.Name {
	case Lib + "Bernoulli":
		p, err := r.Int(x.Fields[0], at, "a Bernoulli parameter")
		return Dist{Kind: Bernoulli, P: p}, err
	case Lib + "Categorical":
		ws, err := r.Ints(x.Fields[0], at, "Categorical weights")
		return Dist{Kind: Categorical, Weights: ws}, err
	case Lib + "Uniform":
		n, err := r.Int(x.Fields[0], at, "a Uniform size")
		return Dist{Kind: Uniform, N: n}, err
	}
	return Dist{}, domains.Diagnostic(DiagCode, at, "%s is not a constant std::dist Dist", x)
}

// check rejects a value that is not a distribution: a Bernoulli parameter
// outside 0 … 1000, a negative or all-zero Categorical, an empty Uniform.
func (d Dist) check(at ir.Span) error {
	switch d.Kind {
	case Bernoulli:
		if d.P < 0 || d.P > 1000 {
			return domains.Diagnostic(DiagCode, at, "%s is not a distribution: the parameter is in thousandths (0 … 1000)", d)
		}
	case Categorical:
		for _, w := range d.Weights {
			if w < 0 {
				return domains.Diagnostic(DiagCode, at, "%s is not a distribution: weight %d is negative", d, w)
			}
		}
		if d.mass() <= 0 {
			return domains.Diagnostic(DiagCode, at, "%s is not a distribution: its weights sum to zero", d)
		}
	case Uniform:
		if d.N < 1 {
			return domains.Diagnostic(DiagCode, at, "%s is not a distribution: it has no outcomes", d)
		}
	}
	return nil
}

func (d Dist) support() int64 {
	switch d.Kind {
	case Bernoulli:
		return 2
	case Categorical:
		return int64(len(d.Weights))
	}
	return d.N
}

func (d Dist) mass() int64 {
	switch d.Kind {
	case Bernoulli:
		return 1000
	case Categorical:
		var s int64
		for _, w := range d.Weights {
			s += w
		}
		return s
	}
	return d.N
}

func (d Dist) weight(x int64) int64 {
	if x < 0 || x >= d.support() {
		return 0
	}
	switch d.Kind {
	case Bernoulli:
		if x == 1 {
			return d.P
		}
		return 1000 - d.P
	case Categorical:
		return d.Weights[x]
	}
	return 1
}

func (d Dist) String() string {
	switch d.Kind {
	case Bernoulli:
		return fmt.Sprintf("Bernoulli %d", d.P)
	case Categorical:
		ws := make([]string, len(d.Weights))
		for i, w := range d.Weights {
			ws[i] = strconv.FormatInt(w, 10)
		}
		return "Categorical [" + strings.Join(ws, ", ") + "]"
	}
	return fmt.Sprintf("Uniform %d", d.N)
}
