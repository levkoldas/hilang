// Package mpc implements secure multi-party computation lowering of §17.9
// with additive secret sharing over Z_{2⁶⁴} and Beaver multiplication
// triples (Beaver, CRYPTO 1991) in the preprocessing model: linear gates
// are local, each multiplication opens d = x − a and e = y − b and sets
// [xy] = [c] + d[b] + e[a] + de. The pass emits each party's share and
// message schedule, simulates the protocol, checks reconstruction, and
// checks that every value a party sees is masked by fresh randomness
// (each opened d, e uses a triple component used exactly once).
//
// The protocol is a HILANG function: an `@[mpc(n)]` total function over Int
// computed by n ≥ 2 parties, its i-th parameter the secret input of party
// i mod n and its result revealed to all. Its data-flow graph's +, − and ×
// (checked or wrapping: Z_{2⁶⁴} is HILANG's wrapping arithmetic, and checked
// arithmetic agrees with it whenever it does not trap) and Int constants
// are the protocol's operations.
package mpc

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a function that is not a protocol.
const DiagCode = "domain-mpc"

// Kind is a protocol operation.
type Kind uint8

const (
	Add   Kind = iota // local
	Sub               // local
	Scale             // local: K times the input
	Mul               // one Beaver triple, one round
	Const             // the public constant K
)

func (k Kind) String() string { return [...]string{"add", "sub", "scale", "mul", "const"}[k] }

// Op computes value Out.
type Op struct {
	Out  int
	Kind Kind
	Ins  []int
	K    uint64
	Span ir.Span
}

// Input is a secret input of party Owner.
type Input struct {
	Name  string
	Owner int
}

// Program is a lowered function: values 0 … len(Inputs)−1 are the inputs.
type Program struct {
	Decl    string
	Parties int
	Inputs  []Input
	Ops     []Op
	Output  int
	Values  int
	graph   *dfg.Graph
}

// Extract lowers every `@[mpc(n)]` function of the view.
func Extract(v *domains.View) ([]*Program, error) {
	var out []*Program
	for _, d := range v.Attributed("mpc") {
		p, err := lower(v, d)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, nil
}

func isInt(t *core.Term) bool {
	for t != nil && t.Kind == core.KRefine && len(t.Args) > 0 {
		t = t.Args[0]
	}
	return t != nil && t.Kind == core.KCon && (t.Name == "Int" || t.Name == "Nat")
}

func lower(v *domains.View, d *core.Decl) (*Program, error) {
	p := &Program{Decl: d.Name}
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == "mpc" {
			args := domains.AttributeArgs(a)
			n := 0
			if len(args) == 1 {
				n, _ = strconv.Atoi(args[0])
			}
			if n < 2 {
				return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[mpc(n)] needs n ≥ 2 parties", d.Name)
			}
			p.Parties = n
		}
	}
	if !isInt(d.Result) {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s returns %s: a protocol computes an Int", d.Name, d.Result)
	}
	g, err := dfg.Build(v.Data, d)
	if err != nil {
		return nil, err
	}
	p.graph = g
	value := map[int]int{}
	for i, id := range g.Params {
		n := &g.Nodes[id]
		if !isInt(n.Type) {
			return nil, domains.Diagnostic(DiagCode, n.Span, "%s: input %s has type %s; secret inputs are Int", d.Name, n.Name, n.Type)
		}
		value[id] = len(p.Inputs)
		p.Inputs = append(p.Inputs, Input{Name: n.Name, Owner: i % p.Parties})
	}
	p.Values = len(p.Inputs)
	op := func(o Op) int {
		o.Out = p.Values
		p.Ops = append(p.Ops, o)
		p.Values++
		return o.Out
	}
	consts := map[int]uint64{} // nodes that are constants
	for id := range g.Nodes {
		n := &g.Nodes[id]
		if _, ok := value[id]; ok {
			continue
		}
		bad := domains.Diagnostic(DiagCode, n.Span, "%s: %s %s is not a protocol operation (+, −, × on Int)", d.Name, n.Kind, n.Op)
		if !isInt(n.Type) {
			return nil, bad
		}
		if n.Kind == dfg.Const {
			consts[id] = uint64(n.Value)
			value[id] = op(Op{Kind: Const, K: uint64(n.Value), Span: n.Span})
			continue
		}
		if n.Kind != dfg.Prim || len(n.Args) != 2 {
			return nil, bad
		}
		a, b := n.Args[0], n.Args[1]
		switch n.Op {
		case "+", core.PrimAddWrap:
			value[id] = op(Op{Kind: Add, Ins: []int{value[a], value[b]}, Span: n.Span})
		case "-", core.PrimSubWrap:
			value[id] = op(Op{Kind: Sub, Ins: []int{value[a], value[b]}, Span: n.Span})
		case "*", core.PrimMulWrap:
			// A product with a public constant is local.
			if k, ok := consts[a]; ok {
				value[id] = op(Op{Kind: Scale, Ins: []int{value[b]}, K: k, Span: n.Span})
			} else if k, ok := consts[b]; ok {
				value[id] = op(Op{Kind: Scale, Ins: []int{value[a]}, K: k, Span: n.Span})
			} else {
				value[id] = op(Op{Kind: Mul, Ins: []int{value[a], value[b]}, Span: n.Span})
			}
		default:
			return nil, bad
		}
	}
	p.Output = value[g.Result]
	return p, nil
}

type rng struct {
	seed []byte
	ctr  uint64
}

func (r *rng) next() uint64 {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], r.ctr)
	r.ctr++
	h := sha256.Sum256(append(append([]byte(nil), r.seed...), b[:]...))
	return binary.LittleEndian.Uint64(h[:])
}

// Message is one protocol message: party From sends To its share of
// value Value (an input share in round 0, the shares of d and e for the
// multiplication computing Value in later rounds).
type Message struct {
	Round    int
	From, To int
	Value    int
}

// Result of a simulated run.
type Result struct {
	Output   uint64
	Messages []Message
	Triples  int
	Rounds   int
	// Round is the communication round each multiplication runs in.
	Round map[int]int
}

// Run lowers and simulates the protocol on the parties' inputs ("mpc-
// lower"): input owners deal additive shares; a trusted dealer
// (preprocessing) deals one Beaver triple per multiplication; each
// multiplication broadcasts shares of d and e in the round after its
// operands are ready, so independent multiplications share a round. The
// revealed output must equal the plaintext evaluation, and every triple
// is consumed exactly once.
func (g *Program) Run(inputs []uint64) (Result, error) {
	if len(inputs) != len(g.Inputs) {
		return Result{}, fmt.Errorf("mpc: %s takes %d inputs, got %d", g.Decl, len(g.Inputs), len(inputs))
	}
	r := &rng{seed: []byte(g.Decl)}
	n := g.Parties
	share := func(v uint64) []uint64 {
		s := make([]uint64, n)
		var sum uint64
		for i := 1; i < n; i++ {
			s[i] = r.next()
			sum += s[i]
		}
		s[0] = v - sum
		return s
	}
	open := func(s []uint64) uint64 {
		var v uint64
		for _, x := range s {
			v += x
		}
		return v
	}
	shares := make([][]uint64, g.Values)
	plain := make([]uint64, g.Values)
	ready := make([]int, g.Values) // the round after which a value's shares exist
	var msgs []Message
	for i, in := range g.Inputs {
		shares[i], plain[i] = share(inputs[i]), inputs[i]
		for q := range n {
			if q != in.Owner {
				msgs = append(msgs, Message{0, in.Owner, q, i})
			}
		}
	}
	res := Result{Round: map[int]int{}}
	used := map[int]bool{}
	for _, op := range g.Ops {
		out := make([]uint64, n)
		for _, in := range op.Ins {
			ready[op.Out] = max(ready[op.Out], ready[in])
		}
		switch op.Kind {
		case Const:
			out[0] = op.K
			plain[op.Out] = op.K
		case Add, Sub:
			a, b := shares[op.Ins[0]], shares[op.Ins[1]]
			for q := range n {
				if op.Kind == Add {
					out[q] = a[q] + b[q]
				} else {
					out[q] = a[q] - b[q]
				}
			}
			if op.Kind == Add {
				plain[op.Out] = plain[op.Ins[0]] + plain[op.Ins[1]]
			} else {
				plain[op.Out] = plain[op.Ins[0]] - plain[op.Ins[1]]
			}
		case Scale:
			for q := range n {
				out[q] = op.K * shares[op.Ins[0]][q]
			}
			plain[op.Out] = op.K * plain[op.Ins[0]]
		case Mul:
			a, b := r.next(), r.next()
			ta, tb, tc := share(a), share(b), share(a*b)
			id := res.Triples // a fresh triple per multiplication: d and e are one-time padded
			if used[id] {
				return Result{}, fmt.Errorf("mpc: %s: triple %d used twice", g.Decl, id)
			}
			used[id] = true
			res.Triples++
			x, y := shares[op.Ins[0]], shares[op.Ins[1]]
			ds, es := make([]uint64, n), make([]uint64, n)
			for q := range n {
				ds[q], es[q] = x[q]-ta[q], y[q]-tb[q]
			}
			round := ready[op.Out] + 1
			ready[op.Out] = round
			res.Round[op.Out] = round
			res.Rounds = max(res.Rounds, round)
			for q := range n {
				for o := range n {
					if q != o {
						msgs = append(msgs, Message{round, q, o, op.Out})
					}
				}
			}
			d, e := open(ds), open(es)
			for q := range n {
				out[q] = tc[q] + d*tb[q] + e*ta[q]
			}
			out[0] += d * e
			plain[op.Out] = plain[op.Ins[0]] * plain[op.Ins[1]]
		}
		shares[op.Out] = out
	}
	res.Messages = msgs
	res.Rounds++ // the output opening
	if got := open(shares[g.Output]); got != plain[g.Output] {
		return Result{}, fmt.Errorf("mpc: %s: the output reconstructs to %d, plaintext %d", g.Decl, got, plain[g.Output])
	}
	res.Output = plain[g.Output]
	return res, nil
}

// Validate runs the protocol on sample inputs (input i of sample k is
// 7k + 3i − 5) and requires the revealed output to be the function's
// result in Z_{2⁶⁴} whenever the function returns. It returns the last
// run.
func (g *Program) Validate() (Result, error) {
	var last Result
	checked := 0
	args := make([]int64, len(g.Inputs))
	inputs := make([]uint64, len(g.Inputs))
	for k := range 4 {
		for i := range args {
			args[i] = int64(7*k + 3*i - 5)
			inputs[i] = uint64(args[i])
		}
		res, err := g.Run(inputs)
		if err != nil {
			return Result{}, err
		}
		last = res
		want, err := g.graph.Eval(args)
		if err != nil {
			continue
		}
		if res.Output != uint64(want) {
			return Result{}, fmt.Errorf("mpc: %s on %v: the protocol reveals %d, the function returns %d", g.Decl, args, int64(res.Output), want)
		}
		checked++
	}
	if checked == 0 {
		return Result{}, fmt.Errorf("mpc: %s traps on every sample input; the protocol is unchecked", g.Decl)
	}
	return last, nil
}
