// Package fhe implements the homomorphic-encryption lowering of §17.9 with
// the somewhat-homomorphic scheme over the integers of van Dijk, Gentry,
// Halevi & Vaikuntanathan (EUROCRYPT 2010), symmetric variant: a bit m is
// encrypted as c = m + 2r + p·q for a secret odd p, small noise r and large
// random q; decryption is (c mod p) mod 2. Addition is XOR and
// multiplication is AND of plaintexts; the noise m + 2r grows additively
// and multiplicatively, and decryption is correct while it stays below
// p/2.
//
// The circuit is a HILANG function: an `@[fhe]` (or `@[fhe(η, ρ)]`, the
// secret's and the fresh noise's bit sizes) total function over Bool
// whose parameters are the encrypted inputs and whose result is the
// encrypted output. Its data-flow graph is lowered to Add/Mul gates
// (∧ is Mul; ≠ is Add; = and ¬ add an encryption of 1; ∨ is a ⊕ b ⊕ ab;
// `if c then x else y` is y ⊕ c·(x ⊕ y)), a static noise bound is tracked
// per wire (the noise budget) and circuits that would exceed it are
// rejected; the lowering is validated by encrypting, evaluating and
// decrypting it on every input against the function.
package fhe

import (
	"crypto/sha256"
	"fmt"
	"math/big"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/dfg"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a function that is not an FHE circuit.
const DiagCode = "domain-fhe"

// Op is a homomorphic gate.
type Op uint8

const (
	Add   Op = iota // XOR of the plaintexts
	Mul             // AND
	Const           // an encryption of the constant Bit
)

func (o Op) String() string { return [...]string{"add", "mul", "const"}[o] }

// Gate computes wire Out.
type Gate struct {
	Out  int
	Op   Op
	Ins  []int // Add, Mul: two wires
	Bit  int   // Const
	Span ir.Span
}

// Circuit is a lowered function: wires 0 … len(Inputs)−1 are the inputs.
type Circuit struct {
	Decl     string
	Inputs   []string
	Gates    []Gate
	Output   int
	Wires    int
	Eta, Rho int
	graph    *dfg.Graph
}

// Default parameters: a 512-bit secret and 16-bit fresh noise.
const (
	DefaultEta = 512
	DefaultRho = 16
)

// Extract lowers every `@[fhe]` function of the view.
func Extract(v *domains.View) ([]*Circuit, error) {
	var out []*Circuit
	for _, d := range v.Attributed("fhe") {
		c, err := lower(v, d)
		if err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, nil
}

func isBool(t *core.Term) bool { return t != nil && t.Kind == core.KCon && t.Name == "Bool" }

func lower(v *domains.View, d *core.Decl) (*Circuit, error) {
	c := &Circuit{Decl: d.Name, Eta: DefaultEta, Rho: DefaultRho}
	for _, a := range d.Attributes {
		if domains.AttributeName(a) != "fhe" {
			continue
		}
		args := domains.AttributeArgs(a)
		if len(args) == 0 {
			break
		}
		eta, err1 := strconv.Atoi(args[0])
		var rho int
		var err2 error
		if len(args) == 2 {
			rho, err2 = strconv.Atoi(args[1])
		}
		if len(args) != 2 || err1 != nil || err2 != nil || eta < 64 || rho < 2 || rho >= eta {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: @[fhe(η, ρ)] needs a secret of η ≥ 64 bits and fresh noise of 2 ≤ ρ < η bits", d.Name)
		}
		c.Eta, c.Rho = eta, rho
	}
	if !isBool(d.Result) {
		return nil, domains.Diagnostic(DiagCode, d.Span, "%s returns %s: an FHE circuit computes a Bool", d.Name, d.Result)
	}
	g, err := dfg.Build(v.Data, d)
	if err != nil {
		return nil, err
	}
	c.graph = g
	wire := map[int]int{}
	for _, p := range g.Params {
		n := &g.Nodes[p]
		if !isBool(n.Type) {
			return nil, domains.Diagnostic(DiagCode, n.Span, "%s: input %s has type %s; FHE inputs are encrypted Bools", d.Name, n.Name, n.Type)
		}
		wire[p] = len(c.Inputs)
		c.Inputs = append(c.Inputs, n.Name)
	}
	c.Wires = len(c.Inputs)
	gate := func(op Op, span ir.Span, ins ...int) int {
		c.Gates = append(c.Gates, Gate{Out: c.Wires, Op: op, Ins: ins, Span: span})
		c.Wires++
		return c.Wires - 1
	}
	consts := map[int]int{}
	constant := func(bit int, span ir.Span) int {
		if w, ok := consts[bit]; ok {
			return w
		}
		c.Gates = append(c.Gates, Gate{Out: c.Wires, Op: Const, Bit: bit, Span: span})
		c.Wires++
		consts[bit] = c.Wires - 1
		return c.Wires - 1
	}
	not := func(w int, span ir.Span) int { return gate(Add, span, w, constant(1, span)) }
	for id := range g.Nodes {
		n := &g.Nodes[id]
		if _, ok := wire[id]; ok {
			continue
		}
		bad := domains.Diagnostic(DiagCode, n.Span, "%s: %s %s is not a Boolean circuit operation (∧, ∨, =, ≠, if over Bool)", d.Name, n.Kind, n.Op)
		args := make([]int, len(n.Args))
		for i, a := range n.Args {
			if !isBool(g.Nodes[a].Type) {
				return nil, bad
			}
			args[i] = wire[a]
		}
		switch {
		case n.Kind == dfg.Const && isBool(n.Type):
			wire[id] = constant(int(n.Value), n.Span)
		case n.Kind == dfg.Prim && len(args) == 2 && (n.Op == "&&" || n.Op == "∧"):
			wire[id] = gate(Mul, n.Span, args[0], args[1])
		case n.Kind == dfg.Prim && len(args) == 2 && (n.Op == "≠" || n.Op == "!="):
			wire[id] = gate(Add, n.Span, args[0], args[1])
		case n.Kind == dfg.Prim && len(args) == 2 && (n.Op == "=" || n.Op == "==" || n.Op == "≡"):
			wire[id] = not(gate(Add, n.Span, args[0], args[1]), n.Span)
		case n.Kind == dfg.Prim && len(args) == 2 && (n.Op == "||" || n.Op == "∨"):
			wire[id] = gate(Add, n.Span, gate(Add, n.Span, args[0], args[1]), gate(Mul, n.Span, args[0], args[1]))
		case n.Kind == dfg.Select && len(args) == 3:
			wire[id] = gate(Add, n.Span, args[2], gate(Mul, n.Span, args[0], gate(Add, n.Span, args[1], args[2])))
		default:
			return nil, bad
		}
	}
	c.Output = wire[g.Result]
	return c, nil
}

// Bound is a wire's static noise bound: the bit length of |m + 2r|.
type Bound struct {
	Wire int
	Bits int
	Op   Op
}

// Plan computes the noise bounds: fresh ciphertexts have noise below
// 2^(ρ+2), Add gives bits(max)+1, Mul gives bits(a)+bits(b). Decryption
// needs noise < p/2, i.e. bits < η − 1 ("fhe-lower"'s noise budget).
// Returns per-gate bounds and the remaining budget, or an error at the
// first gate that exhausts it.
func (c *Circuit) Plan() ([]Bound, int, error) {
	bits := make([]int, c.Wires)
	for i := range c.Inputs {
		bits[i] = c.Rho + 2
	}
	out := make([]Bound, 0, len(c.Gates))
	worst := 0
	for _, g := range c.Gates {
		var b int
		switch g.Op {
		case Const:
			b = c.Rho + 2
		case Add:
			b = max(bits[g.Ins[0]], bits[g.Ins[1]]) + 1
		case Mul:
			b = bits[g.Ins[0]] + bits[g.Ins[1]]
		}
		bits[g.Out] = b
		worst = max(worst, b)
		if b > c.Eta-1 {
			return out, c.Eta - 1 - b, domains.Diagnostic(DiagCode, g.Span,
				"%s: the noise here reaches 2^%d; a %d-bit secret decrypts below 2^%d: raise η", c.Decl, b, c.Eta, c.Eta-1)
		}
		out = append(out, Bound{g.Out, b, g.Op})
	}
	return out, c.Eta - 1 - worst, nil
}

// prng is a deterministic SHA-256 counter-mode generator, so the
// encryption is reproducible for validation.
type prng struct {
	seed []byte
	ctr  uint64
}

func (r *prng) bits(n int) *big.Int {
	var buf []byte
	for len(buf)*8 < n {
		h := sha256.Sum256(append(r.seed, byte(r.ctr), byte(r.ctr>>8), byte(r.ctr>>16), byte(r.ctr>>24)))
		r.ctr++
		buf = append(buf, h[:]...)
	}
	x := new(big.Int).SetBytes(buf)
	return x.Rsh(x, uint(len(buf)*8-n))
}

// Run encrypts the inputs, evaluates the lowered circuit on ciphertexts
// and decrypts the output; every wire's actual noise is checked against
// its static bound and every wire decrypts to its plaintext.
func (c *Circuit) Run(inputs []int) (int, error) {
	bounds, _, err := c.Plan()
	if err != nil {
		return 0, err
	}
	rng := &prng{seed: append([]byte(c.Decl), byte(len(inputs)))}
	for _, b := range inputs {
		rng.seed = append(rng.seed, byte(b))
	}
	p := rng.bits(c.Eta)
	p.SetBit(p, c.Eta-1, 1)
	p.SetBit(p, 0, 1) // odd, exactly η bits
	gamma := c.Eta * c.Eta / 8
	enc := func(m int) *big.Int {
		r := rng.bits(c.Rho)
		q := rng.bits(gamma)
		ct := new(big.Int).Mul(p, q)
		ct.Add(ct, new(big.Int).Lsh(r, 1))
		return ct.Add(ct, big.NewInt(int64(m)))
	}
	half := new(big.Int).Rsh(p, 1)
	noise := func(ct *big.Int) *big.Int {
		n := new(big.Int).Mod(ct, p)
		if n.Cmp(half) > 0 {
			n.Sub(n, p)
		}
		return n
	}
	dec := func(ct *big.Int) int { return int(new(big.Int).Mod(noise(ct), big.NewInt(2)).Int64()) }
	cts := make([]*big.Int, c.Wires)
	plain := make([]int, c.Wires)
	for i, b := range inputs {
		cts[i], plain[i] = enc(b), b
	}
	for k, g := range c.Gates {
		switch g.Op {
		case Const:
			cts[g.Out], plain[g.Out] = enc(g.Bit), g.Bit
		case Add:
			cts[g.Out] = new(big.Int).Add(cts[g.Ins[0]], cts[g.Ins[1]])
			plain[g.Out] = plain[g.Ins[0]] ^ plain[g.Ins[1]]
		case Mul:
			cts[g.Out] = new(big.Int).Mul(cts[g.Ins[0]], cts[g.Ins[1]])
			plain[g.Out] = plain[g.Ins[0]] & plain[g.Ins[1]]
		}
		if nz := new(big.Int).Abs(noise(cts[g.Out])); nz.BitLen() > bounds[k].Bits {
			return 0, fmt.Errorf("fhe: %s: wire %d noise has %d bits, static bound %d", c.Decl, g.Out, nz.BitLen(), bounds[k].Bits)
		}
		if got := dec(cts[g.Out]); got != plain[g.Out] {
			return 0, fmt.Errorf("fhe: %s: wire %d decrypts to %d, plaintext %d", c.Decl, g.Out, got, plain[g.Out])
		}
	}
	return dec(cts[c.Output]), nil
}

// Validate runs the encrypted circuit on every input (or, past 8 inputs,
// on 256 input vectors) and requires each decrypted output to be the
// function's result. It returns the number of input vectors checked.
func (c *Circuit) Validate() (int, error) {
	n := len(c.Inputs)
	vectors := uint64(1) << min(n, 8)
	bits := make([]int, n)
	args := make([]int64, n)
	for k := range vectors {
		for i := range n {
			// Past 8 inputs, the vectors are spread by a multiplicative hash.
			x := k
			if n > 8 {
				x = (k + 1) * 0x9E3779B97F4A7C15
			}
			bits[i] = int(x >> (i % 64) & 1)
			args[i] = int64(bits[i])
		}
		want, err := c.graph.Eval(args)
		if err != nil {
			return 0, err
		}
		got, err := c.Run(bits)
		if err != nil {
			return 0, err
		}
		if int64(got) != want {
			return 0, fmt.Errorf("fhe: %s on %v: the encrypted circuit computes %d, the function %d", c.Decl, bits, got, want)
		}
	}
	return int(vectors), nil
}

// Count is the number of gates of each kind.
func (c *Circuit) Count() map[string]int {
	out := map[string]int{}
	for _, g := range c.Gates {
		out[g.Op.String()]++
	}
	return out
}

// Depth is the multiplicative depth of the output.
func (c *Circuit) Depth() int {
	depth := make([]int, c.Wires)
	for _, g := range c.Gates {
		for _, in := range g.Ins {
			depth[g.Out] = max(depth[g.Out], depth[in])
		}
		if g.Op == Mul {
			depth[g.Out]++
		}
	}
	return depth[c.Output]
}
