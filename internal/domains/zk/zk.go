// Package zk implements the proof-system lowering passes of §17.9: an
// arithmetic-circuit compiler to rank-1 constraint systems over the
// Mersenne field F_p (p = 2⁶¹ − 1) with witness generation and
// satisfaction checking, and incrementally verifiable computation by
// Nova-style folding of relaxed R1CS instances (Kothapalli, Setty &
// Tzialla, CRYPTO 2022): N steps of a step circuit are folded into one
// relaxed instance whose satisfaction implies all steps were satisfied.
// Witness, error and cross-term vectors are committed by Merkle roots and
// every folding challenge is derived from the commitments (Fiat–Shamir);
// the decider checks the folded instance against its commitments. The
// field is the Mersenne prime 2⁶¹ − 1 because circuit values are HILANG
// Ints, 64-bit words the function's own evaluation computes on.
//
// The circuits are HILANG functions (Functions): a `@[zk]` function is a
// total, effect-free function over Int whose parameters are the private
// inputs and whose result is the public output `out`; an `@[ivc(n, s₁,
// …, s_k)]` function of k parameters is the step of a k-th order
// recurrence, (x₁, …, x_k) ↦ (x₂, …, x_k, f(x₁, …, x_k)), run n times
// from (s₁, …, s_k) and folded.
package zk

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/hash"
)

// P is the field modulus 2⁶¹ − 1.
const P uint64 = 1<<61 - 1

func add(a, b uint64) uint64 {
	s := a + b
	if s >= P {
		s -= P
	}
	return s
}

func sub(a, b uint64) uint64 { return add(a, P-b) }

func mul(a, b uint64) uint64 {
	hi, lo := bits.Mul64(a, b)
	// Reduce the 122-bit product modulo 2⁶¹ − 1: x = hi·2⁶⁴ + lo,
	// 2⁶¹ ≡ 1, so x ≡ (lo & P) + (lo >> 61) + (hi << 3).
	r := (lo & P) + (lo >> 61) + (hi << 3)
	r = (r & P) + (r >> 61)
	if r >= P {
		r -= P
	}
	return r
}

func elem(x int64) uint64 {
	if x >= 0 {
		return uint64(x) % P
	}
	return sub(0, uint64(-x)%P)
}

// LC is a linear combination over variable indices (0 is the constant 1).
type LC map[int]uint64

func (l LC) eval(z []uint64) uint64 {
	var s uint64
	for i, c := range l {
		s = add(s, mul(c, z[i]))
	}
	return s
}

// Constraint is ⟨A,z⟩·⟨B,z⟩ = ⟨C,z⟩.
type Constraint struct{ A, B, C LC }

// R1CS is a constraint system with named variables.
type R1CS struct {
	Names  []string // index → name; Names[0] = "1"
	Index  map[string]int
	Cons   []Constraint
	Public []string
}

// Assign defines variable Target as the value of Expr.
type Assign struct {
	Target string
	Expr   *expr
}

type Circuit struct {
	Name    string
	Assigns []Assign
	Public  []string
	Private []string
	Witness map[string]int64
	StepIn  []string
	StepOut []string
	Steps   int
	// Init is the IVC state the first step starts from.
	Init []int64
	// eval runs the function the circuit was compiled from; field
	// evaluates its data-flow graph in F_p.
	eval  Evaluator
	field func([]uint64) uint64
}

// expr is an arithmetic expression over the circuit's variables.
type expr struct {
	op   byte // 'n' const, 'v' var, '+', '-', '*'
	n    int64
	v    string
	l, r *expr
}

func (e *expr) String() string {
	switch e.op {
	case 'n':
		return strconv.FormatInt(e.n, 10)
	case 'v':
		return e.v
	}
	return "(" + e.l.String() + " " + string(e.op) + " " + e.r.String() + ")"
}

// Compile flattens the circuit to R1CS: linear operations stay inside
// linear combinations (free in R1CS), each multiplication of two
// non-constant combinations introduces one auxiliary variable and one
// constraint, and each assignment v = e becomes ⟨e⟩·1 = v.
func (c *Circuit) Compile() (*R1CS, error) {
	r := &R1CS{Names: []string{"1"}, Index: map[string]int{"1": 0}, Public: c.Public}
	newVar := func(name string) int {
		if i, ok := r.Index[name]; ok {
			return i
		}
		i := len(r.Names)
		r.Index[name] = i
		r.Names = append(r.Names, name)
		return i
	}
	for _, v := range c.Public {
		newVar(v)
	}
	for _, v := range c.Private {
		newVar(v)
	}
	aux := 0
	var lin func(e *expr) (LC, error)
	lin = func(e *expr) (LC, error) {
		switch e.op {
		case 'n':
			return LC{0: elem(e.n)}, nil
		case 'v':
			i, ok := r.Index[e.v]
			if !ok {
				return nil, fmt.Errorf("zk: %s uses %s before it is defined", c.Name, e.v)
			}
			return LC{i: 1}, nil
		}
		a, err := lin(e.l)
		if err != nil {
			return nil, err
		}
		b, err := lin(e.r)
		if err != nil {
			return nil, err
		}
		switch e.op {
		case '+', '-':
			// lin owns a and b until they enter a constraint.
			for i, x := range b {
				if e.op == '+' {
					a[i] = add(a[i], x)
				} else {
					a[i] = sub(a[i], x)
				}
			}
			return a, nil
		}
		// Multiplication by a constant stays linear.
		if k, ok := constant(a); ok {
			return scale(b, k), nil
		}
		if k, ok := constant(b); ok {
			return scale(a, k), nil
		}
		aux++
		t := newVar(fmt.Sprintf("%%t%d", aux))
		r.Cons = append(r.Cons, Constraint{a, b, LC{t: 1}})
		return LC{t: 1}, nil
	}
	for _, as := range c.Assigns {
		l, err := lin(as.Expr)
		if err != nil {
			return nil, err
		}
		v := newVar(as.Target)
		r.Cons = append(r.Cons, Constraint{l, LC{0: 1}, LC{v: 1}})
	}
	return r, nil
}

func constant(l LC) (uint64, bool) {
	for i := range l {
		if i != 0 {
			return 0, false
		}
	}
	return l[0], true
}

// scale consumes an owned linear combination.
func scale(l LC, k uint64) LC {
	for i, x := range l {
		l[i] = mul(x, k)
	}
	return l
}

// Witness computes z by evaluating the circuit on the private and public
// input values (assignments define everything else).
func (c *Circuit) WitnessVector(r *R1CS, inputs map[string]int64) ([]uint64, error) {
	z := make([]uint64, len(r.Names))
	z[0] = 1
	known := map[string]bool{"1": true}
	for k, v := range inputs {
		i, ok := r.Index[k]
		if !ok {
			return nil, fmt.Errorf("zk: witness for unknown %s", k)
		}
		z[i] = elem(v)
		known[k] = true
	}
	var ev func(e *expr) (uint64, error)
	ev = func(e *expr) (uint64, error) {
		switch e.op {
		case 'n':
			return elem(e.n), nil
		case 'v':
			if !known[e.v] {
				return 0, fmt.Errorf("zk: %s has no value", e.v)
			}
			return z[r.Index[e.v]], nil
		}
		a, err := ev(e.l)
		if err != nil {
			return 0, err
		}
		b, err := ev(e.r)
		if err != nil {
			return 0, err
		}
		switch e.op {
		case '+':
			return add(a, b), nil
		case '-':
			return sub(a, b), nil
		}
		return mul(a, b), nil
	}
	for _, as := range c.Assigns {
		v, err := ev(as.Expr)
		if err != nil {
			return nil, err
		}
		z[r.Index[as.Target]] = v
		known[as.Target] = true
	}
	// Auxiliary variables: solve each multiplication constraint in order.
	for _, con := range r.Cons {
		for i := range con.C {
			if strings.HasPrefix(r.Names[i], "%t") {
				z[i] = mul(con.A.eval(z), con.B.eval(z))
			}
		}
	}
	return z, nil
}

// Satisfied checks every constraint; with u and E it checks the relaxed
// form ⟨A,z⟩·⟨B,z⟩ = u·⟨C,z⟩ + Eᵢ.
func (r *R1CS) Satisfied(z []uint64, u uint64, E []uint64) error {
	for i, c := range r.Cons {
		lhs := mul(c.A.eval(z), c.B.eval(z))
		rhs := mul(u, c.C.eval(z))
		if E != nil {
			rhs = add(rhs, E[i])
		}
		if lhs != rhs {
			return fmt.Errorf("zk: constraint %d unsatisfied", i)
		}
	}
	return nil
}

// Metadata describes the compiled circuit for a proving backend.
type Metadata struct {
	Constraints, Variables int
	Public                 []string
	Digest                 string
}

// Lower compiles, generates the witness, checks satisfaction, and checks
// that perturbing any public output breaks satisfaction (the circuit
// actually constrains its outputs) ("zk-circuit-lower").
func (c *Circuit) Lower() (Metadata, error) {
	r, _, err := c.CompileChecked()
	if err != nil {
		return Metadata{}, err
	}
	var desc []byte
	var keyBuf [8]int
	keys := keyBuf[:0]
	for _, con := range r.Cons {
		for _, l := range []LC{con.A, con.B, con.C} {
			keys = keys[:0]
			for k := range l {
				keys = append(keys, k)
			}
			sort.Ints(keys)
			for _, k := range keys {
				desc = strconv.AppendInt(desc, int64(k), 10)
				desc = append(desc, ':')
				desc = strconv.AppendUint(desc, l[k], 10)
				desc = append(desc, ',')
			}
			desc = append(desc, '|')
		}
	}
	return Metadata{len(r.Cons), len(r.Names), c.Public, hash.Bytes(desc).String()}, nil
}

// CompileChecked returns the compiled constraints and witness after checking
// satisfaction and the effect of incrementing each public variable by one.
func (c *Circuit) CompileChecked() (*R1CS, []uint64, error) {
	r, err := c.Compile()
	if err != nil {
		return nil, nil, err
	}
	z, err := c.WitnessVector(r, c.Witness)
	if err != nil {
		return nil, nil, err
	}
	if err := r.checkPublicWitness(c.Name, z); err != nil {
		return nil, nil, err
	}
	if c.eval != nil {
		if err := c.checkFunction(r); err != nil {
			return nil, nil, err
		}
	}
	return r, z, nil
}

func (r *R1CS) checkPublicWitness(name string, z []uint64) error {
	if len(r.Public) == 0 {
		return r.Satisfied(z, 1, nil)
	}
	const (
		notPublic = iota
		pending
		constrained
	)
	state := make([]uint8, len(r.Names))
	remaining := 0
	for _, pub := range r.Public {
		i := r.Index[pub]
		if state[i] == notPublic {
			state[i] = pending
			remaining++
		}
	}
	for j, con := range r.Cons {
		a, b, c := con.A.eval(z), con.B.eval(z), con.C.eval(z)
		if mul(a, b) != c {
			return fmt.Errorf("zk: constraint %d unsatisfied", j)
		}
		if remaining == 0 {
			continue
		}
		// Incrementing z[i] adds its coefficient to each scalar product.
		// Only variables present in this row can change its satisfaction.
		for _, l := range [...]LC{con.A, con.B, con.C} {
			for i := range l {
				if state[i] == pending && mul(add(a, con.A[i]), add(b, con.B[i])) != add(c, con.C[i]) {
					state[i] = constrained
					remaining--
				}
			}
		}
	}
	for _, pub := range r.Public {
		if state[r.Index[pub]] == pending {
			return fmt.Errorf("zk: %s: public %s is unconstrained", name, pub)
		}
	}
	return nil
}

// CheckDetermined proves the constraint system leaves no variable free:
// taking the constraints in order from the inputs (the constant 1 and the
// private variables), A and B of each read defined variables only and C
// defines at most one new variable, with a non-zero coefficient, from
// defined ones; every variable is defined at the end. A satisfying witness
// is then a function of the inputs — the system is not under-constrained,
// the commonest soundness bug of arithmetic circuits — and the witness
// generator computes the only one.
func (r *R1CS) CheckDetermined(name string, inputs []string) error {
	defined := make([]bool, len(r.Names))
	defined[0] = true
	for _, in := range inputs {
		defined[r.Index[in]] = true
	}
	for j, c := range r.Cons {
		for _, l := range [...]LC{c.A, c.B} {
			for i, k := range l {
				if k != 0 && !defined[i] {
					return fmt.Errorf("zk: %s: constraint %d reads %s before a constraint defines it", name, j, r.Names[i])
				}
			}
		}
		fresh := -1
		for i, k := range c.C {
			if k == 0 || defined[i] {
				continue
			}
			if fresh >= 0 {
				return fmt.Errorf("zk: %s: constraint %d leaves %s or %s free", name, j, r.Names[fresh], r.Names[i])
			}
			fresh = i
		}
		if fresh >= 0 {
			defined[fresh] = true
		}
	}
	for i, d := range defined {
		if !d {
			return fmt.Errorf("zk: %s: no constraint determines %s", name, r.Names[i])
		}
	}
	return nil
}

// Relaxed is a relaxed R1CS instance-witness pair.
type Relaxed struct {
	Z []uint64
	U uint64
	E []uint64
}

// Fold folds two relaxed instances with challenge ρ (Nova): the cross term
// T = Az₁∘Bz₂ + Az₂∘Bz₁ − u₁Cz₂ − u₂Cz₁, then z = z₁ + ρz₂,
// u = u₁ + ρu₂, E = E₁ + ρT + ρ²E₂. The folded instance is satisfied iff
// both were (with overwhelming probability over ρ).
func (r *R1CS) Fold(a, b Relaxed, rho uint64) Relaxed {
	return r.fold(a, b, r.CrossTerm(a, b), rho)
}

// CrossTerm is T = Az₁∘Bz₂ + Az₂∘Bz₁ − u₁Cz₂ − u₂Cz₁, the vector the
// prover commits to before the challenge.
func (r *R1CS) CrossTerm(a, b Relaxed) []uint64 {
	t := make([]uint64, len(r.Cons))
	for i, c := range r.Cons {
		a1, b1, c1 := c.A.eval(a.Z), c.B.eval(a.Z), c.C.eval(a.Z)
		a2, b2, c2 := c.A.eval(b.Z), c.B.eval(b.Z), c.C.eval(b.Z)
		t[i] = sub(sub(add(mul(a1, b2), mul(a2, b1)), mul(a.U, c2)), mul(b.U, c1))
	}
	return t
}

func (r *R1CS) fold(a, b Relaxed, t []uint64, rho uint64) Relaxed {
	out := Relaxed{Z: make([]uint64, len(a.Z)), E: make([]uint64, len(r.Cons))}
	for i := range a.Z {
		out.Z[i] = add(a.Z[i], mul(rho, b.Z[i]))
	}
	out.U = add(a.U, mul(rho, b.U))
	rho2 := mul(rho, rho)
	for i := range r.Cons {
		out.E[i] = add(add(a.E[i], mul(rho, t[i])), mul(rho2, b.E[i]))
	}
	return out
}

// Commit is the Merkle root (SHA-256 over 8-byte little-endian leaves,
// the last node of an odd level promoted) of a vector of field elements:
// a binding commitment the folding transcript hashes, so the challenges
// fix the committed witnesses before they are folded.
func Commit(v []uint64) hash.Hash {
	level := make([]hash.Hash, len(v))
	var leaf [9]byte
	for i, x := range v {
		leaf[0] = 0
		binary.LittleEndian.PutUint64(leaf[1:], x)
		level[i] = hash.Bytes(leaf[:])
	}
	if len(level) == 0 {
		return hash.Bytes(nil)
	}
	var node [1 + 2*len(hash.Hash{})]byte
	node[0] = 1
	for len(level) > 1 {
		next := level[:0:0]
		for i := 0; i < len(level); i += 2 {
			if i+1 == len(level) {
				next = append(next, level[i])
				continue
			}
			copy(node[1:], level[i][:])
			copy(node[1+len(level[i]):], level[i+1][:])
			next = append(next, hash.Bytes(node[:]))
		}
		level = next
	}
	return level[0]
}

// challenge derives the folding challenge from the transcript of
// commitments (Fiat–Shamir).
func challenge(parts ...[]byte) uint64 {
	var buf []byte
	for _, p := range parts {
		buf = binary.LittleEndian.AppendUint64(buf, uint64(len(p)))
		buf = append(buf, p...)
	}
	h := hash.Bytes(buf)
	return binary.LittleEndian.Uint64(h[:8]) % P
}

// IVCResult is a folded chain of step proofs.
type IVCResult struct {
	R1CS  *R1CS
	Final []uint64 // the state after the last step, in the field
	// Folded is the running relaxed instance every step was folded
	// into; its satisfaction implies every step's.
	Folded Relaxed
	// Witness and Error commit to the folded instance's z and E; the
	// decider opens them on the folded instance it checks.
	Witness, Error hash.Hash
}

// IVC runs the step circuit Steps times from Init, feeding StepOut into
// StepIn, folds every step's satisfied instance into the running instance
// with Fiat–Shamir challenges (a hash of the running state) and checks
// the final relaxed instance ("ivc-lower"). The final state is checked
// against the step function iterated with its checked semantics, where no
// step traps.
func (c *Circuit) IVC() (IVCResult, error) {
	if len(c.StepIn) == 0 || c.Steps < 1 || len(c.Init) != len(c.StepIn) {
		return IVCResult{}, fmt.Errorf("zk: %s: IVC needs a step function, a step count and an initial state", c.Name)
	}
	r, err := c.Compile()
	if err != nil {
		return IVCResult{}, err
	}
	state := make([]uint64, len(c.StepIn))
	for i, x := range c.Init {
		state[i] = elem(x)
	}
	var running *Relaxed
	in := make(map[string]int64, len(c.StepIn))
	for k := range c.Steps {
		for i, v := range c.StepIn {
			in[v] = int64(state[i])
		}
		z, err := c.WitnessVector(r, in)
		if err != nil {
			return IVCResult{}, err
		}
		if err := r.Satisfied(z, 1, nil); err != nil {
			return IVCResult{}, fmt.Errorf("zk: %s: step %d: %w", c.Name, k, err)
		}
		inst := Relaxed{Z: z, U: 1, E: make([]uint64, len(r.Cons))}
		if running == nil {
			running = &inst
		} else {
			// Nova's transcript: the running instance's commitments and
			// u, the new instance's witness commitment, then the cross
			// term's; the challenge binds all of them.
			t := r.CrossTerm(*running, inst)
			wz, we, nz, ct := Commit(running.Z), Commit(running.E), Commit(z), Commit(t)
			rho := challenge(wz[:], we[:], binary.LittleEndian.AppendUint64(nil, running.U), nz[:], ct[:])
			f := r.fold(*running, inst, t, rho)
			running = &f
		}
		if err := r.Satisfied(running.Z, running.U, running.E); err != nil {
			return IVCResult{}, fmt.Errorf("zk: %s: folded instance unsatisfied after step %d", c.Name, k)
		}
		for i, v := range c.StepOut {
			state[i] = z[r.Index[v]]
		}
	}
	if c.eval != nil {
		if err := c.checkRecurrence(state); err != nil {
			return IVCResult{}, err
		}
	}
	return IVCResult{R1CS: r, Final: state, Folded: *running, Witness: Commit(running.Z), Error: Commit(running.E)}, nil
}

// checkRecurrence iterates the step function on Init with its checked
// semantics; when no step traps, its final state must be the folded
// chain's.
func (c *Circuit) checkRecurrence(final []uint64) error {
	state := slices.Clone(c.Init)
	for range c.Steps {
		next, ok := c.eval(state)
		if !ok {
			// The function traps on the way: its field computation has no
			// integer result to agree with.
			return nil
		}
		state = append(state[1:], next)
	}
	for i, x := range state {
		if elem(x) != final[i] {
			return fmt.Errorf("zk: %s: the folded chain ends in %v, the function in %v", c.Name, final, state)
		}
	}
	return nil
}
