package quantum

import (
	"fmt"
	"math/bits"
	"slices"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/ir"
)

// Pauli is an n-qubit Pauli operator in binary symplectic form (phases are
// irrelevant for commutation and distance): X and Z bit masks.
type Pauli struct {
	X, Z uint64
	N    int
}

// Commutes reports whether the operators commute (symplectic product 0).
func (p Pauli) Commutes(q Pauli) bool {
	return bits.OnesCount64(p.X&q.Z^p.Z&q.X)%2 == 0
}

// Weight is the number of non-identity positions.
func (p Pauli) Weight() int { return bits.OnesCount64(p.X | p.Z) }

func (p Pauli) mul(q Pauli) Pauli { return Pauli{X: p.X ^ q.X, Z: p.Z ^ q.Z, N: p.N} }

func (p Pauli) vector() uint128 { return uint128{p.X, p.Z} }

type uint128 struct{ lo, hi uint64 }

// rank computes the GF(2) rank of the symplectic vectors (Gaussian
// elimination on 2n-bit rows).
func rank(ps []Pauli) int {
	rows := make([]uint128, len(ps))
	for i, p := range ps {
		rows[i] = p.vector()
	}
	r := 0
	for col := range 128 {
		pivot := -1
		for i := r; i < len(rows); i++ {
			if bitAt(rows[i], col) {
				pivot = i
				break
			}
		}
		if pivot < 0 {
			continue
		}
		rows[r], rows[pivot] = rows[pivot], rows[r]
		for i := range rows {
			if i != r && bitAt(rows[i], col) {
				rows[i] = uint128{rows[i].lo ^ rows[r].lo, rows[i].hi ^ rows[r].hi}
			}
		}
		r++
	}
	return r
}

func bitAt(v uint128, col int) bool {
	if col < 64 {
		return v.lo>>col&1 == 1
	}
	return v.hi>>(col-64)&1 == 1
}

// Code is a stabilizer code [[n, k, d]], declared by `QEC.code` with a
// std::quantum QCode value.
type Code struct {
	Decl       string
	Name       string // the global naming the code, if any
	N          int
	Stabilizer []Pauli
	LogicalX   []Pauli
	LogicalZ   []Pauli
	Claimed    int       // declared distance
	Spans      []ir.Span // of each stabilizer generator, then each logical X, then each logical Z
	Span       ir.Span   // of the code value
	DistSpan   ir.Span   // of the declared distance
}

// ExtractCodes reads the code of every `QEC.code(c)` operation: c is a
// QCode value (a structure literal, or a global defined as one) whose
// Pauli strings are std::quantum PauliString constructor trees.
func ExtractCodes(v *domains.View) ([]Code, error) {
	var out []Code
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "QEC" || ev.Op != "code" {
				continue
			}
			if len(ev.Values) != 1 || ev.Values[0].Kind != domains.VCtor {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: code takes a constant QCode value", t.Decl)
			}
			val := ev.Values[0]
			c := Code{Decl: t.Decl, Name: val.Via, Span: val.Span}
			for _, f := range []struct {
				name   string
				target *[]Pauli
			}{{"stabilizers", &c.Stabilizer}, {"logicalX", &c.LogicalX}, {"logicalZ", &c.LogicalZ}} {
				list, ok := v.Field(val, f.name)
				if !ok {
					return nil, domains.Diagnostic(DiagCode, val.Span, "%s: the code has no field %s", t.Decl, f.name)
				}
				for _, e := range listElems(list) {
					p, err := pauliOf(e)
					if err != nil {
						return nil, domains.Diagnostic(DiagCode, e.Span, "%s: %v", t.Decl, err)
					}
					if c.N != 0 && p.N != c.N {
						return nil, domains.Diagnostic(DiagCode, e.Span, "%s: a Pauli string of length %d in a code on %d qubits", t.Decl, p.N, c.N)
					}
					c.N = p.N
					*f.target = append(*f.target, p)
					c.Spans = append(c.Spans, e.Span)
				}
			}
			d, ok := v.Field(val, "distance")
			if !ok || d.Kind != domains.VNat && d.Kind != domains.VInt {
				return nil, domains.Diagnostic(DiagCode, val.Span, "%s: the code's distance is not a constant", t.Decl)
			}
			c.Claimed, c.DistSpan = int(d.Int), d.Span
			if len(c.Stabilizer) == 0 {
				return nil, domains.Diagnostic(DiagCode, val.Span, "%s: a code without stabilizer generators", t.Decl)
			}
			out = append(out, c)
		}
	}
	return out, nil
}

// listElems reads a std::list List value built from Cons and Nil.
func listElems(v domains.Value) []domains.Value {
	var out []domains.Value
	for v.Kind == domains.VCtor && strings.HasSuffix(v.Name, "Cons") && len(v.Fields) == 2 {
		out = append(out, v.Fields[0])
		v = v.Fields[1]
	}
	return out
}

// pauliOf reads a PauliString constructor tree, qubit 0 outermost.
func pauliOf(v domains.Value) (Pauli, error) {
	var p Pauli
	for {
		if v.Kind != domains.VCtor {
			return p, fmt.Errorf("a Pauli string is a constant PauliString, not %s", v.Kind)
		}
		name := v.Name[strings.LastIndex(v.Name, ":")+1:]
		if name == "Done" {
			return p, nil
		}
		if p.N == 64 {
			return p, fmt.Errorf("a Pauli string longer than 64 qubits")
		}
		i := p.N
		switch name {
		case "I":
		case "X":
			p.X |= 1 << i
		case "Z":
			p.Z |= 1 << i
		case "Y":
			p.X |= 1 << i
			p.Z |= 1 << i
		default:
			return p, fmt.Errorf("%s is not a Pauli factor", v.Name)
		}
		if len(v.Fields) != 1 {
			return p, fmt.Errorf("malformed Pauli string")
		}
		p.N++
		v = v.Fields[0]
	}
}

// K is the number of logical qubits n − rank(S).
func (c Code) K() int { return c.N - rank(c.Stabilizer) }

// Typecheck verifies a code ("qec-code-typecheck"): generators commute and
// are independent, logical operators commute with the stabilizer, logical
// X_i and Z_j anticommute exactly when i = j, and there are k of each.
func (c Code) Typecheck() error {
	for i, a := range c.Stabilizer {
		for j, b := range c.Stabilizer[i+1:] {
			if !a.Commutes(b) {
				return c.diag(i+1+j, "stabilizer generators %d and %d anticommute", i, i+1+j)
			}
		}
		if rank(c.Stabilizer[:i+1]) != i+1 {
			return c.diag(i, "stabilizer generator %d depends on the earlier ones", i)
		}
	}
	k := c.K()
	if len(c.LogicalX) != len(c.LogicalZ) || len(c.LogicalX) > k {
		return domains.Diagnostic(DiagCode, c.Span, "%s: %d logical X and %d logical Z for k = %d", c.Decl, len(c.LogicalX), len(c.LogicalZ), k)
	}
	logical := append(append([]Pauli(nil), c.LogicalX...), c.LogicalZ...)
	for i, l := range logical {
		for _, s := range c.Stabilizer {
			if !l.Commutes(s) {
				return c.diag(len(c.Stabilizer)+i, "a logical operator anticommutes with the stabilizer")
			}
		}
	}
	for i, x := range c.LogicalX {
		for j, z := range c.LogicalZ {
			if x.Commutes(z) == (i == j) {
				return c.diag(len(c.Stabilizer)+len(c.LogicalX)+j, "logical X%d and Z%d have the wrong commutation", i, j)
			}
		}
	}
	return nil
}

// diag is a diagnostic at the span of the i-th Pauli string of the code
// (stabilizers, then logical X, then logical Z).
func (c Code) diag(i int, format string, args ...any) error {
	span := c.Span
	if i < len(c.Spans) {
		span = c.Spans[i]
	}
	return domains.Diagnostic(DiagCode, span, "%s: "+format, append([]any{c.Decl}, args...)...)
}

// Distance is the minimum weight of a logical operator: a Pauli commuting
// with every generator but outside the stabilizer group
// ("distance-proof-check"). Enumeration by increasing weight makes the first
// hit the exact distance.
func (c Code) Distance() (int, error) {
	if c.N > 20 {
		return 0, fmt.Errorf("quantum: %s: exhaustive distance proof limited to 20 qubits", c.Decl)
	}
	base := rank(c.Stabilizer)
	for w := 1; w <= c.N; w++ {
		found := false
		forEachSupport(c.N, w, func(support []int) bool {
			total := 1
			for range support {
				total *= 3
			}
			for code := range total {
				p := Pauli{N: c.N}
				x := code
				for _, q := range support {
					switch x % 3 {
					case 0:
						p.X |= 1 << q
					case 1:
						p.Z |= 1 << q
					default:
						p.X |= 1 << q
						p.Z |= 1 << q
					}
					x /= 3
				}
				if !c.commutesWithAll(p) {
					continue
				}
				if rank(append(append([]Pauli(nil), c.Stabilizer...), p)) > base {
					found = true
					return false
				}
			}
			return true
		})
		if found {
			return w, nil
		}
	}
	return 0, fmt.Errorf("quantum: %s: no logical operator (k = 0)", c.Decl)
}

func (c Code) commutesWithAll(p Pauli) bool {
	for _, s := range c.Stabilizer {
		if !p.Commutes(s) {
			return false
		}
	}
	return true
}

func forEachSupport(n, w int, fn func([]int) bool) {
	idx := make([]int, w)
	var rec func(start, depth int) bool
	rec = func(start, depth int) bool {
		if depth == w {
			return fn(idx)
		}
		for i := start; i <= n-(w-depth); i++ {
			idx[depth] = i
			if !rec(i+1, depth+1) {
				return false
			}
		}
		return true
	}
	rec(0, 0)
}

// Syndrome is the commutation pattern of an error with the generators.
func (c Code) Syndrome(e Pauli) uint64 {
	var s uint64
	for i, g := range c.Stabilizer {
		if !e.Commutes(g) {
			s |= 1 << i
		}
	}
	return s
}

// SyndromeCircuit is the standard extraction circuit of one generator: an
// ancilla prepared in |+⟩ controls X/Z/Y on the support, then is measured
// in the X basis.
func (c Code) SyndromeCircuit(g int) []Gate {
	anc := c.N
	s := c.Stabilizer[g]
	gate := func(name string, qs ...int) Gate { return Gate{Name: name, Qubits: qs} }
	gates := []Gate{gate("h", anc)}
	for q := range c.N {
		x, z := s.X>>q&1 == 1, s.Z>>q&1 == 1
		switch {
		case x && z: // controlled-Y = S · CNOT · S†
			gates = append(gates, gate("sdg", q), gate("cnot", anc, q), gate("s", q))
		case x:
			gates = append(gates, gate("cnot", anc, q))
		case z:
			gates = append(gates, gate("cz", anc, q))
		}
	}
	return append(gates, gate("h", anc), Gate{Name: "measure", Qubits: []int{anc}, Bit: g})
}

// VerifySyndromeExtraction proves the extraction circuits measure the
// generators ("syndrome-extract-verify"): on the code state (+1 eigenstate
// of all generators) with every single-qubit error injected, the ancilla
// of generator g reads 1 exactly when the error anticommutes with g; and all
// single-qubit errors that are not equivalent up to the stabilizer have
// distinct syndromes when the distance is at least 3. The check runs on a
// stabilizer tableau, so it is exact and polynomial.
func (c Code) VerifySyndromeExtraction(distance int) error {
	if c.N+1 > 64 {
		return fmt.Errorf("quantum: %s: tableau limited to 63 data qubits", c.Decl)
	}
	var errs []Pauli
	for q := range c.N {
		errs = append(errs, Pauli{X: 1 << q, N: c.N}, Pauli{Z: 1 << q, N: c.N}, Pauli{X: 1 << q, Z: 1 << q, N: c.N})
	}
	for _, e := range errs {
		want := c.Syndrome(e)
		for g := range c.Stabilizer {
			got, err := c.measuredBit(g, e)
			if err != nil {
				return err
			}
			if got != (want>>g&1 == 1) {
				return fmt.Errorf("quantum: %s: extraction circuit %d misreads an error", c.Decl, g)
			}
		}
	}
	if distance >= 3 {
		seen := map[uint64]Pauli{}
		for _, e := range errs {
			s := c.Syndrome(e)
			if prev, ok := seen[s]; ok {
				diff := prev.mul(e)
				if rank(append(append([]Pauli(nil), c.Stabilizer...), diff)) != rank(c.Stabilizer) {
					return fmt.Errorf("quantum: %s: two inequivalent single-qubit errors share a syndrome", c.Decl)
				}
			}
			seen[s] = e
		}
	}
	return nil
}

// measuredBit runs generator g's extraction circuit with Pauli error e on
// the data and returns the deterministic ancilla outcome. The ancilla reads
// the eigenvalue of g on E|ψ⟩ for a code state ψ, which is (−1)^[E,g]; the
// tableau tracks the Heisenberg picture of the ancilla's Z operator.
func (c Code) measuredBit(g int, e Pauli) (bool, error) {
	// Propagate the measured observable Z_anc backwards through the circuit
	// (Heisenberg picture). It must end as ±(g ⊗ X_anc-free) on the data and
	// X on the ancilla prepared in |+⟩; the sign flip from the error is the
	// commutation of the data part with e.
	gates := c.SyndromeCircuit(g)
	obs := pauliN{x: 0, z: 1 << c.N, n: c.N + 1}
	for i := len(gates) - 2; i >= 0; i-- { // skip the final measurement
		if err := obs.conjugate(gates[i]); err != nil {
			return false, err
		}
	}
	// Ancilla starts in |0⟩ (the first H is part of the circuit): the
	// observable must be Z or I on the ancilla to give a deterministic bit.
	anc := uint64(1) << c.N
	if obs.x&anc != 0 {
		return false, fmt.Errorf("quantum: %s: extraction circuit %d is not deterministic", c.Decl, g)
	}
	data := Pauli{X: obs.x &^ anc, Z: obs.z &^ anc, N: c.N}
	if data.X != c.Stabilizer[g].X || data.Z != c.Stabilizer[g].Z {
		return false, fmt.Errorf("quantum: %s: extraction circuit %d measures the wrong operator", c.Decl, g)
	}
	return !data.Commutes(e), nil
}

// pauliN is a Pauli operator tracked through Clifford conjugation (phases
// dropped: syndrome bits come from commutation with the error).
type pauliN struct {
	x, z uint64
	n    int
}

func (p *pauliN) conjugate(g Gate) error {
	q := g.Qubits
	bit := func(v uint64, i int) uint64 { return v >> i & 1 }
	switch g.Name {
	case "h":
		xb, zb := bit(p.x, q[0]), bit(p.z, q[0])
		p.x = p.x&^(1<<q[0]) | zb<<q[0]
		p.z = p.z&^(1<<q[0]) | xb<<q[0]
	case "s", "sdg":
		p.z ^= bit(p.x, q[0]) << q[0]
	case "x", "y", "z", "measure", "alloc":
	case "cnot":
		c, t := q[0], q[1]
		p.x ^= bit(p.x, c) << t
		p.z ^= bit(p.z, t) << c
	case "cz":
		a, b := q[0], q[1]
		p.z ^= bit(p.x, a)<<b | bit(p.x, b)<<a
	case "swap":
		a, b := q[0], q[1]
		for _, v := range []*uint64{&p.x, &p.z} {
			ba, bb := bit(*v, a), bit(*v, b)
			*v = *v&^(1<<a|1<<b) | ba<<b | bb<<a
		}
	default:
		return fmt.Errorf("quantum: %s is not a Clifford gate", g.Name)
	}
	return nil
}

// PauliFrame tracks the circuit's Pauli gates in a frame instead of
// applying them ("pauli-frame-lower"): X, Y and Z are absorbed and
// conjugated through the following Clifford gates; a T gate meeting a
// frame X is resolved there by inserting the S correction the frame
// implies (T X = X S† T up to phase; Z commutes with T); a measurement of
// a qubit carrying a frame X records the negated outcome (the bits in
// flip); a classically controlled gate first receives its qubits' frame
// as physical gates; the frame left on unmeasured qubits is applied at the
// end. The result is the same channel (Equivalent) with every Pauli gate
// that reaches a measurement turned into classical bookkeeping.
func PauliFrame(c Circuit) (Circuit, map[int]bool, error) {
	if c.N > 64 {
		return c, nil, fmt.Errorf("quantum: %s: Pauli frame limited to 64 qubits", c.Decl)
	}
	frame := pauliN{n: c.N}
	out := c
	out.Gates = nil
	flip := map[int]bool{}
	apply := func(q int, span ir.Span) {
		if frame.z>>q&1 == 1 {
			out.Gates = append(out.Gates, Gate{Name: "z", Qubits: []int{q}, Span: span})
		}
		if frame.x>>q&1 == 1 {
			out.Gates = append(out.Gates, Gate{Name: "x", Qubits: []int{q}, Span: span})
		}
		frame.x &^= 1 << q
		frame.z &^= 1 << q
	}
	for _, g := range c.Gates {
		if g.Cond != nil {
			for _, q := range g.Qubits {
				apply(q, g.Span)
			}
			out.Gates = append(out.Gates, g)
			continue
		}
		switch g.Name {
		case "x":
			frame.x ^= 1 << g.Qubits[0]
			continue
		case "z":
			frame.z ^= 1 << g.Qubits[0]
			continue
		case "y":
			frame.x ^= 1 << g.Qubits[0]
			frame.z ^= 1 << g.Qubits[0]
			continue
		case "alloc", "bell":
		case "measure":
			q := g.Qubits[0]
			if frame.x>>q&1 == 1 {
				flip[g.Bit] = true
			}
			frame.x &^= 1 << q
			frame.z &^= 1 << q
		case "t", "tdg":
			q := g.Qubits[0]
			if frame.x>>q&1 == 1 {
				// X T = T (T† X T) and T† X T = e^{iπ/4}·X·S†·…: resolving the
				// frame here keeps the rest of the circuit Pauli-free.
				corr := "sdg"
				if g.Name == "tdg" {
					corr = "s"
				}
				out.Gates = append(out.Gates, g, Gate{Name: corr, Qubits: []int{q}, Span: g.Span})
				continue
			}
		default:
			if err := frame.conjugate(g); err != nil {
				return c, nil, err
			}
		}
		out.Gates = append(out.Gates, g)
	}
	measured := c.measuredWires()
	for q := range c.N {
		if !slices.Contains(measured, q) {
			apply(q, c.src.span())
		}
	}
	return out, flip, nil
}

func (s *source) span() ir.Span {
	if s == nil {
		return ir.Span{}
	}
	return s.decl.Span
}

// MagicPlan sizes magic-state distillation ("magic-state-plan"): with
// 15-to-1 factories producing one T state per Cycle code cycles, enough
// factories run in parallel that the widest layer of T gates never stalls.
type MagicPlan struct {
	TCount     int
	TDepth     int
	MaxPerStep int
	Factories  int
	Qubits     int // physical qubits of the factories at distance d
	Cycles     int
}

const factoryCycles = 11 // code cycles per 15-to-1 round (Litinski, Quantum 2019)

func PlanMagicStates(c Circuit, distance int) MagicPlan {
	layers := c.Layers()
	perLayer := map[int]int{}
	plan := MagicPlan{}
	for i, g := range c.Gates {
		if !g.Clifford() {
			plan.TCount++
			perLayer[layers[i]]++
		}
	}
	for _, n := range perLayer {
		plan.MaxPerStep = max(plan.MaxPerStep, n)
	}
	plan.TDepth = len(perLayer)
	plan.Factories = plan.MaxPerStep
	plan.Cycles = plan.TDepth * factoryCycles
	plan.Qubits = plan.Factories * 16 * 2 * distance * distance
	return plan
}

// CheckDecoderInterface types the real-time quantum/classical loop
// ("decoder-interface-check"): every `QEC.decode` reads a syndrome of
// measured bits of the circuit, one per stabilizer generator of the
// program's code, and its correction reaches `QEC.correct` (the circuit
// extraction already rejects a correction that is not a decoder's
// result).
func CheckDecoderInterface(c Circuit, codes []Code) error {
	for _, d := range c.Decoders {
		for i, b := range d.Syndrome {
			if b < 0 {
				return domains.Diagnostic(DiagCode, d.Spans[i], "%s: syndrome element %d of decode is not a measured bit", c.Decl, i)
			}
		}
		if len(codes) > 0 && len(d.Syndrome) != len(codes[0].Stabilizer) {
			return domains.Diagnostic(DiagCode, d.Span, "%s: decode reads %d syndrome bits, the code has %d stabilizer generators", c.Decl, len(d.Syndrome), len(codes[0].Stabilizer))
		}
		if !d.Applied {
			return domains.Diagnostic(DiagCode, d.Span, "%s: the decoder's correction is never applied with correct", c.Decl)
		}
	}
	return nil
}

// SurfaceLayout places logical qubits as surface-code patches on a square
// grid and estimates lattice-surgery routing ("surface-map"): placement
// minimizes Σ Manhattan distance over interacting pairs by pairwise-swap
// descent from row-major order; each CNOT then needs a routing corridor of
// that length.
type SurfaceLayout struct {
	Side     int
	Position []int
	Routing  int
}

func MapSurface(c Circuit) SurfaceLayout {
	side := 1
	for side*side < c.N {
		side++
	}
	pos := make([]int, c.N)
	for i := range pos {
		pos[i] = i
	}
	cost := func() int {
		s := 0
		for _, g := range c.Gates {
			if g.IsTwoQubit() {
				a, b := pos[g.Qubits[0]], pos[g.Qubits[1]]
				s += abs(a/side-b/side) + abs(a%side-b%side)
			}
		}
		return s
	}
	current := cost()
	for improved := true; improved; {
		improved = false
		for a := range c.N {
			for b := a + 1; b < c.N; b++ {
				pos[a], pos[b] = pos[b], pos[a]
				if n := cost(); n < current {
					current, improved = n, true
				} else {
					pos[a], pos[b] = pos[b], pos[a]
				}
			}
		}
	}
	return SurfaceLayout{Side: side, Position: pos, Routing: current}
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// Resources grades a fault-tolerant program ("qft-resource-grade").
type Resources struct {
	Logical   int
	Ancilla   int
	TCount    int
	Clifford  int
	Depth     int
	Distance  int
	Physical  int
	Latency   int // code cycles
	Bandwidth int // lattice-surgery operations between patches
}

func Grade(c Circuit, distance int) Resources {
	r := Resources{Logical: c.N, Distance: distance}
	for _, g := range c.Gates {
		switch {
		case !g.Clifford():
			r.TCount++
		case g.Unitary():
			r.Clifford++
		}
		if g.IsTwoQubit() {
			r.Bandwidth++
		}
	}
	for _, l := range c.Layers() {
		r.Depth = max(r.Depth, l+1)
	}
	plan := PlanMagicStates(c, distance)
	r.Ancilla = plan.Factories * 16
	r.Physical = (r.Logical+r.Ancilla)*2*distance*distance + plan.Qubits
	r.Latency = r.Depth * distance
	return r
}

// Check validates a magic-state plan against the circuit independently of
// how it was sized: every T gate is counted, no layer of T gates needs more
// states than the factories deliver per round, and the factory qubits and
// cycles follow from the factory count, T depth and distance.
func (p MagicPlan) Check(c Circuit, distance int) error {
	layers := c.Layers()
	demand := map[int]int{}
	t := 0
	for i, g := range c.Gates {
		if !g.Clifford() {
			t++
			demand[layers[i]]++
		}
	}
	if t != p.TCount || len(demand) != p.TDepth {
		return fmt.Errorf("quantum: %s: the plan counts %d T gates in %d layers, the circuit has %d in %d", c.Decl, p.TCount, p.TDepth, t, len(demand))
	}
	for l, n := range demand {
		if n > p.Factories {
			return fmt.Errorf("quantum: %s: layer %d needs %d magic states, the plan has %d factories", c.Decl, l, n, p.Factories)
		}
	}
	if p.Qubits != p.Factories*16*2*distance*distance || p.Cycles != p.TDepth*factoryCycles {
		return fmt.Errorf("quantum: %s: the plan's qubits or cycles do not follow from its factories", c.Decl)
	}
	return nil
}

// Check validates a surface layout: every logical qubit has its own patch
// on the side × side grid, and the routing cost is the Manhattan length of
// the two-qubit gates under the placement.
func (l SurfaceLayout) Check(c Circuit) error {
	if len(l.Position) != c.N || l.Side*l.Side < c.N {
		return fmt.Errorf("quantum: %s: the layout places %d of %d qubits on a %d×%d grid", c.Decl, len(l.Position), c.N, l.Side, l.Side)
	}
	used := map[int]bool{}
	for q, p := range l.Position {
		if p < 0 || p >= l.Side*l.Side || used[p] {
			return fmt.Errorf("quantum: %s: qubit %d has patch %d, outside the grid or shared", c.Decl, q, p)
		}
		used[p] = true
	}
	routing := 0
	for _, g := range c.Gates {
		if g.IsTwoQubit() {
			a, b := l.Position[g.Qubits[0]], l.Position[g.Qubits[1]]
			routing += abs(a/l.Side-b/l.Side) + abs(a%l.Side-b%l.Side)
		}
	}
	if routing != l.Routing {
		return fmt.Errorf("quantum: %s: the layout claims routing %d, the placement needs %d", c.Decl, l.Routing, routing)
	}
	return nil
}
