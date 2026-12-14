// Package vg proves two programs equivalent by value-graph translation
// validation (Tristan, Govereau and Morrisett, "Evaluating Value-Graph
// Translation Validation for LLVM", PLDI 2011): both programs are encoded
// into one shared gated-SSA value graph, the graph is normalized by sound
// rewrites, and the two roots are compared by the coarsest bisimulation of
// the normalized graph, which also decides cyclic (loop) values.
//
// Node vocabulary (the backend's builder fixes the meaning):
//
//   - pure operations named as MIR opcodes ("add", "setlt", "fmul", …),
//     constant-folded through bv.EvalOp;
//   - "param" (Imm = index), "const" (Imm = value), "none" (an absent
//     operand of an effect), "world0" (the initial world), "entry"
//     (Imm = register: a machine register's value at function entry);
//   - "gamma" (cond, then, else): then when cond ≠ 0, else otherwise;
//   - "mu" (Imm = loop depth; init, next): the per-iteration stream of a
//     loop-carried value; "eta" (Imm = depth; exitCond, v): v at the
//     first iteration where exitCond holds. Text "w" marks world-typed
//     gamma, mu and eta; a world eta is never dropped, which keeps
//     termination observable;
//   - "load" (world, base, index) is the word at base + 8·index: it
//     reads the world without changing it;
//   - other effects ("store", "call", "div", …; Imm = condition, Text =
//     target) take the world first and yield ("proj", Imm 0) their result
//     and ("proj", Imm 1) the next world (allocated code: "idiv" (world,
//     dividend, divisor) and the registers an effect clobbers as
//     ("proj", Imm 2 + register)); "slotload" (world, offset) and
//     "slotstore" (world, offset, value) model stack slots;
//   - "choice" (c₁, x₁, c₂, x₂, …): the xᵢ whose cᵢ holds, of conditions
//     exactly one of which holds (choice.go); text "w" for worlds;
//   - "outcome" (kind, value, world).
//
// The package imports only internal/bv, so certificate checkers re-run
// Prove on the encoded graph.
package vg

import (
	"encoding/binary"
	"errors"
	"strconv"
	"strings"
)

// Node is one value-graph node.
type Node struct {
	Op   string
	Imm  uint64
	Text string
	Kids []int32
}

// Graph is a hash-consed value graph; mu placeholders make it cyclic.
type Graph struct {
	Nodes    []Node
	hash     map[string]int32
	keyChunk *strings.Builder
}

func appendKey(out []byte, n *Node) []byte {
	out = append(out, n.Op...)
	out = append(out, 0)
	out = strconv.AppendUint(out, n.Imm, 16)
	out = append(out, 0)
	out = append(out, n.Text...)
	for _, k := range n.Kids {
		out = append(out, 0)
		out = strconv.AppendInt(out, int64(k), 10)
	}
	return out
}

// internKey keeps owned, immutable keys without allocating a string per
// node. Full chunks are retained by the keys they already published.
func (g *Graph) internKey(key []byte) string {
	const maxChunk = 16 << 10
	if len(key) > maxChunk {
		return string(key)
	}
	if g.keyChunk == nil {
		g.keyChunk = new(strings.Builder)
	}
	b := g.keyChunk
	if len(key) > b.Cap()-b.Len() {
		size := max(len(key), min(max(512, 2*b.Cap()), maxChunk))
		b.Reset()
		b.Grow(size)
	}
	start := b.Len()
	b.Write(key)
	return b.String()[start:]
}

// Add returns the node equal to n, adding it when new.
func (g *Graph) Add(n Node) int32 {
	if g.hash == nil {
		g.hash = map[string]int32{}
	}
	var buf [128]byte
	k := appendKey(buf[:0], &n)
	// A lookup can borrow k. Only insertion needs an owned string.
	if id, ok := g.hash[string(k)]; ok {
		return id
	}
	id := int32(len(g.Nodes))
	g.Nodes = append(g.Nodes, n)
	g.hash[g.internKey(k)] = id
	return id
}

// Placeholder adds a node whose operands are set later by Patch; it is
// never shared by Add.
func (g *Graph) Placeholder(op string, imm uint64, text string) int32 {
	g.Nodes = append(g.Nodes, Node{Op: op, Imm: imm, Text: text})
	return int32(len(g.Nodes) - 1)
}

// Patch sets the operands of placeholder id.
func (g *Graph) Patch(id int32, kids []int32) { g.Nodes[id].Kids = kids }

const magic = "HILVG1"

// Encode is the canonical varint encoding of g.
func (g *Graph) Encode() []byte {
	// Reserve for the short opcodes and small operands common in proofs.
	b := append(make([]byte, 0, len(magic)+12*len(g.Nodes)), magic...)
	str := func(s string) {
		b = binary.AppendUvarint(b, uint64(len(s)))
		b = append(b, s...)
	}
	b = binary.AppendUvarint(b, uint64(len(g.Nodes)))
	for _, n := range g.Nodes {
		str(n.Op)
		b = binary.AppendUvarint(b, n.Imm)
		str(n.Text)
		b = binary.AppendUvarint(b, uint64(len(n.Kids)))
		for _, k := range n.Kids {
			b = binary.AppendUvarint(b, uint64(k))
		}
	}
	return b
}

// Decode inverts Encode, checking every operand names a node. It returns
// the graph and the bytes after it.
func Decode(b []byte) (*Graph, []byte, error) {
	return decodeGraph(b, true)
}

// Proof replay only reads the nodes, so it needs no construction index.
func decodeGraph(b []byte, index bool) (*Graph, []byte, error) {
	if len(b) < len(magic) || string(b[:len(magic)]) != magic {
		return nil, nil, errors.New("vg: bad magic")
	}
	b = b[len(magic):]
	var bad bool
	u := func() uint64 {
		if len(b) > 0 && b[0] < 0x80 {
			v := b[0]
			b = b[1:]
			return uint64(v)
		}
		if len(b) > 1 && b[1] < 0x80 {
			v := uint64(b[0]&0x7f) | uint64(b[1])<<7
			b = b[2:]
			return v
		}
		v, n := binary.Uvarint(b)
		if n <= 0 {
			bad = true
			return 0
		}
		b = b[n:]
		return v
	}
	// Own text independently of the wire buffer, sharing repeated labels.
	stringsByValue := make(map[string]string)
	str := func() string {
		n := u()
		if bad || n > uint64(len(b)) {
			bad = true
			return ""
		}
		field := b[:n]
		b = b[n:]
		if n == 0 {
			return ""
		}
		if s, ok := stringsByValue[string(field)]; ok {
			return s
		}
		s := string(field)
		stringsByValue[s] = s
		return s
	}
	count := u()
	if bad || count > uint64(len(b)) {
		return nil, nil, errors.New("vg: bad node count")
	}
	g := &Graph{Nodes: make([]Node, count)}
	if index {
		g.hash = make(map[string]int32, count)
	}
	// Most nodes have at most two operands. Allocate additional slabs
	// as needed, without resizing or copying rows already published.
	slabSize := len(b)
	if count <= uint64(slabSize/2) {
		slabSize = 2 * int(count)
	}
	var tail []int32
	var buf [128]byte
	for i := range g.Nodes {
		n := &g.Nodes[i]
		n.Op, n.Imm, n.Text = str(), u(), str()
		k := u()
		if bad || k > uint64(len(b)) {
			return nil, nil, errors.New("vg: truncated graph")
		}
		size := int(k)
		if size == 0 {
			n.Kids = []int32{}
		} else {
			if size > len(tail) {
				tail = make([]int32, max(size, min(slabSize, len(b))))
			}
			n.Kids, tail = tail[:size:size], tail[size:]
		}
		for j := range n.Kids {
			v := u()
			if v >= count {
				bad = true
			}
			n.Kids[j] = int32(v)
		}
		if bad {
			return nil, nil, errors.New("vg: truncated graph")
		}
		if index {
			key := appendKey(buf[:0], n)
			if _, dup := g.hash[string(key)]; !dup {
				g.hash[g.internKey(key)] = int32(i)
			}
		}
	}
	return g, b, nil
}

// VerifyProof replays a graph proof: an encoded graph followed by two
// unsigned varint root IDs, with no trailing bytes.
func VerifyProof(payload []byte, budget int) error {
	g, rest, err := decodeGraph(payload, false)
	if err != nil {
		return err
	}
	var roots [2]uint64
	for i := range roots {
		v, n := binary.Uvarint(rest)
		if n <= 0 {
			return errors.New("truncated value-graph roots")
		}
		roots[i], rest = v, rest[n:]
	}
	if len(rest) != 0 || roots[0] >= uint64(len(g.Nodes)) || roots[1] >= uint64(len(g.Nodes)) {
		return errors.New("bad value-graph roots")
	}
	if !Prove(g, int32(roots[0]), int32(roots[1]), budget) {
		return errors.New("value graphs not proved equal")
	}
	return nil
}
