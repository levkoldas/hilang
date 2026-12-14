package vg

// The prover hash-conses nodes by a 64-bit hash of (Op, Imm, Text, kids)
// with field-wise comparison on collision, avoiding the string keys
// Graph.Add uses for the wire-format graph: FNV-1a over the strings'
// bytes, one multiply-xorshift round per word.

const (
	fnvOffset = 14695981039346656037
	fnvPrime  = 1099511628211
)

func fnvString(h uint64, s string) uint64 {
	for i := range len(s) {
		h = (h ^ uint64(s[i])) * fnvPrime
	}
	return (h ^ 0xff) * fnvPrime // terminator: "a"+"b" ≠ "ab"+""
}

func fnvWord(h, v uint64) uint64 {
	h = (h ^ v) * 0x9E3779B97F4A7C15
	return h ^ h>>29
}

// nodeHeaderHash caches the fields congruence does not change.
func nodeHeaderHash(n *Node) uint64 {
	h := fnvString(fnvOffset, n.Op)
	h = fnvWord(h, n.Imm)
	h = fnvString(h, n.Text)
	return fnvWord(h, uint64(len(n.Kids)))
}

// hashKids finishes the hash with either actual or canonical operands.
func hashKids(h uint64, kids []int32) uint64 {
	for _, k := range kids {
		h = fnvWord(h, uint64(uint32(k)))
	}
	return h
}

// sameNode compares a with kids ak against b with kids bk field-wise.
func sameNode(a *Node, ak []int32, b *Node, bk []int32) bool {
	if a.Op != b.Op || a.Imm != b.Imm || a.Text != b.Text || len(ak) != len(bk) {
		return false
	}
	for i := range ak {
		if ak[i] != bk[i] {
			return false
		}
	}
	return true
}

// lookup finds the node equal to n in the prover's hash-cons table.
func (p *prover) lookup(n *Node, head int32) (int32, bool) {
	for link := head; link != 0; link = p.chain[link-1] {
		id := link - 1
		if sameNode(&p.nodes[id], p.nodes[id].Kids, n, n.Kids) {
			return id, true
		}
	}
	return 0, false
}
