package vg

import "math/bits"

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

// idTable is an open-addressing hash table from uint64 keys to nonzero
// int32 values (zero marks an empty slot), with linear probing over a
// power-of-two array of key/value pairs kept at most half full. It
// replaces Go maps on the prover's hot paths: no per-entry allocation, no
// rehash of string or struct keys, one cache line per probe, and a reset
// that keeps the array.
type idTable struct {
	slots []idSlot
	used  int
	shift uint8
}

type idSlot struct {
	key uint64
	val int32
}

// reset empties t and sizes it for about hint entries.
func (t *idTable) reset(hint int) {
	size := 16
	for size < 2*hint {
		size <<= 1
	}
	if len(t.slots) >= size && len(t.slots) <= 4*size {
		clear(t.slots)
	} else {
		t.slots = make([]idSlot, size)
	}
	t.used = 0
	t.shift = uint8(64 - bits.Len(uint(len(t.slots)-1)))
}

// slot returns the index of key k, or of the empty slot where it goes.
func (t *idTable) slot(k uint64) int {
	mask := len(t.slots) - 1
	i := int((k * 0x9E3779B97F4A7C15) >> t.shift)
	for {
		s := &t.slots[i]
		if s.val == 0 || s.key == k {
			return i
		}
		i = (i + 1) & mask
	}
}

// valAt returns the value in slot i, or 0 when it is empty.
func (t *idTable) valAt(i int) int32 {
	return t.slots[i].val
}

// get returns the value of k, or 0.
func (t *idTable) get(k uint64) int32 {
	return t.slots[t.slot(k)].val
}

// put sets the value of k to v ≠ 0.
func (t *idTable) put(k uint64, v int32) {
	t.setSlot(t.slot(k), k, v)
}

// setSlot sets the value of k to v ≠ 0, given i = t.slot(k).
func (t *idTable) setSlot(i int, k uint64, v int32) {
	if t.slots[i].val == 0 {
		if 2*(t.used+1) > len(t.slots) {
			t.grow()
			i = t.slot(k)
		}
		t.used++
		t.slots[i].key = k
	}
	t.slots[i].val = v
}

func (t *idTable) grow() {
	old := t.slots
	t.slots = make([]idSlot, 2*len(old))
	t.shift--
	for _, s := range old {
		if s.val != 0 {
			t.slots[t.slot(s.key)] = s
		}
	}
}

// chainTable maps node hashes to the one-based head of a chain of nodes,
// keyed by 32 bits of the hash only: chains are searched by exact node
// comparison and never hold two equal nodes, so nodes whose hashes share
// a key merely share a chain, and every lookup answers as with the full
// hash. Eight-byte slots keep the table in cache longer than idTable.
type chainTable struct {
	slots []chainSlot
	used  int
	shift uint8
}

type chainSlot struct {
	tag  uint32
	head int32 // one-based; zero marks an empty slot
}

// reset empties t and sizes it for about hint chains.
func (t *chainTable) reset(hint int) {
	size := 16
	for size < 2*hint {
		size <<= 1
	}
	if len(t.slots) >= size && len(t.slots) <= 4*size {
		clear(t.slots)
	} else {
		t.slots = make([]chainSlot, size)
	}
	t.used = 0
	t.shift = uint8(64 - bits.Len(uint(len(t.slots)-1)))
}

// slot returns the index of the chain of hash h, or of the empty slot
// where it goes.
func (t *chainTable) slot(h uint64) int {
	return t.slotOfTag(uint32(h >> 32))
}

func (t *chainTable) slotOfTag(tag uint32) int {
	mask := len(t.slots) - 1
	i := int((uint64(tag) * 0x9E3779B97F4A7C15) >> t.shift)
	for {
		s := &t.slots[i]
		if s.head == 0 || s.tag == tag {
			return i
		}
		i = (i + 1) & mask
	}
}

// headAt returns the chain head in slot i, or 0 when it is empty.
func (t *chainTable) headAt(i int) int32 {
	return t.slots[i].head
}

// setHead sets the head of the chain of hash h, given i = t.slot(h).
func (t *chainTable) setHead(i int, h uint64, head int32) {
	if t.slots[i].head == 0 {
		if 2*(t.used+1) > len(t.slots) {
			t.grow()
			i = t.slot(h)
		}
		t.used++
		t.slots[i].tag = uint32(h >> 32)
	}
	t.slots[i].head = head
}

func (t *chainTable) grow() {
	old := t.slots
	t.slots = make([]chainSlot, 2*len(old))
	t.shift--
	for _, s := range old {
		if s.head != 0 {
			t.slots[t.slotOfTag(s.tag)] = s
		}
	}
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
