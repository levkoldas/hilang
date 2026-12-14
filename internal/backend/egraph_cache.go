package backend

import (
	"maps"
	"slices"
	"sync"

	"hilang/internal/hash"
)

// baseCache memoizes the decoded e-graphs of base saturations by content
// hash, so consecutive functions do not re-decode the same base. Query
// values are content-addressed, so equal hashes mean equal blobs. Entries
// are immutable: callers merge into a clone.
var baseCache struct {
	sync.Mutex
	m     map[hash.Hash]*egraph
	order []hash.Hash
}

// baseCacheEntries bounds baseCache (FIFO eviction).
const baseCacheEntries = 4

// cachedBase returns the decoded e-graph of the saturation blob with hash
// h, decoding blob on a miss. The result must not be mutated.
func cachedBase(h hash.Hash, blob []byte) (*egraph, error) {
	baseCache.Lock()
	defer baseCache.Unlock()
	if g, ok := baseCache.m[h]; ok {
		return g, nil
	}
	e, err := decodeElaborator(blob)
	if err != nil {
		return nil, err
	}
	if baseCache.m == nil {
		baseCache.m = map[hash.Hash]*egraph{}
	}
	baseCache.m[h] = e.g
	baseCache.order = append(baseCache.order, h)
	if len(baseCache.order) > baseCacheEntries {
		delete(baseCache.m, baseCache.order[0])
		baseCache.order = baseCache.order[1:]
	}
	return e.g, nil
}

// clone copies the mutable graph storage. Laws, claim payloads and the
// contents of existing justification rows are immutable and shared.
func (g *egraph) clone() *egraph {
	c := *g
	c.nodes = slices.Clone(g.nodes)
	c.isConst = slices.Clone(g.isConst)
	c.constVal = slices.Clone(g.constVal)
	c.hash = maps.Clone(g.hash)
	// These slices have the same element type but grow independently.
	// Limit every resulting slice's capacity so an append cannot
	// overwrite its neighbor.
	size := len(g.parent) + len(g.next) + len(g.proofNext) + len(g.proofWhy) + len(g.dirty) + len(g.pending)
	for _, uses := range g.uses {
		size += len(uses)
	}
	packed := make([]int32, size)
	take := func(src []int32) []int32 {
		if src == nil {
			return nil
		}
		n := copy(packed, src)
		out := packed[:n:n]
		packed = packed[n:]
		return out
	}
	c.parent = take(g.parent)
	c.next = take(g.next)
	c.proofNext = take(g.proofNext)
	c.proofWhy = take(g.proofWhy)
	c.dirty = take(g.dirty)
	c.pending = take(g.pending)
	c.uses = make([][]int32, len(g.uses))
	for i, uses := range g.uses {
		c.uses[i] = take(uses)
	}
	c.witness = maps.Clone(g.witness)
	c.claims = slices.Clone(g.claims)
	c.orig = slices.Clone(g.orig)
	c.justs = make([][]int32, len(g.justs))
	copy(c.justs, g.justs)
	c.foldClaims = maps.Clone(g.foldClaims)
	return &c
}
