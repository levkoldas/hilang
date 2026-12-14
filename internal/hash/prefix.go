package hash

import (
	"bytes"
	"slices"
)

const prefixCheckpointBytes = 16 * blake2bBlockSize

// PrefixCache accelerates raw digests of successive immutable payloads with
// a common prefix. It is reusable from its zero value and retains the most
// recent large payload's prefix. It must not be used concurrently.
type PrefixCache struct {
	prefix []byte
	states [][8]uint64
}

// Sum returns Bytes(data). Only blocks strictly before the final block can
// be reused: their compression state does not depend on the total length.
func (c *PrefixCache) Sum(data []byte) Hash {
	if len(data) <= prefixCheckpointBytes {
		return Bytes(data)
	}
	count := (len(data) - 1) / prefixCheckpointBytes
	states := c.states[:min(count, len(c.states))]
	off := 0
	for i := range states {
		end := off + prefixCheckpointBytes
		if !bytes.Equal(c.prefix[off:end], data[off:end]) {
			states = states[:i]
			break
		}
		off = end
	}

	h := blake2bInit()
	if len(states) != 0 {
		h = states[len(states)-1]
	}
	states = slices.Grow(states, count-len(states))
	for len(states) < count {
		end := off + prefixCheckpointBytes
		blake2bBlocks(&h, data[off:end], blake2bBlockSize, false)
		off = end
		states = append(states, h)
	}
	c.prefix, c.states = data[:off], states
	return Hash(sum256Tail(&h, nil, data[off:], uint64(len(data))))
}
