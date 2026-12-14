//go:build !purego

package hash

import "golang.org/x/sys/cpu"

// blake2bBlocks compresses one or more complete blocks with a common counter
// and final flag. The final block is always passed alone.
func blake2bBlocks(h *[8]uint64, blocks []byte, t uint64, last bool) {
	if !cpu.X86.HasAVX2 {
		blake2bBlocksGeneric(h, blocks, t, last)
		return
	}
	// Bound time spent in a non-preemptible assembly call on large inputs.
	const batchBytes = 64 << 10
	for len(blocks) > batchBytes {
		blake2bCompressAVX2(h, blocks[:batchBytes], t, last)
		blocks = blocks[batchBytes:]
	}
	blake2bCompressAVX2(h, blocks, t, last)
}

//go:noescape
func blake2bCompressAVX2(h *[8]uint64, blocks []byte, t uint64, last bool)
