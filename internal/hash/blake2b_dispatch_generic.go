//go:build !amd64 || purego

package hash

func blake2bBlocks(h *[8]uint64, blocks []byte, t uint64, last bool) {
	blake2bBlocksGeneric(h, blocks, t, last)
}
