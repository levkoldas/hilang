package codegen

import (
	"encoding/hex"

	"hilang/internal/backend"
	"hilang/internal/hash"
)

// Assembly is the listing of u's machine code (Intel syntax on x86-64, GNU
// syntax on AArch64, RISC-V and eBPF, WAT on Wasm) with a label per
// function and block, the constant pool and the manifest digest.
func Assembly(u Unit) ([]byte, error) {
	t, err := lookupTarget(u.Triple)
	if err != nil {
		return nil, err
	}
	obj := u.Object
	listing, err := backend.Listing(obj.Target, obj.Text, obj.Funcs, obj.Relocs)
	if err != nil {
		return nil, err
	}
	out := make([]byte, 0, len(listing)+256)
	out = append(out, "# HILANG — target "...)
	out = append(out, t.triple...)
	out = append(out, '\n')
	out = append(out, listing...)
	if len(obj.DataSyms) != 0 {
		out = append(out, "\n.section .rodata\n"...)
		for _, d := range obj.DataSyms {
			out = append(out, d.Name...)
			out = append(out, ":\n\t.byte\t"...)
			out = appendHexBytes(out, obj.Rodata[d.Offset:d.Offset+d.Size])
			out = append(out, '\n')
		}
	}
	digest := hash.Bytes(u.Manifest)
	out = append(out, "\n# manifest "...)
	out = hex.AppendEncode(out, digest[:])
	return append(out, '\n'), nil
}

func appendHexBytes(dst, code []byte) []byte {
	const digits = "0123456789abcdef"
	for i, x := range code {
		if i != 0 {
			dst = append(dst, ',')
		}
		dst = append(dst, '0', 'x', digits[x>>4], digits[x&15])
	}
	return dst
}
