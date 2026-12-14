package codegen

import (
	"bytes"
	"debug/elf"
	"fmt"
	"sort"
	"strings"
)

type loadSegment struct {
	offset uint64
	addr   uint64
	bytes  []byte
}

// Image converts a linked ELF image into a raw firmware image. "bin" is
// the memory image from the lowest loaded address to the end of the last
// segment's file bytes, gaps between segments zero-filled (a loader copies
// it to that address and jumps to its first byte, the startup code); "hex"
// is Intel HEX records with extended linear address records when
// required.
func Image(data []byte, format string) ([]byte, error) {
	segments, err := elfLoadSegments(data)
	if err != nil {
		return nil, err
	}
	switch strings.ToLower(format) {
	case "bin":
		lo, hi := segments[0].addr, uint64(0)
		for _, s := range segments {
			lo = min(lo, s.addr)
			hi = max(hi, s.addr+uint64(len(s.bytes)))
		}
		out := make([]byte, hi-lo)
		for _, s := range segments {
			copy(out[s.addr-lo:], s.bytes)
		}
		return out, nil
	case "hex":
		return intelHex(segments), nil
	default:
		return nil, fmt.Errorf("codegen: unsupported image format %q (want bin or hex)", format)
	}
}

func elfLoadSegments(data []byte) ([]loadSegment, error) {
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("codegen: image input is not an ELF file: %w", err)
	}
	if f.Class != elf.ELFCLASS64 || f.Data != elf.ELFDATA2LSB {
		return nil, fmt.Errorf("codegen: image requires little-endian ELF64")
	}
	if f.Type != elf.ET_EXEC && f.Type != elf.ET_DYN {
		return nil, fmt.Errorf("codegen: image requires an executable ELF (e_type=%s)", f.Type)
	}
	var loads []loadSegment
	for _, p := range f.Progs {
		if p.Type != elf.PT_LOAD {
			continue
		}
		if p.Off+p.Filesz > uint64(len(data)) {
			return nil, fmt.Errorf("codegen: ELF PT_LOAD segment exceeds file size")
		}
		addr := p.Paddr
		if addr == 0 {
			addr = p.Vaddr
		}
		loads = append(loads, loadSegment{offset: p.Off, addr: addr, bytes: data[p.Off : p.Off+p.Filesz]})
	}
	if len(loads) == 0 {
		return nil, fmt.Errorf("codegen: ELF image has no PT_LOAD segments")
	}
	sort.Slice(loads, func(i, j int) bool { return loads[i].addr < loads[j].addr })
	return loads, nil
}

func intelHex(loads []loadSegment) []byte {
	var out strings.Builder
	var currentHigh uint64 = ^uint64(0)
	for _, seg := range loads {
		for i := 0; i < len(seg.bytes); i += 16 {
			addr := seg.addr + uint64(i)
			high := addr >> 16
			if high != currentHigh {
				fmt.Fprintf(&out, ":02000004%04X", high&0xffff)
				out.WriteString(hexChecksum([]byte{0x02, 0x00, 0x00, 0x04, byte(high >> 8), byte(high)}))
				out.WriteByte('\n')
				currentHigh = high
			}
			end := i + 16
			if end > len(seg.bytes) {
				end = len(seg.bytes)
			}
			chunk := seg.bytes[i:end]
			record := []byte{byte(len(chunk)), byte(addr >> 8), byte(addr), 0x00}
			record = append(record, chunk...)
			out.WriteByte(':')
			out.WriteString(strings.ToUpper(fmt.Sprintf("%x", record)))
			out.WriteString(hexChecksum(record))
			out.WriteByte('\n')
		}
	}
	out.WriteString(":00000001FF\n")
	return []byte(out.String())
}

func hexChecksum(record []byte) string {
	var sum byte
	for _, b := range record {
		sum += b
	}
	return fmt.Sprintf("%02X", byte(-sum))
}
