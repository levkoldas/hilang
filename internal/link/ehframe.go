package link

import (
	"fmt"
	"sort"
)

// ehRecord is one CIE or FDE of a .eh_frame section.
type ehRecord struct {
	off  uint64 // of the length field
	body []byte // after the length field
	cie  bool
}

func ehRecords(data []byte) ([]ehRecord, error) {
	var out []ehRecord
	for off := uint64(0); off+4 <= uint64(len(data)); {
		n := uint64(le.Uint32(data[off:]))
		if n == 0 {
			break // terminator
		}
		if n == 0xffffffff || off+4+n > uint64(len(data)) || n < 4 {
			return nil, fmt.Errorf("link: malformed .eh_frame record at %#x", off)
		}
		body := data[off+4 : off+4+n]
		out = append(out, ehRecord{off: off, body: body, cie: le.Uint32(body) == 0})
		off += 4 + n
	}
	return out, nil
}

func (l *linker) countFDEs() (int, error) {
	frame := l.byName[".eh_frame"]
	n := 0
	for _, p := range frame.parts {
		recs, err := ehRecords(l.objs[p.obj].Sections[p.sec].Data)
		if err != nil {
			return 0, fmt.Errorf("%s: %w", l.objs[p.obj].Name, err)
		}
		for _, r := range recs {
			if !r.cie {
				n++
			}
		}
	}
	return n, nil
}

func uleb(b []byte) (uint64, []byte) {
	var v uint64
	for shift := uint(0); len(b) > 0; shift += 7 {
		c := b[0]
		b = b[1:]
		v |= uint64(c&0x7f) << shift
		if c&0x80 == 0 {
			break
		}
	}
	return v, b
}

// fdeEncoding is the pointer encoding of FDE addresses a CIE declares
// (its 'R' augmentation), DW_EH_PE_absptr without one.
func fdeEncoding(cie []byte) (byte, error) {
	b := cie[5:] // CIE id, version
	aug := ""
	for len(b) > 0 && b[0] != 0 {
		aug += string(b[0])
		b = b[1:]
	}
	if len(b) == 0 {
		return 0, fmt.Errorf("link: unterminated CIE augmentation")
	}
	b = b[1:]
	_, b = uleb(b) // code alignment
	_, b = uleb(b) // data alignment (SLEB: same length)
	_, b = uleb(b) // return address register
	if len(aug) == 0 || aug[0] != 'z' {
		return 0x00, nil
	}
	_, b = uleb(b) // augmentation data length
	for _, c := range aug[1:] {
		switch c {
		case 'R':
			return b[0], nil
		case 'P':
			return 0, fmt.Errorf("link: CIE personality routines are not supported")
		case 'L':
			b = b[1:]
		}
	}
	return 0x00, nil
}

// ehFrameHdr builds .eh_frame_hdr at address hdrAddr for the linked
// .eh_frame: the frame pointer and a table of (function start, FDE)
// pairs sorted by start, both as offsets from the header
// (DW_EH_PE_datarel|sdata4), which unwinders search by binary search.
func ehFrameHdr(frame *outSection, hdrAddr uint64) ([]byte, error) {
	recs, err := ehRecords(frame.data)
	if err != nil {
		return nil, err
	}
	type row struct{ pc, fde int64 }
	var rows []row
	cies := map[uint64]byte{}
	for _, r := range recs {
		if r.cie {
			enc, err := fdeEncoding(r.body)
			if err != nil {
				return nil, err
			}
			cies[r.off] = enc
			continue
		}
		cieOff := r.off + 4 - uint64(le.Uint32(r.body))
		enc, ok := cies[cieOff]
		if !ok {
			return nil, fmt.Errorf("link: FDE at %#x names no CIE", r.off)
		}
		field := r.off + 8 // after length and CIE pointer
		var pc int64
		switch enc & 0x0f {
		case 0x0b: // sdata4
			pc = int64(int32(le.Uint32(frame.data[field:])))
		case 0x03: // udata4
			pc = int64(le.Uint32(frame.data[field:]))
		case 0x00: // absptr
			pc = int64(le.Uint64(frame.data[field:]))
		default:
			return nil, fmt.Errorf("link: unsupported FDE pointer encoding %#x", enc)
		}
		if enc&0x70 == 0x10 { // pcrel
			pc += int64(frame.addr + field)
		}
		rows = append(rows, row{pc: pc, fde: int64(frame.addr + r.off)})
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].pc < rows[j].pc })
	out := make([]byte, 12+8*len(rows))
	out[0], out[1], out[2], out[3] = 1, 0x1b, 0x03, 0x3b
	le.PutUint32(out[4:], uint32(int32(int64(frame.addr)-int64(hdrAddr+4))))
	le.PutUint32(out[8:], uint32(len(rows)))
	for i, r := range rows {
		le.PutUint32(out[12+8*i:], uint32(int32(r.pc-int64(hdrAddr))))
		le.PutUint32(out[16+8*i:], uint32(int32(r.fde-int64(hdrAddr))))
	}
	return out, nil
}
