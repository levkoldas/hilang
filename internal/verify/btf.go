package verify

import (
	"encoding/binary"
	"fmt"
)

// A BTF reader (Documentation/bpf/btf.rst): the .BTF section's types and
// strings, and the .BTF.ext section's func_info and line_info, checked as
// the kernel's btf_parse and check_btf_func/check_btf_line check them.

// BTF kinds.
const (
	btfKindVoid      = 0
	btfKindInt       = 1
	btfKindPtr       = 2
	btfKindArray     = 3
	btfKindStruct    = 4
	btfKindUnion     = 5
	btfKindEnum      = 6
	btfKindFwd       = 7
	btfKindTypedef   = 8
	btfKindVolatile  = 9
	btfKindConst     = 10
	btfKindRestrict  = 11
	btfKindFunc      = 12
	btfKindFuncProto = 13
	btfKindVar       = 14
	btfKindDatasec   = 15
	btfKindFloat     = 16
	btfKindDeclTag   = 17
	btfKindTypeTag   = 18
	btfKindEnum64    = 19
	btfMagic         = 0xeb9f
)

// BTFMember is a struct member, a function parameter or a DATASEC
// variable: its name, type and offset (bits for a member, bytes for a
// variable, whose Size is set).
type BTFMember struct {
	Name   string
	Type   uint32
	Offset uint32
	Size   uint32
}

// BTFType is one type. SizeOrType is the size (INT, STRUCT, UNION, ENUM,
// DATASEC) or the referenced type (PTR, TYPEDEF, modifiers, FUNC,
// FUNC_PROTO's result, VAR).
type BTFType struct {
	Kind       uint8
	Name       string
	Vlen       uint16
	KindFlag   bool
	SizeOrType uint32
	// IntEncoding and IntBits describe an INT; Elem, Index and Nelems an
	// ARRAY; Linkage a FUNC (Vlen) or a VAR.
	IntEncoding, IntBits uint32
	Elem, Index, Nelems  uint32
	Linkage              uint32
	Members              []BTFMember
}

// BTF is a parsed .BTF section: Types[0] is void.
type BTF struct {
	Types   []BTFType
	strings []byte
}

// BTFFuncInfo is a func_info record: the instruction (byte offset in its
// section) a function starts at and its FUNC type.
type BTFFuncInfo struct {
	InsnOff, TypeID uint32
}

// BTFLineInfo is a line_info record.
type BTFLineInfo struct {
	InsnOff    uint32
	File, Line string
	LineNum    uint32
	Col        uint32
	// raw is the record's file_name_off, line_off and line_col.
	raw [3]uint32
}

// BTFExt is a parsed .BTF.ext section, per section name.
type BTFExt struct {
	FuncInfo map[string][]BTFFuncInfo
	LineInfo map[string][]BTFLineInfo
}

func (b *BTF) str(off uint32) (string, error) {
	if int(off) >= len(b.strings) {
		return "", fmt.Errorf("btf: string offset %d beyond the %d-byte string table", off, len(b.strings))
	}
	end := int(off)
	for end < len(b.strings) && b.strings[end] != 0 {
		end++
	}
	if end == len(b.strings) {
		return "", fmt.Errorf("btf: string at %d is not NUL-terminated", off)
	}
	return string(b.strings[off:end]), nil
}

// btfIdent reports a C identifier (btf_name_valid_identifier).
func btfIdent(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || i > 0 && c >= '0' && c <= '9') {
			return false
		}
	}
	return true
}

// btfSectionName reports a DATASEC name the kernel accepts: printable,
// no spaces (btf_name_valid_section).
func btfSectionName(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] <= ' ' || s[i] > '~' {
			return false
		}
	}
	return true
}

// ParseBTF reads and checks a .BTF section.
func ParseBTF(data []byte) (*BTF, error) {
	le := binary.LittleEndian
	if len(data) < 24 || le.Uint16(data) != btfMagic {
		return nil, fmt.Errorf("btf: bad magic or truncated header")
	}
	if data[2] != 1 || data[3] != 0 {
		return nil, fmt.Errorf("btf: version %d flags %d, want 1 and 0", data[2], data[3])
	}
	hdr := le.Uint32(data[4:])
	if hdr < 24 || int(hdr) > len(data) {
		return nil, fmt.Errorf("btf: header length %d", hdr)
	}
	typeOff, typeLen := le.Uint32(data[8:]), le.Uint32(data[12:])
	strOff, strLen := le.Uint32(data[16:]), le.Uint32(data[20:])
	body := data[hdr:]
	if uint64(typeOff)+uint64(typeLen) > uint64(len(body)) || uint64(strOff)+uint64(strLen) > uint64(len(body)) {
		return nil, fmt.Errorf("btf: type or string section beyond the data")
	}
	if typeOff%4 != 0 || typeOff+typeLen > strOff && strOff+strLen > typeOff {
		return nil, fmt.Errorf("btf: misaligned or overlapping sections")
	}
	b := &BTF{Types: []BTFType{{}}, strings: body[strOff : strOff+strLen]}
	if strLen == 0 || b.strings[0] != 0 || b.strings[strLen-1] != 0 {
		return nil, fmt.Errorf("btf: the string table starts and ends with NUL")
	}
	types := body[typeOff : typeOff+typeLen]
	for at := 0; at < len(types); {
		if at+12 > len(types) {
			return nil, fmt.Errorf("btf: truncated type at %d", at)
		}
		info := le.Uint32(types[at+4:])
		name, err := b.str(le.Uint32(types[at:]))
		if err != nil {
			return nil, err
		}
		t := BTFType{Kind: uint8(info >> 24 & 0x1f), Name: name, Vlen: uint16(info), KindFlag: info>>31 != 0,
			SizeOrType: le.Uint32(types[at+8:])}
		at += 12
		words := func(n int) ([]uint32, error) {
			if at+4*n > len(types) {
				return nil, fmt.Errorf("btf: type %d (%s) truncated", len(b.Types), t.Name)
			}
			w := make([]uint32, n)
			for i := range w {
				w[i] = le.Uint32(types[at+4*i:])
			}
			at += 4 * n
			return w, nil
		}
		var w []uint32
		switch t.Kind {
		case btfKindInt:
			if w, err = words(1); err == nil {
				t.IntEncoding, t.IntBits = w[0]>>24&0xf, w[0]&0xff
			}
		case btfKindArray:
			if w, err = words(3); err == nil {
				t.Elem, t.Index, t.Nelems = w[0], w[1], w[2]
			}
		case btfKindStruct, btfKindUnion:
			if w, err = words(3 * int(t.Vlen)); err == nil {
				for i := range int(t.Vlen) {
					n, err := b.str(w[3*i])
					if err != nil {
						return nil, err
					}
					t.Members = append(t.Members, BTFMember{Name: n, Type: w[3*i+1], Offset: w[3*i+2]})
				}
			}
		case btfKindEnum:
			_, err = words(2 * int(t.Vlen))
		case btfKindEnum64:
			_, err = words(3 * int(t.Vlen))
		case btfKindFuncProto:
			if w, err = words(2 * int(t.Vlen)); err == nil {
				for i := range int(t.Vlen) {
					n, err := b.str(w[2*i])
					if err != nil {
						return nil, err
					}
					t.Members = append(t.Members, BTFMember{Name: n, Type: w[2*i+1]})
				}
			}
		case btfKindVar:
			if w, err = words(1); err == nil {
				t.Linkage = w[0]
			}
		case btfKindDatasec:
			if w, err = words(3 * int(t.Vlen)); err == nil {
				for i := range int(t.Vlen) {
					t.Members = append(t.Members, BTFMember{Type: w[3*i], Offset: w[3*i+1], Size: w[3*i+2]})
				}
			}
		case btfKindDeclTag:
			_, err = words(1)
		case btfKindFunc:
			t.Linkage = uint32(t.Vlen)
		case btfKindPtr, btfKindFwd, btfKindTypedef, btfKindVolatile, btfKindConst, btfKindRestrict, btfKindFloat, btfKindTypeTag:
		default:
			return nil, fmt.Errorf("btf: type %d has unknown kind %d", len(b.Types), t.Kind)
		}
		if err != nil {
			return nil, err
		}
		b.Types = append(b.Types, t)
	}
	return b, b.check()
}

// check applies the kernel's per-kind rules: names where they must (and
// must not) be, referenced types that exist, functions whose type is a
// prototype, members inside their struct, variables in DATASECs.
func (b *BTF) check() error {
	n := uint32(len(b.Types))
	ref := func(id uint32, t *BTFType, what string) error {
		if id >= n {
			return fmt.Errorf("btf: %s %q refers to type %d of %d", what, t.Name, id, n)
		}
		return nil
	}
	for id := uint32(1); id < n; id++ {
		t := &b.Types[id]
		switch t.Kind {
		case btfKindInt:
			// An INT's name is a C type name ("long long"), spaces and all.
			if t.Name == "" || t.IntBits > 128 || t.IntBits > 8*t.SizeOrType || t.SizeOrType > 16 || t.SizeOrType&(t.SizeOrType-1) != 0 {
				return fmt.Errorf("btf: int %d (%q, %d bytes, %d bits) is malformed", id, t.Name, t.SizeOrType, t.IntBits)
			}
		case btfKindPtr, btfKindTypedef, btfKindVolatile, btfKindConst, btfKindRestrict, btfKindTypeTag:
			if t.Kind == btfKindPtr && t.Name != "" {
				return fmt.Errorf("btf: pointer %d has a name", id)
			}
			if t.Kind == btfKindTypedef && !btfIdent(t.Name) {
				return fmt.Errorf("btf: typedef %d has the invalid name %q", id, t.Name)
			}
			if err := ref(t.SizeOrType, t, "type"); err != nil {
				return err
			}
		case btfKindArray:
			if t.Name != "" {
				return fmt.Errorf("btf: array %d has a name", id)
			}
			if err := ref(t.Elem, t, "array element"); err != nil {
				return err
			}
			if err := ref(t.Index, t, "array index"); err != nil {
				return err
			}
			if ix := b.Types[t.Index]; ix.Kind != btfKindInt {
				return fmt.Errorf("btf: array %d is indexed by a non-int", id)
			}
		case btfKindStruct, btfKindUnion:
			if t.Name != "" && !btfIdent(t.Name) {
				return fmt.Errorf("btf: struct %d has the invalid name %q", id, t.Name)
			}
			for _, m := range t.Members {
				if m.Name != "" && !btfIdent(m.Name) {
					return fmt.Errorf("btf: struct %d member %q has an invalid name", id, m.Name)
				}
				if err := ref(m.Type, t, "member"); err != nil {
					return err
				}
				size, err := b.Size(m.Type)
				if err != nil {
					return err
				}
				if uint64(m.Offset)+8*uint64(size) > 8*uint64(t.SizeOrType) {
					return fmt.Errorf("btf: struct %d member %q lies outside its %d bytes", id, m.Name, t.SizeOrType)
				}
			}
		case btfKindFunc:
			if !btfIdent(t.Name) {
				return fmt.Errorf("btf: func %d has the invalid name %q", id, t.Name)
			}
			if t.Linkage > 2 {
				return fmt.Errorf("btf: func %q has linkage %d", t.Name, t.Linkage)
			}
			if err := ref(t.SizeOrType, t, "func"); err != nil {
				return err
			}
			if b.Types[t.SizeOrType].Kind != btfKindFuncProto {
				return fmt.Errorf("btf: func %q's type %d is no prototype", t.Name, t.SizeOrType)
			}
		case btfKindFuncProto:
			if t.Name != "" {
				return fmt.Errorf("btf: prototype %d has a name", id)
			}
			if err := ref(t.SizeOrType, t, "result"); err != nil {
				return err
			}
			for _, p := range t.Members {
				if p.Name != "" && !btfIdent(p.Name) {
					return fmt.Errorf("btf: prototype %d parameter %q has an invalid name", id, p.Name)
				}
				if err := ref(p.Type, t, "parameter"); err != nil {
					return err
				}
			}
		case btfKindVar:
			if !btfIdent(t.Name) || t.Linkage > 2 {
				return fmt.Errorf("btf: var %d (%q, linkage %d) is malformed", id, t.Name, t.Linkage)
			}
			if err := ref(t.SizeOrType, t, "var"); err != nil {
				return err
			}
		case btfKindDatasec:
			if !btfSectionName(t.Name) {
				return fmt.Errorf("btf: datasec %d has the invalid name %q", id, t.Name)
			}
			end := uint32(0)
			for _, v := range t.Members {
				if err := ref(v.Type, t, "datasec entry"); err != nil {
					return err
				}
				if b.Types[v.Type].Kind != btfKindVar {
					return fmt.Errorf("btf: datasec %q entry %d is no var", t.Name, v.Type)
				}
				if v.Offset < end || uint64(v.Offset)+uint64(v.Size) > uint64(t.SizeOrType) {
					return fmt.Errorf("btf: datasec %q entries overlap or overflow", t.Name)
				}
				size, err := b.Size(b.Types[v.Type].SizeOrType)
				if err != nil {
					return err
				}
				if size != v.Size {
					return fmt.Errorf("btf: datasec %q entry %q is %d bytes, its type %d", t.Name, b.Types[v.Type].Name, v.Size, size)
				}
				end = v.Offset + v.Size
			}
		}
	}
	return nil
}

// Size is the size in bytes of type id.
func (b *BTF) Size(id uint32) (uint32, error) {
	for range 32 {
		if id == 0 || int(id) >= len(b.Types) {
			return 0, fmt.Errorf("btf: type %d has no size", id)
		}
		t := &b.Types[id]
		switch t.Kind {
		case btfKindInt, btfKindStruct, btfKindUnion, btfKindEnum, btfKindEnum64, btfKindDatasec, btfKindFloat:
			return t.SizeOrType, nil
		case btfKindPtr:
			return 8, nil
		case btfKindArray:
			size, err := b.Size(t.Elem)
			return size * t.Nelems, err
		case btfKindTypedef, btfKindVolatile, btfKindConst, btfKindRestrict, btfKindTypeTag, btfKindVar:
			id = t.SizeOrType
		default:
			return 0, fmt.Errorf("btf: type %d (kind %d) has no size", id, t.Kind)
		}
	}
	return 0, fmt.Errorf("btf: type %d: modifier chain too long", id)
}

// resolve skips modifiers and typedefs.
func (b *BTF) resolve(id uint32) uint32 {
	for range 32 {
		if int(id) >= len(b.Types) {
			return id
		}
		switch b.Types[id].Kind {
		case btfKindTypedef, btfKindVolatile, btfKindConst, btfKindRestrict, btfKindTypeTag:
			id = b.Types[id].SizeOrType
		default:
			return id
		}
	}
	return id
}

// ParseBTFExt reads and checks a .BTF.ext section against its BTF:
// func_info records name FUNC types, line_info records valid strings.
func ParseBTFExt(data []byte, b *BTF) (*BTFExt, error) {
	le := binary.LittleEndian
	if len(data) < 24 || le.Uint16(data) != btfMagic || data[2] != 1 {
		return nil, fmt.Errorf("btf.ext: bad header")
	}
	hdr := le.Uint32(data[4:])
	if hdr < 24 || int(hdr) > len(data) {
		return nil, fmt.Errorf("btf.ext: header length %d", hdr)
	}
	body := data[hdr:]
	ext := &BTFExt{FuncInfo: map[string][]BTFFuncInfo{}, LineInfo: map[string][]BTFLineInfo{}}
	sections := func(off, n uint32, minRecord uint32, each func(sec string, rec []byte) error) error {
		if n == 0 {
			return nil
		}
		if uint64(off)+uint64(n) > uint64(len(body)) || n < 4 {
			return fmt.Errorf("btf.ext: info beyond the section")
		}
		info := body[off : off+n]
		rec := le.Uint32(info)
		if rec < minRecord {
			return fmt.Errorf("btf.ext: record size %d below %d", rec, minRecord)
		}
		for at := 4; at < len(info); {
			if at+8 > len(info) {
				return fmt.Errorf("btf.ext: truncated section header")
			}
			name, err := b.str(le.Uint32(info[at:]))
			if err != nil {
				return err
			}
			count := le.Uint32(info[at+4:])
			at += 8
			if count == 0 || uint64(at)+uint64(count)*uint64(rec) > uint64(len(info)) {
				return fmt.Errorf("btf.ext: section %q has %d records beyond the data", name, count)
			}
			for range count {
				if err := each(name, info[at:at+int(rec)]); err != nil {
					return err
				}
				at += int(rec)
			}
		}
		return nil
	}
	err := sections(le.Uint32(data[8:]), le.Uint32(data[12:]), 8, func(sec string, r []byte) error {
		fi := BTFFuncInfo{InsnOff: le.Uint32(r), TypeID: le.Uint32(r[4:])}
		if int(fi.TypeID) >= len(b.Types) || b.Types[fi.TypeID].Kind != btfKindFunc {
			return fmt.Errorf("btf.ext: func_info of %s at %d names type %d, no func", sec, fi.InsnOff, fi.TypeID)
		}
		if fi.InsnOff%8 != 0 {
			return fmt.Errorf("btf.ext: func_info of %s at byte %d is not on an instruction", sec, fi.InsnOff)
		}
		if prev := ext.FuncInfo[sec]; len(prev) > 0 && prev[len(prev)-1].InsnOff >= fi.InsnOff {
			return fmt.Errorf("btf.ext: func_info of %s is not in increasing order", sec)
		}
		ext.FuncInfo[sec] = append(ext.FuncInfo[sec], fi)
		return nil
	})
	if err != nil {
		return nil, err
	}
	err = sections(le.Uint32(data[16:]), le.Uint32(data[20:]), 16, func(sec string, r []byte) error {
		file, err := b.str(le.Uint32(r[4:]))
		if err != nil {
			return err
		}
		line, err := b.str(le.Uint32(r[8:]))
		if err != nil {
			return err
		}
		col := le.Uint32(r[12:])
		li := BTFLineInfo{InsnOff: le.Uint32(r), File: file, Line: line, LineNum: col >> 10, Col: col & 0x3ff,
			raw: [3]uint32{le.Uint32(r[4:]), le.Uint32(r[8:]), col}}
		if li.InsnOff%8 != 0 {
			return fmt.Errorf("btf.ext: line_info of %s at byte %d is not on an instruction", sec, li.InsnOff)
		}
		if prev := ext.LineInfo[sec]; len(prev) > 0 && prev[len(prev)-1].InsnOff >= li.InsnOff {
			return fmt.Errorf("btf.ext: line_info of %s is not in strictly increasing order", sec)
		}
		ext.LineInfo[sec] = append(ext.LineInfo[sec], li)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return ext, nil
}
