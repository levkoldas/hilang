package link

import (
	"bytes"
	"fmt"
	"strconv"
	"strings"
)

// Archive is a static library (ar(1) format, as GNU ar and llvm-ar write
// it): its relocatable members, in file order. The linker loads a member
// only when it defines a symbol that is undefined so far, repeating
// until no member resolves anything new, so the order of archives and
// of their members never changes which members a program links (the
// rule of lld and mold, unlike the single pass of GNU ld).
type Archive struct {
	Name    string
	Members []*Object
}

// IsArchive reports whether data is an ar(1) archive.
func IsArchive(data []byte) bool { return bytes.HasPrefix(data, []byte("!<arch>\n")) }

// ReadArchive decodes a static library: every member that is an ELF
// relocatable object, skipping the symbol index (/ and /SYM64/), which
// the linker recomputes from the members themselves. GNU long member
// names (the // table) are resolved for diagnostics.
func ReadArchive(name string, data []byte) (*Archive, error) {
	if bytes.HasPrefix(data, []byte("!<thin>\n")) {
		return nil, fmt.Errorf("link: %s: thin archives name their members' files; pass the objects themselves", name)
	}
	if !IsArchive(data) {
		return nil, fmt.Errorf("link: %s: not an ar archive", name)
	}
	a := &Archive{Name: name}
	var longNames []byte
	for off := 8; off < len(data); {
		if off+60 > len(data) {
			return nil, fmt.Errorf("link: %s: truncated member header at %#x", name, off)
		}
		hdr := data[off : off+60]
		if hdr[58] != '`' || hdr[59] != '\n' {
			return nil, fmt.Errorf("link: %s: malformed member header at %#x", name, off)
		}
		size, err := strconv.ParseUint(strings.TrimSpace(string(hdr[48:58])), 10, 64)
		if err != nil || uint64(off+60)+size > uint64(len(data)) {
			return nil, fmt.Errorf("link: %s: bad member size at %#x", name, off)
		}
		body := data[off+60 : off+60+int(size)]
		member := strings.TrimRight(string(hdr[:16]), " ")
		off += 60 + int(size) + int(size&1) // members are 2-byte aligned
		switch {
		case member == "/" || member == "/SYM64/" || member == "__.SYMDEF" || member == "__.SYMDEF SORTED":
			continue
		case member == "//":
			longNames = body
			continue
		case strings.HasPrefix(member, "/"):
			at, err := strconv.Atoi(member[1:])
			if err != nil || at < 0 || at >= len(longNames) {
				return nil, fmt.Errorf("link: %s: bad long member name %q", name, member)
			}
			end := bytes.IndexByte(longNames[at:], '\n')
			if end < 0 {
				end = len(longNames) - at
			}
			member = strings.TrimSuffix(string(longNames[at:at+end]), "/")
		default:
			member = strings.TrimSuffix(member, "/")
		}
		if !bytes.HasPrefix(body, []byte("\x7fELF")) {
			continue // not an object (a text file some archivers add)
		}
		o, err := Read(name+"("+member+")", body)
		if err != nil {
			return nil, err
		}
		a.Members = append(a.Members, o)
	}
	return a, nil
}

// defines reports whether o has a global definition of name that can
// resolve an undefined reference: a strong or weak definition, not a
// common symbol's (which an archive member is not loaded for, as in
// every Unix linker).
func defines(o *Object, name string) bool {
	for _, s := range o.Symbols {
		if s.Global && s.Section != Undef && s.Name == name && !strings.HasPrefix(sectionName(o, s.Section), ".bss.common.") {
			return true
		}
	}
	return false
}

func sectionName(o *Object, sec int) string {
	if sec < 0 || sec >= len(o.Sections) {
		return ""
	}
	return o.Sections[sec].Name
}

// selectMembers appends to objs every archive member the link needs:
// those defining a symbol some loaded object leaves undefined (a weak
// undefined reference loads nothing), to a fixpoint.
func selectMembers(objs []*Object, archives []*Archive) []*Object {
	if len(archives) == 0 {
		return objs
	}
	defined := map[string]bool{}
	undefined := map[string]bool{}
	note := func(o *Object) {
		for _, s := range o.Symbols {
			if !s.Global || s.Name == "" {
				continue
			}
			if s.Section != Undef {
				defined[s.Name] = true
			} else if !s.Weak {
				undefined[s.Name] = true
			}
		}
	}
	for _, o := range objs {
		note(o)
	}
	loaded := make([][]bool, len(archives))
	for i, a := range archives {
		loaded[i] = make([]bool, len(a.Members))
	}
	for changed := true; changed; {
		changed = false
		for ai, a := range archives {
			for mi, m := range a.Members {
				if loaded[ai][mi] {
					continue
				}
				for name := range undefined {
					if !defined[name] && defines(m, name) {
						loaded[ai][mi], changed = true, true
						objs = append(objs, m)
						note(m)
						break
					}
				}
			}
		}
	}
	return objs
}
