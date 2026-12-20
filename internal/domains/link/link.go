// Package link implements the linking passes of §23.5 on the module's
// real code: the backend compiles the program for x86-64 into an ELF
// relocatable object (internal/codegen), internal/link links it into a
// static executable, and the passes read both with an independent ELF
// reader (debug/elf).
//
// mold-link resolves and relocates the inputs in parallel, the mold way:
// one worker per input section scans its relocations and computes every
// patched word from the resolved symbol table, and the patches are
// applied to the linked image with its relocation sites cleared. The
// parallel result must be byte-identical to the linker's output, which
// must itself be deterministic (two links, one image).
//
// bisection-link-verify re-validates the evidence after layout: every
// function's code in the executable is the validated code of the object,
// up to the relocated words, and the executable carries the object's
// manifest note with the build ID that is its content address. On a
// mismatch, binary search over the functions in layout order finds the
// first one whose code no longer matches.
package link

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
	"sync"

	"hilang/internal/codegen"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/native"
	"hilang/internal/hash"
	"hilang/internal/ir"
	ilink "hilang/internal/link"
)

// DiagCode is the diagnostic code of the link passes.
const DiagCode = "domain-link"

// Triple is the target the passes link for.
const Triple = "x86_64-unknown-linux-gnu"

// Program is a module linked for verification.
type Program struct {
	Decl *core.Decl // the @[verify_link] entry
	// View is the linked module's view, on which the backend's refused
	// changes are noted (domains.View.NoteRefused).
	View *domains.View
	// Inputs are the relocatable objects in link order, as read back from
	// their ELF bytes.
	Inputs []*ilink.Object
	// Manifest is the content the executable's manifest note carries.
	Manifest []byte
	// Image is the linked executable.
	Image []byte
}

// Extract compiles and links the module when a declaration asks for link
// verification (@[verify_link]); ok is false otherwise.
func Extract(v *domains.View) (*Program, bool, error) {
	var at *core.Decl
	for _, d := range v.Attributed("verify_link") {
		if !strings.Contains(d.Name, "::") {
			at = d
			break
		}
	}
	if at == nil {
		return nil, false, nil
	}
	g, err := Build(v)
	if err != nil {
		return nil, true, domains.Diagnostic(DiagCode, at.Span, "%v", err)
	}
	g.Decl = at
	return g, true, nil
}

// Build compiles v's module to an ELF object for Triple and links it.
func Build(v *domains.View) (*Program, error) {
	md := v.Data
	obj, err := native.Emit(v, md, 4)
	if err != nil {
		return nil, fmt.Errorf("link: compiling the module: %w", err)
	}
	o, err := native.Options(4)
	if err != nil {
		return nil, err
	}
	digest := hash.Bytes(core.Encode(*md))
	u := codegen.Unit{Triple: Triple, Object: obj, Manifest: digest[:], CPU: o.CPU}
	data, err := codegen.Object(u)
	if err != nil {
		return nil, fmt.Errorf("link: writing the object: %w", err)
	}
	in, err := ilink.Read(md.Module+".o", data)
	if err != nil {
		return nil, fmt.Errorf("link: reading the object back: %w", err)
	}
	image, err := codegen.Executable(u, nil)
	if err != nil {
		return nil, fmt.Errorf("link: linking: %w", err)
	}
	return &Program{View: v, Inputs: []*ilink.Object{in}, Manifest: digest[:], Image: image}, nil
}

// skipped are the input sections the linker does not place: it writes
// its own build ID, comment and stack note, and merges the property notes.
func skipped(s *ilink.Section) bool {
	switch s.Name {
	case ".note.gnu.build-id", ".comment", ".note.GNU-stack":
		return true
	}
	return s.Type == ilink.SHTNote && s.Name == ".note.gnu.property"
}

// outputName is the output section an input section joins (the linker's
// rule: .text.*, .rodata.*, .data.* and .bss.* merge into their base).
func outputName(name string) string {
	if name == ".text.vectors" {
		return name
	}
	for _, base := range []string{".text", ".rodata", ".data", ".bss"} {
		if name == base || strings.HasPrefix(name, base+".") {
			return base
		}
	}
	return name
}

// layout is where each input section lands: its output section and its
// offset there, input sections concatenated in input order at their
// alignment.
type layout struct {
	out map[[2]int]string
	off map[[2]int]uint64
}

func (g *Program) layout() layout {
	l := layout{out: map[[2]int]string{}, off: map[[2]int]uint64{}}
	size := map[string]uint64{}
	for oi, o := range g.Inputs {
		for si, s := range o.Sections {
			if skipped(s) {
				continue
			}
			name := outputName(s.Name)
			a := max(s.Align, 1)
			size[name] = (size[name] + a - 1) / a * a
			l.out[[2]int{oi, si}], l.off[[2]int{oi, si}] = name, size[name]
			if s.Type == ilink.SHTNoBits {
				size[name] += s.Size
			} else {
				size[name] += uint64(len(s.Data))
			}
		}
	}
	return l
}

// image is the linked executable as an independent ELF reader sees it.
type image struct {
	f        *elf.File
	sections map[string]*elf.Section
}

func (g *Program) open() (image, error) {
	f, err := elf.NewFile(bytes.NewReader(g.Image))
	if err != nil {
		return image{}, fmt.Errorf("link: the executable is not a readable ELF file: %w", err)
	}
	im := image{f: f, sections: map[string]*elf.Section{}}
	for _, s := range f.Sections {
		im.sections[s.Name] = s
	}
	return im, nil
}

// fileOffset is the file offset of address addr in output section name.
func (im image) fileOffset(name string, addr uint64, n uint64) (uint64, bool) {
	s := im.sections[name]
	if s == nil || s.Type == elf.SHT_NOBITS || addr < s.Addr || addr+n > s.Addr+s.Size {
		return 0, false
	}
	return s.Offset + addr - s.Addr, true
}

// symbols resolves every symbol of every input to its address: a
// definition at its output section's address plus its input section's
// offset plus its value; an undefined symbol at its one global definition.
func (g *Program) symbols(l layout, im image) ([]map[int]uint64, map[string]uint64, error) {
	globals := map[string]uint64{}
	addrs := make([]map[int]uint64, len(g.Inputs))
	for oi, o := range g.Inputs {
		addrs[oi] = map[int]uint64{}
		for si, s := range o.Symbols {
			switch {
			case s.Section == ilink.Abs:
				addrs[oi][si] = s.Value
			case s.Section >= 0:
				name, ok := l.out[[2]int{oi, s.Section}]
				sec := im.sections[name]
				if !ok || sec == nil {
					continue // in a section the linker does not place
				}
				addrs[oi][si] = sec.Addr + l.off[[2]int{oi, s.Section}] + s.Value
			default:
				continue
			}
			if s.Global {
				if _, dup := globals[s.Name]; dup {
					return nil, nil, fmt.Errorf("link: %s defines %s a second time", o.Name, s.Name)
				}
				globals[s.Name] = addrs[oi][si]
			}
		}
	}
	for oi, o := range g.Inputs {
		for si, s := range o.Symbols {
			if s.Section != ilink.Undef || s.Name == "" {
				continue
			}
			a, ok := globals[s.Name]
			if !ok {
				return nil, nil, fmt.Errorf("link: %s refers to %s, which no input defines", o.Name, s.Name)
			}
			addrs[oi][si] = a
		}
	}
	return addrs, globals, nil
}

// patch is one relocated word: where it lies in the file and its bytes.
type patch struct {
	off  uint64
	data []byte
}

// relocate computes the patches of input section si of object oi.
func relocate(o *ilink.Object, oi, si int, l layout, im image, addrs []map[int]uint64) ([]patch, error) {
	s := o.Sections[si]
	name, placed := l.out[[2]int{oi, si}]
	sec := im.sections[name]
	if !placed || sec == nil || sec.Flags&elf.SHF_ALLOC == 0 || name == ".eh_frame" {
		// Unplaced, unloaded or rewritten by the linker (the unwind
		// tables, merged with their terminator and search table).
		return nil, nil
	}
	if o.Machine != ilink.EMX86_64 {
		return nil, fmt.Errorf("link: %s is not an x86-64 object", o.Name)
	}
	base := sec.Addr + l.off[[2]int{oi, si}]
	var out []patch
	for _, r := range s.Relocs {
		S, ok := addrs[oi][r.Symbol]
		if !ok {
			return nil, fmt.Errorf("link: %s: a relocation in %s refers to a symbol in an unplaced section", o.Name, s.Name)
		}
		P := base + r.Offset
		v := int64(S) + r.Addend
		var word []byte
		switch r.Type {
		case 1: // R_X86_64_64
			word = binary.LittleEndian.AppendUint64(nil, uint64(v))
		case 24: // R_X86_64_PC64
			word = binary.LittleEndian.AppendUint64(nil, uint64(v-int64(P)))
		case 2, 4: // R_X86_64_PC32, R_X86_64_PLT32
			d := v - int64(P)
			if d < -1<<31 || d >= 1<<31 {
				return nil, fmt.Errorf("link: %s: a 32-bit PC-relative relocation in %s overflows", o.Name, s.Name)
			}
			word = binary.LittleEndian.AppendUint32(nil, uint32(int32(d)))
		case 10, 11: // R_X86_64_32, R_X86_64_32S
			word = binary.LittleEndian.AppendUint32(nil, uint32(v))
		default:
			return nil, fmt.Errorf("link: %s: relocation type %d in %s", o.Name, r.Type, s.Name)
		}
		off, ok := im.fileOffset(name, P, uint64(len(word)))
		if !ok {
			return nil, fmt.Errorf("link: %s: a relocation in %s falls outside %s", o.Name, s.Name, name)
		}
		out = append(out, patch{off: off, data: word})
	}
	return out, nil
}

// Link is mold-link's result.
type Link struct {
	Digest      string `json:"digest"`
	Bytes       uint64 `json:"bytes"`
	Inputs      uint64 `json:"inputs"`
	Sections    uint64 `json:"sections"`
	Symbols     uint64 `json:"symbols"`
	Relocations uint64 `json:"relocations"`
}

// ParallelLink relocates the inputs in parallel, one worker per input
// section, onto the executable with its relocation sites cleared, and
// requires the result to be byte-identical to the linker's image, which a
// second link must reproduce ("mold-link").
func (g *Program) ParallelLink() (Link, error) {
	l := g.layout()
	im, err := g.open()
	if err != nil {
		return Link{}, err
	}
	addrs, globals, err := g.symbols(l, im)
	if err != nil {
		return Link{}, err
	}
	type job struct{ oi, si int }
	var jobs []job
	for oi, o := range g.Inputs {
		for si, s := range o.Sections {
			if len(s.Relocs) > 0 {
				jobs = append(jobs, job{oi, si})
			}
		}
	}
	results := make([][]patch, len(jobs))
	errs := make([]error, len(jobs))
	var wg sync.WaitGroup
	for k, j := range jobs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			results[k], errs[k] = relocate(g.Inputs[j.oi], j.oi, j.si, l, im, addrs)
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return Link{}, err
		}
	}
	out := slices.Clone(g.Image)
	n := 0
	for _, ps := range results {
		for _, p := range ps {
			clear(out[p.off : p.off+uint64(len(p.data))])
		}
	}
	var wg2 sync.WaitGroup
	for _, ps := range results {
		n += len(ps)
		wg2.Add(1)
		go func() {
			defer wg2.Done()
			for _, p := range ps {
				copy(out[p.off:], p.data)
			}
		}()
	}
	wg2.Wait()
	if i := firstDiff(out, g.Image); i >= 0 {
		return Link{}, domains.Diagnostic(DiagCode, g.span(), "the parallel relocation differs from the linker's image at file offset %#x", i)
	}
	again, err := Build(g.View)
	if err != nil {
		return Link{}, err
	}
	if !bytes.Equal(again.Image, g.Image) {
		return Link{}, domains.Diagnostic(DiagCode, g.span(), "two links of the module differ: the linker is not deterministic")
	}
	secs := 0
	for _, o := range g.Inputs {
		secs += len(o.Sections)
	}
	return Link{Digest: hash.Bytes(g.Image).String(), Bytes: uint64(len(g.Image)), Inputs: uint64(len(g.Inputs)),
		Sections: uint64(secs), Symbols: uint64(len(globals)), Relocations: uint64(n)}, nil
}

func firstDiff(a, b []byte) int {
	if len(a) != len(b) {
		return min(len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			return i
		}
	}
	return -1
}

func (g *Program) span() ir.Span {
	if g.Decl == nil {
		return ir.Span{}
	}
	return g.Decl.Span
}

// function is one function's code: in its input section and in the image.
type function struct {
	name     string
	obj, sec int
	value    uint64
	size     uint64
	addr     uint64
}

// relocWidth is the number of bytes an x86-64 relocation patches.
func relocWidth(typ uint32) uint64 {
	switch typ {
	case 1, 24:
		return 8
	}
	return 4
}

// Revalidate re-checks the evidence after layout ("bisection-link-
// verify"): the executable carries the object's manifest note and the
// build ID that is the manifest's content address, and every function's
// code in the executable is its code in the object — the code the backend
// translation-validated — apart from the words its relocations patch. A
// function that no longer matches is found by binary search over the
// functions in layout order (a prefix of matching functions stays
// matching, so the predicate is monotone) and rejected.
func (g *Program) Revalidate() (map[string]any, error) {
	im, err := g.open()
	if err != nil {
		return nil, err
	}
	if err := g.checkNotes(im); err != nil {
		return nil, err
	}
	l := g.layout()
	addrs, _, err := g.symbols(l, im)
	if err != nil {
		return nil, err
	}
	var fns []function
	for oi, o := range g.Inputs {
		for si, s := range o.Symbols {
			if s.Type != ilink.STTFunc || s.Section < 0 || s.Size == 0 {
				continue
			}
			a, ok := addrs[oi][si]
			if !ok {
				continue
			}
			fns = append(fns, function{name: s.Name, obj: oi, sec: s.Section, value: s.Value, size: s.Size, addr: a})
		}
	}
	slices.SortFunc(fns, func(a, b function) int {
		switch {
		case a.addr < b.addr:
			return -1
		case a.addr > b.addr:
			return 1
		}
		return 0
	})
	matches := func(f function) bool {
		sec := g.Inputs[f.obj].Sections[f.sec]
		if f.value+f.size > uint64(len(sec.Data)) {
			return false
		}
		want := slices.Clone(sec.Data[f.value : f.value+f.size])
		name := l.out[[2]int{f.obj, f.sec}]
		off, ok := im.fileOffset(name, f.addr, f.size)
		if !ok {
			return false
		}
		got := slices.Clone(g.Image[off : off+f.size])
		for _, r := range sec.Relocs {
			lo, hi := r.Offset, r.Offset+relocWidth(r.Type)
			if hi <= f.value || lo >= f.value+f.size {
				continue
			}
			for i := max(lo, f.value); i < min(hi, f.value+f.size); i++ {
				want[i-f.value], got[i-f.value] = 0, 0
			}
		}
		return bytes.Equal(want, got)
	}
	ok := func(k int) bool {
		for _, f := range fns[:k] {
			if !matches(f) {
				return false
			}
		}
		return true
	}
	if !ok(len(fns)) {
		lo, hi := 0, len(fns) // ok(lo), !ok(hi)
		for hi-lo > 1 {
			mid := (lo + hi) / 2
			if ok(mid) {
				lo = mid
			} else {
				hi = mid
			}
		}
		f := fns[hi-1]
		return nil, domains.Diagnostic(DiagCode, g.span(), "after layout the code of %s at %#x is not the validated code of %s", f.name, f.addr, g.Inputs[f.obj].Name)
	}
	return map[string]any{"functions": uint64(len(fns)), "manifest": hash.Bytes(g.Manifest).String()}, nil
}

// checkNotes requires the executable's manifest note to carry the
// object's manifest and its GNU build ID to be the manifest's address.
func (g *Program) checkNotes(im image) error {
	desc := func(name string) ([]byte, error) {
		s := im.sections[name]
		if s == nil {
			return nil, domains.Diagnostic(DiagCode, g.span(), "the executable has no %s", name)
		}
		data, err := s.Data()
		if err != nil || len(data) < 12 {
			return nil, domains.Diagnostic(DiagCode, g.span(), "the executable's %s is unreadable", name)
		}
		namesz, descsz := binary.LittleEndian.Uint32(data), binary.LittleEndian.Uint32(data[4:])
		at := 12 + (uint64(namesz)+3)&^3
		if at+uint64(descsz) > uint64(len(data)) {
			return nil, domains.Diagnostic(DiagCode, g.span(), "the executable's %s is malformed", name)
		}
		return data[at : at+uint64(descsz)], nil
	}
	m, err := desc(".note.hilang.manifest")
	if err != nil {
		return err
	}
	if !bytes.Equal(m, g.Manifest) {
		return domains.Diagnostic(DiagCode, g.span(), "the executable's manifest note is not the object's manifest")
	}
	id, err := desc(".note.gnu.build-id")
	if err != nil {
		return err
	}
	if want := hash.Bytes(g.Manifest); !bytes.Equal(id, want[:]) {
		return domains.Diagnostic(DiagCode, g.span(), "the executable's build ID is not the content address of its manifest")
	}
	return nil
}
