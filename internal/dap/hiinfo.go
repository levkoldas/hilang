package dap

import (
	"bytes"
	"debug/elf"
	"errors"
	"fmt"
	"os"
	"sort"
	"strconv"

	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/pkg/manifest"
)

// hiModule is what the manifest embedded in a binary says about the
// program: the elaborated CORE module it was compiled from (declarations
// with their effect rows, grades, contracts and proof obligations), the
// program's grade bounds, and the source text when the file on disk is
// still the one compiled.
type hiModule struct {
	target  string
	source  hash.Hash
	src     []byte // nil when no file on disk matches source
	srcPath string
	decls   map[string]*core.Decl
	regions []string // module-level region declarations
	obls    []core.Obligation
	grades  map[string]any
}

// loadHI reads the manifest of an executable. A binary without a manifest
// has no HILANG information (nil, nil); candidates are the source files the
// line table names, searched for the compiled one.
func loadHI(artifact []byte, candidates []string) (*hiModule, error) {
	f, err := elf.NewFile(bytes.NewReader(artifact))
	if err != nil {
		return nil, err
	}
	if f.Section(manifest.ELFSection) == nil {
		return nil, nil
	}
	raw, _, err := manifest.Extract(artifact)
	if err != nil {
		return nil, err
	}
	m, err := manifest.Decode(raw)
	if err != nil {
		return nil, err
	}
	md, err := core.DecodeData(m.Validation.Core)
	if err != nil {
		return nil, fmt.Errorf("manifest CORE module: %w", err)
	}
	h := &hiModule{target: m.Target, source: md.Source, decls: map[string]*core.Decl{}, obls: md.Obligations}
	h.grades, _ = m.Fields["grades"].(map[string]any)
	for i := range md.Decls {
		d := &md.Decls[i]
		switch d.Kind {
		case "region":
			h.regions = append(h.regions, d.Name)
		default:
			if d.Name != "" {
				h.decls[d.Name] = d
			}
		}
	}
	for _, path := range candidates {
		src, err := os.ReadFile(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			return nil, err
		}
		if hash.Bytes(src) == md.Source {
			h.src, h.srcPath = src, path
			break
		}
	}
	return h, nil
}

// offset is the byte offset of a 1-based line and column of the source.
func (h *hiModule) offset(line, col int) (uint32, bool) {
	if h.src == nil || line < 1 {
		return 0, false
	}
	l, start := 1, 0
	for i, c := range h.src {
		if l == line {
			break
		}
		if c == '\n' {
			l++
			start = i + 1
		}
	}
	if l != line {
		return 0, false
	}
	return uint32(start + max(col-1, 0)), true
}

func (h *hiModule) lineOf(off uint32) int {
	line, _ := compiler.LineCol(h.src, int(off))
	return line
}

// within reports whether span s lies in the compiled file inside outer.
func within(s, outer ir.Span) bool {
	return s.File == outer.File && s.Lo >= outer.Lo && s.Lo <= outer.Hi
}

// ghosts are a declaration's erased (multiplicity 0) parameters: they
// exist in the proof, not in the program's memory.
func (h *hiModule) ghosts(d *core.Decl) []variable {
	var out []variable
	for _, b := range d.Params {
		if b.Mult == ir.Erased {
			out = append(out, variable{Name: b.Name, Value: "erased (multiplicity 0)", Type: typeText(b.Type)})
		}
	}
	return out
}

// paramType is the elaborated type of a runtime parameter.
func paramType(d *core.Decl, name string) string {
	if d == nil {
		return ""
	}
	for _, b := range d.Params {
		if b.Name == name {
			return typeText(b.Type)
		}
	}
	return ""
}

func typeText(t *core.Term) string {
	if t == nil {
		return ""
	}
	return t.String()
}

// proof lists a declaration's contracts and the proof obligations its
// body generated, with how each was discharged.
func (h *hiModule) proof(d *core.Decl) []variable {
	var out []variable
	for i, c := range d.Contracts {
		text := c.Text
		if c.Formula != nil {
			text = c.Formula.String()
		}
		out = append(out, variable{Name: fmt.Sprintf("%s#%d", c.Kind, i), Value: text, Type: "Contract"})
	}
	for _, o := range h.obls {
		if !within(o.Span, d.Span) {
			continue
		}
		status := "open"
		if o.Discharged {
			status = "discharged"
			if o.Solver != "" {
				status += " by " + o.Solver
			}
		}
		name := fmt.Sprintf("%s#%d", o.Kind, o.ID)
		if h.src != nil && o.Span.File == h.source {
			name += " (line " + strconv.Itoa(h.lineOf(o.Span.Lo)) + ")"
		}
		out = append(out, variable{Name: name, Value: o.Goal + " — " + status, Type: "Obligation"})
	}
	return out
}

// effects is a declaration's elaborated effect row.
func effects(d *core.Decl) []variable {
	out := []variable{{Name: "row", Value: d.Effect.String(), Type: "EffectRow"}}
	for _, l := range d.Effect.Labels {
		out = append(out, variable{Name: l, Value: "in the row", Type: "Effect"})
	}
	if d.Effect.Tail != "" {
		out = append(out, variable{Name: d.Effect.Tail, Value: "row variable", Type: "EffectRow"})
	}
	return out
}

// grade is a declaration's grade and the program's grade bounds from the
// manifest.
func (h *hiModule) grade(d *core.Decl) []variable {
	out := []variable{{Name: "grade", Value: d.Grade.String(), Type: "Grade"}}
	keys := make([]string, 0, len(h.grades))
	for k := range h.grades {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		out = append(out, variable{Name: "program." + k, Value: fmt.Sprint(h.grades[k]), Type: "Grade"})
	}
	return out
}

// regions are the module's region declarations and the lexical regions
// of d whose scope contains the stop position.
func (h *hiModule) activeRegions(d *core.Decl, line, col int) []variable {
	out := make([]variable, 0, len(h.regions))
	for _, name := range h.regions {
		out = append(out, variable{Name: name, Value: "declared", Type: "Region"})
	}
	off, ok := h.offset(line, col)
	if !ok || d == nil || d.Span.File != h.source {
		return out
	}
	var walk func(t *core.Term)
	walk = func(t *core.Term) {
		if t == nil {
			return
		}
		if t.Kind == core.KNewRegion && t.Span.File == h.source && off >= t.Span.Lo && off < t.Span.Hi {
			for _, b := range t.Binds {
				out = append(out, variable{Name: b.Name, Type: "Region",
					Value: fmt.Sprintf("active (lines %d–%d)", h.lineOf(t.Span.Lo), h.lineOf(t.Span.Hi))})
			}
		}
		for _, a := range t.Args {
			walk(a)
		}
		for _, c := range t.Cases {
			walk(c.Body)
		}
	}
	walk(d.Body)
	return out
}
