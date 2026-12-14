// Package stdlib describes the HILANG standard library (IMPLEMENTABLE-SPEC.md
// Appendix B) from its sources: the modules of package hilang/std, each
// elaborated and admitted by the kernel (core.StdModule). Every
// declaration is content-addressed by its canonical CORE encoding, and
// every module carries the certificates of its proof obligations.
package stdlib

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/std"
)

// Module is one checked standard library module.
type Module struct {
	Path         string    // std::list
	Source       hash.Hash // its source text
	Core         hash.Hash // its kernel-admitted CORE module
	Obligations  int       // proof obligations, each discharged by a certificate
	Certificates int
	Decls        []Decl // the module's own declarations, in source order
}

// Decl is one standard library declaration.
type Decl struct {
	Module    string
	Name      string // qualified: std::list::map
	Kind      string // fn, data, structure, class, instance, theorem, lemma, law, effect, handler, protocol
	Signature string // its type
	Statement string // the proposition, for theorems, lemmas and laws
	Hash      hash.Hash
}

// IsLaw reports whether the declaration states a proved proposition.
func (d Decl) IsLaw() bool { return d.Kind == "theorem" || d.Kind == "lemma" || d.Kind == "law" }

// Modules loads every standard library module, in path order.
func Modules() ([]Module, error) {
	var out []Module
	for _, path := range std.Modules() {
		m, md, src, err := core.StdModule(path)
		if err != nil {
			return nil, fmt.Errorf("stdlib: %s: %w", path, err)
		}
		mod := Module{Path: path, Source: src, Core: m.Hash, Obligations: len(md.Obligations), Certificates: len(md.Certificates)}
		for i := range md.Decls {
			d := &md.Decls[i]
			if d.Name == "" || strings.Contains(d.Name, "::") || d.Kind == "import" {
				continue // imported declarations belong to their own modules
			}
			mod.Decls = append(mod.Decls, describe(path, d))
		}
		out = append(out, mod)
	}
	return out, nil
}

func describe(path string, d *core.Decl) Decl {
	out := Decl{Module: path, Name: path + "::" + d.Name, Kind: d.Kind, Signature: d.Signature().String()}
	switch {
	case d.Kind == "data" && slices.Contains(d.Modifiers, "class"):
		out.Kind = "class"
	case d.Kind == "data" && slices.Contains(d.Modifiers, "structure"):
		out.Kind = "structure"
	case d.Kind == "fn" && slices.Contains(d.Modifiers, "instance"):
		out.Kind = "instance"
	}
	if out.IsLaw() && d.Result != nil {
		out.Statement = d.Result.String()
	}
	out.Hash = hash.Bytes(core.Encode(core.ModuleData{Version: 1, Module: path, Decls: []core.Decl{*d}}))
	return out
}

// Declarations lists every standard library declaration, module by module.
func Declarations() ([]Decl, error) {
	mods, err := Modules()
	if err != nil {
		return nil, err
	}
	var out []Decl
	for _, m := range mods {
		out = append(out, m.Decls...)
	}
	return out, nil
}

// ManifestHash is the content address of the whole library: its modules'
// paths and kernel-admitted CORE hashes.
func ManifestHash() (hash.Hash, error) {
	mods, err := Modules()
	if err != nil {
		return hash.Hash{}, err
	}
	items := make([]map[string]any, len(mods))
	for i, m := range mods {
		items[i] = map[string]any{"module": m.Path, "core": m.Core}
	}
	return hash.From(items), nil
}
