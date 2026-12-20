package compiler

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/codegen"
	"hilang/internal/core"
	"hilang/internal/ir"
)

// Separate compilation. Whole-program compilation is the default: the
// imported modules' declarations are linked into the program's CORE, so
// the backend inlines, specializes and allocates registers across module
// boundaries, and every function is local to one object. With --separate
// each imported module is compiled to its own library object (--library)
// and the program's object calls into them through relocations; the cost
// is a call per cross-module use, the arena registers reserved in every
// object, and no cross-module optimization — which is why it is not the
// default.
//
// The object ABI is the backend's native calling convention over
// first-order machine values plus the closure ABI (core closureabi.go),
// so what crosses objects is decided per function:
//
//   - A function whose result holds no function value, whose parameters
//     are first-order values or closures crossing by the closure ABI,
//     and whose effects native code performs itself (built-in effects
//     and @[native] ones such as std::io's Io; erased parameters vanish
//     on both sides) is exported by its library under its qualified name
//     and called through a relocation. A closure crosses as a code
//     address and an environment when its arguments and result are
//     first-order and native code performs its row: the importer passes
//     its closure ABI entry, and the library calls it indirectly under
//     the row its type declares. The body may handle effects and build
//     closures internally: the library lowers its effects with each
//     exported function as a root (core.LowerEffects), with no evidence
//     from a caller.
//   - A function returning a closure, taking one that is not first-order
//     or performs an effect a caller handles, or performing such an
//     effect itself, has no single machine-level instance: its closures
//     are defunctionalized against the closure constructors of the whole
//     program and its handlers resolved at each call site. Its library
//     exports its checked definition (the declaration importers link,
//     re-certified with them), and each importer instantiates it: the
//     closure- and evidence-specialized first-order instances its calls
//     need are compiled into the importer's object, and they call the
//     library's exported functions through relocations like any other
//     code there. Generic functions are instantiated the same way, once
//     per type.
//
// Both sides decide from the same declaration (the importer's copy of an
// imported declaration is the library's, renamed), so they agree on what
// crosses objects and on its name, and a separately linked program runs
// the code a whole-program build runs.

// exportable reports whether d is called across objects (see above).
func exportable(d *core.Decl, fo *firstOrder) bool {
	if d.Kind != "fn" || d.Body == nil || !fo.native(d.Effect) {
		return false
	}
	for _, p := range d.Params {
		if p == nil || p.Type == nil {
			return false
		}
		if p.Mult == ir.Erased {
			if p.Type.Kind == core.KType {
				return false // generic: instantiated per type by importers
			}
			continue
		}
		if p.Implicit || p.Instance || p.Type.Kind == core.KType || fo.holdsFunction(p.Type) && !fo.crossesAsClosure(p.Type) {
			return false
		}
	}
	return !fo.holdsFunction(d.Result)
}

// native reports whether native code performs every effect of row
// itself: the row is closed and no label names an effect a caller
// handles.
func (fo *firstOrder) native(row core.Row) bool {
	if row.Tail != "" {
		return false
	}
	for _, l := range row.Labels {
		// A label is an effect or one of its operations (Counter.bump).
		if effect, _, _ := strings.Cut(l, "."); fo.handled[effect] {
			return false
		}
	}
	return true
}

// crossesAsClosure reports whether a parameter of type t crosses objects
// by the closure ABI (core closureabi.go): t is a function type whose
// arguments and result are first-order values and whose row native code
// performs.
func (fo *firstOrder) crossesAsClosure(t *core.Term) bool {
	params, result, row, ok := core.ClosureType(t)
	if !ok || len(params) == 0 || result == nil || !fo.native(row) || fo.holdsFunction(result) {
		return false
	}
	for _, p := range params {
		if p.Implicit || p.Instance || p.Type == nil || p.Type.Kind == core.KType || fo.holdsFunction(p.Type) {
			return false
		}
	}
	return true
}

// firstOrder answers which types can hold a function value, and which
// effects are handled by evidence rather than performed natively, in
// one module.
type firstOrder struct {
	data    map[string]*core.Decl // data types by name
	aliases map[string]*core.Term // type synonyms by name
	memo    map[string]bool       // data and synonym names decided
	handled map[string]bool       // effects that are not @[native]
}

func newFirstOrder(md core.ModuleData) *firstOrder {
	fo := &firstOrder{data: map[string]*core.Decl{}, aliases: map[string]*core.Term{}, memo: map[string]bool{}, handled: map[string]bool{}}
	for i := range md.Decls {
		d := &md.Decls[i]
		switch d.Kind {
		case "data":
			fo.data[d.Name] = d
		case "type":
			fo.aliases[d.Name] = d.Result
		case "effect":
			if !d.HasAttr("native") {
				fo.handled[d.Name] = true
			}
		}
	}
	return fo
}

// holdsFunction reports whether a value of type t can hold a function:
// t is an arrow or mentions one, or names a data type with a constructor
// field (not erased) that can, or a synonym of such a type.
func (fo *firstOrder) holdsFunction(t *core.Term) bool {
	if t == nil {
		return false
	}
	if t.Kind == core.KPi {
		return true
	}
	if t.Name != "" && (t.Kind == core.KVar || t.Kind == core.KCon) {
		if fo.named(t.Name) {
			return true
		}
	}
	for _, a := range t.Args {
		if fo.holdsFunction(a) {
			return true
		}
	}
	for _, b := range t.Binds {
		if b != nil && fo.holdsFunction(b.Type) {
			return true
		}
	}
	return fo.holdsFunction(t.Type)
}

// named decides a data type or synonym by name; a type being decided is
// assumed function-free (a recursive occurrence adds nothing).
func (fo *firstOrder) named(name string) bool {
	if v, ok := fo.memo[name]; ok {
		return v
	}
	fo.memo[name] = false
	v := false
	if alias, ok := fo.aliases[name]; ok {
		v = fo.holdsFunction(alias)
	} else if d := fo.data[name]; d != nil {
		for _, c := range d.Ctors {
			for t := c.Type; t != nil && t.Kind == core.KPi && !v; t = t.Args[0] {
				for _, b := range t.Binds {
					if b != nil && b.Mult != ir.Erased && fo.holdsFunction(b.Type) {
						v = true
					}
				}
			}
		}
	}
	fo.memo[name] = v
	return v
}

// markSeparate marks md's declarations for the backend (backend
// separate.go): a library's own exportable functions "export", and every
// exportable function of another imported module (not the standard
// library, which each object compiles for itself) "extern".
func markSeparate(md core.ModuleData, library bool) core.ModuleData {
	out := md
	out.Decls = slices.Clone(md.Decls)
	fo := newFirstOrder(md)
	for i := range out.Decls {
		d := &out.Decls[i]
		if !exportable(d, fo) {
			continue
		}
		var mark string
		switch qualified := strings.Contains(d.Name, "::"); {
		case !qualified && library:
			mark = backend.ModifierExport
		case qualified && !strings.HasPrefix(d.Name, "std::"):
			mark = backend.ModifierExtern
		default:
			continue
		}
		d.Modifiers = append(slices.Clone(d.Modifiers), mark)
	}
	return out
}

// libraryObjects compiles every module the program imported (the files
// its locator loaded besides the program itself) to a library object.
func libraryObjects(cfg config, loc *locator) ([]string, [][]byte, error) {
	var paths []string
	sources := map[string][]byte{}
	for _, f := range loc.files {
		if f.path == "" || f.path == loc.primary {
			continue
		}
		if _, seen := sources[f.path]; !seen {
			paths = append(paths, f.path)
			sources[f.path] = f.src
		}
	}
	sort.Strings(paths)
	objects := make([][]byte, len(paths))
	for i, path := range paths {
		lib := cfg
		lib.emit, lib.library, lib.separate, lib.image, lib.explain = "obj", true, true, "", false
		// The program's imports were checked against its workspace when it
		// loaded them; a package's own modules against their manifest.
		lib.imports.graph = nil
		out, _, err := compile(sources[path], lib, Options{SourcePath: path})
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", path, err)
		}
		objects[i] = out
	}
	return paths, objects, nil
}

// linkSeparate links the program's object with its libraries' objects.
func linkSeparate(cfg config, loc *locator, program []byte) ([]byte, error) {
	paths, objects, err := libraryObjects(cfg, loc)
	if err != nil {
		return nil, err
	}
	return codegen.Link(cfg.target, append([]string{loc.primary}, paths...), append([][]byte{program}, objects...), cfg.link)
}
