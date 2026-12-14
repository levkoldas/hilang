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

// exportable reports whether d can be called across objects: a first-order
// function over values (no type, instance or function parameters) whose
// effects are the built-in ones native code performs directly. Generic,
// higher-order and effect-polymorphic functions are compiled into each
// object that uses them instead.
func exportable(d *core.Decl) bool {
	if d.Kind != "fn" || d.Body == nil || d.Effect.Tail != "" {
		return false
	}
	for _, l := range d.Effect.Labels {
		if l != "io" && l != "alloc" {
			return false
		}
	}
	for _, p := range d.Params {
		if p == nil || p.Implicit || p.Instance || p.Mult == ir.Erased || p.Type == nil ||
			p.Type.Kind == core.KType || p.Type.Kind == core.KPi {
			return false
		}
	}
	return d.Result == nil || d.Result.Kind != core.KPi
}

// markSeparate marks md's declarations for the backend (backend
// separate.go): a library's own exportable functions "export", and every
// exportable function of another imported module (not the standard
// library, which each object compiles for itself) "extern".
func markSeparate(md core.ModuleData, library bool) core.ModuleData {
	out := md
	out.Decls = slices.Clone(md.Decls)
	for i := range out.Decls {
		d := &out.Decls[i]
		if !exportable(d) {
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
	return codegen.Link(cfg.target, append([]string{loc.primary}, paths...), append([][]byte{program}, objects...))
}
