package core

import (
	"bytes"
	"fmt"
	"strings"
	"sync"

	"hilang/internal/hash"
	"hilang/internal/syntax"
	"hilang/std"
)

// importedMacros collects the macros of the modules f imports, and of the
// prelude it opens, under the names f may use them by: `path::m` and
// `alias::m` always, and the bare `m` for the prelude and an `@[open]`
// import unless two opened modules both export m. A macro is exported
// with its module's top-level names, so its template's free references
// mean the defining module's declarations wherever it is expanded
// (syntax.Expand).
func importedMacros(f *syntax.File, resolve Resolver) (map[string]syntax.Macro, error) {
	out := map[string]syntax.Macro{}
	short := map[string]int{}
	add := func(ms []syntax.Macro, prefixes []string, open bool) {
		for _, m := range ms {
			for _, p := range prefixes {
				out[p+"::"+m.Decl.Name] = m
			}
			if open {
				short[m.Decl.Name]++
				out[m.Decl.Name] = m
			}
		}
	}
	if implicitPrelude(f) {
		ms, err := stdMacros(preludePath)
		if err != nil {
			return nil, fmt.Errorf("core: the prelude: %w", err)
		}
		add(ms, []string{preludePath}, true)
	}
	for _, d := range f.Decls {
		if d.Kind != syntax.DeclImport {
			continue
		}
		var ms []syntax.Macro
		if strings.HasPrefix(d.Path, std.Prefix) {
			var err error
			if ms, err = stdMacros(d.Path); err != nil {
				return nil, fmt.Errorf("import %s: %w", d.Path, err)
			}
		} else {
			if resolve == nil {
				return nil, typeError(d.Span, "import %s: no module resolver is configured", d.Path)
			}
			src, err := resolve(d.Path)
			if err != nil {
				return nil, typeError(d.Span, "import %s: %v", d.Path, err)
			}
			if ms, err = sourceMacros(src); err != nil {
				return nil, fmt.Errorf("import %s: %w", d.Path, err)
			}
		}
		prefixes := []string{d.Path}
		if d.Alias != "" {
			prefixes = append(prefixes, d.Alias)
		}
		add(ms, prefixes, HasSyntaxAttr(d.Attributes, openAttr))
	}
	for name, n := range short {
		if n > 1 {
			delete(out, name) // exported by two opened modules: qualified only
		}
	}
	return out, nil
}

// sourceMacros parses a module's source for the macros it exports. A
// module that never mentions the keyword declares none and is not parsed.
func sourceMacros(src []byte) ([]syntax.Macro, error) {
	if !bytes.Contains(src, []byte("macro")) {
		return nil, nil
	}
	f, err := syntax.Parse(src, hash.Bytes(src))
	if err != nil {
		return nil, err
	}
	return syntax.ModuleMacros(f), nil
}

// stdMacros are the macros a library module exports, read once per
// compiler process: library sources are fixed in the binary.
func stdMacros(path string) ([]syntax.Macro, error) {
	v, _ := stdMacroCache.LoadOrStore(path, &stdMacroEntry{})
	c := v.(*stdMacroEntry)
	c.once.Do(func() {
		src, ok := std.Source(path)
		if !ok {
			c.err = fmt.Errorf("the standard library has no module %s", path)
			return
		}
		c.macros, c.err = sourceMacros(src)
	})
	return c.macros, c.err
}

type stdMacroEntry struct {
	once   sync.Once
	macros []syntax.Macro
	err    error
}

var stdMacroCache sync.Map // library path → *stdMacroEntry
