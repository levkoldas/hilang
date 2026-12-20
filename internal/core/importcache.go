package core

import (
	"strings"
	"sync"

	"hilang/internal/hash"
	"hilang/internal/syntax"
	"hilang/std"
)

// A module is sealed when its source text fixes its meaning: every module
// it imports is a library module (fixed by the compiler build) or is pinned
// by a `hash` literal to a source text that is itself sealed. Elaborating
// a sealed module again yields the same CORE, so this process elaborates
// and checks each sealed import once, by its source hash: a chain of
// modules that pin their imports (hirepl's session) elaborates only its
// newest module. An unsealed import is elaborated at every use, since the
// resolver may give its own imports other texts.
var sealedImports sync.Map // hash.Hash → ModuleData

// checkedImport elaborates and checks the import whose source is src
// (with hash h), or returns the sealed module elaborated before.
func checkedImport(src []byte, h hash.Hash, resolve Resolver, stack []string) (ModuleData, error) {
	if md, ok := sealedImports.Load(h); ok {
		return md.(ModuleData), nil
	}
	f, err := syntax.Parse(src, h)
	if err != nil {
		return ModuleData{}, err
	}
	// The pins, before macro expansion may change the declarations.
	var pins []string
	sealed := true
	for _, d := range f.Decls {
		if d.Kind != syntax.DeclImport || strings.HasPrefix(d.Path, std.Prefix) {
			continue
		}
		if d.Hash == "" {
			sealed = false
			break
		}
		pins = append(pins, d.Hash)
	}
	m, err := elaborateParsed(f, resolve, stack)
	if err != nil {
		return ModuleData{}, err
	}
	md, err := CheckAndDecode(m, nil)
	if err != nil {
		return ModuleData{}, err
	}
	// Elaborating f checked each pin against its import's source and
	// elaborated that import here, sealing it if it was sealed.
	for _, pin := range pins {
		ph, err := hash.Parse(pin)
		if err != nil {
			return ModuleData{}, err
		}
		if _, ok := sealedImports.Load(ph); !ok {
			sealed = false
		}
	}
	if sealed {
		sealedImports.Store(h, md)
	}
	return md, nil
}
