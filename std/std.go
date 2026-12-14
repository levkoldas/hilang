// Package std embeds the sources of the HILANG standard library: module
// std::name is the file name.hi of this directory. The compiler elaborates
// and kernel-checks them like any other module (internal/core); nothing
// about the library is described on the Go side.
package std

import (
	"embed"
	"io/fs"
	"slices"
	"strings"
)

//go:embed *.hi
var files embed.FS

// Prefix is the path prefix of the standard library's modules.
const Prefix = "std::"

// Source returns the text of the standard library module path (`std::list`).
func Source(path string) ([]byte, bool) {
	name, ok := strings.CutPrefix(path, Prefix)
	if !ok || name == "" || strings.ContainsAny(name, "/:.") {
		return nil, false
	}
	src, err := files.ReadFile(name + ".hi")
	if err != nil {
		return nil, false
	}
	return src, true
}

// Modules lists the standard library's module paths in sorted order.
func Modules() []string {
	entries, err := fs.ReadDir(files, ".")
	if err != nil {
		panic(err) // the embedded directory always reads
	}
	var out []string
	for _, e := range entries {
		if name, ok := strings.CutSuffix(e.Name(), ".hi"); ok {
			out = append(out, Prefix+name)
		}
	}
	slices.Sort(out)
	return out
}
