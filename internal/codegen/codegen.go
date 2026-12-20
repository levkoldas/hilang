// Package codegen turns the custom backend's relocatable objects into the
// artifacts hic writes: ELF relocatable objects (with symbols, real
// relocations, DWARF 5 and call frame information), executables linked by
// internal/link (static PIEs on Linux, fixed-address images with startup
// code on freestanding targets), raw firmware images, Wasm modules, eBPF
// objects, and the textual forms (assembly, LLVM IR).
package codegen

import (
	"encoding/binary"
	"fmt"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/hash"
	"hilang/internal/link"
)

// Unit is one compiled module handed to the code generator.
type Unit struct {
	Triple string
	Object *backend.Object
	// Manifest is the artifact's canonical CBOR manifest, carried in the
	// .note.hilang.manifest note (and the build ID derives from the image).
	Manifest []byte
	// CPU is the target CPU's features. On x86-64 the GNU property note
	// records the micro-architecture level they need
	// (GNU_PROPERTY_X86_ISA_1_NEEDED) and the control-flow enforcement
	// the code satisfies (GNU_PROPERTY_X86_FEATURE_1_AND).
	CPU backend.Features
	// Debug locates the code in the sources; nil writes no DWARF.
	Debug *Debug
	// Arena is a freestanding program's arena in bytes (choices.md C6);
	// 0 selects DefaultArenaBytes.
	Arena uint64
}

// StartSymbol is the symbol every executable starts at.
const StartSymbol = "_start"

// symbolName is the ELF symbol of backend function name: the entry
// wrapper is the program's _start, a function compiled from a source
// declaration is named by the declaration (the backend's worker name less
// its "$body" suffix), and generated functions keep their names.
func symbolName(name, entry string) string {
	if name == entry && entry != "" {
		return StartSymbol
	}
	return strings.TrimSuffix(name, "$body")
}

// Object returns the relocatable object of u: an ELF64 object on the
// native targets and eBPF, the module itself on Wasm.
func Object(u Unit) ([]byte, error) {
	t, err := lookupTarget(u.Triple)
	if err != nil {
		return nil, err
	}
	switch {
	case t.wasm():
		return wasmWithManifest(u.Object.Text, u.Manifest), nil
	case t.bpf():
		return bpfObject(u)
	}
	o, err := elfObject(t, u)
	if err != nil {
		return nil, err
	}
	return o.Write()
}

// wasmWithManifest appends the real CBOR hilang.manifest custom section to a
// validated WebAssembly module.
func wasmWithManifest(module, manifest []byte) []byte {
	out := append([]byte(nil), module...)
	if len(manifest) == 0 {
		return out
	}
	const name = "hilang.manifest"
	var body []byte
	body = binary.AppendUvarint(body, uint64(len(name)))
	body = append(body, name...)
	body = append(body, manifest...)
	out = append(out, 0)
	out = binary.AppendUvarint(out, uint64(len(body)))
	out = append(out, body...)
	return out
}

// Foreign is a C object or static archive (.a) an executable links
// (hic --link): code compiled by a C compiler, whose functions the
// program's foreign functions call (choices.md C21).
type Foreign struct {
	Name string
	Data []byte
}

// Executable links u alone into a program, with the C objects and
// archives foreign: through internal/link on the native targets (with the
// freestanding startup code of runtime.go on -none-elf triples), the
// module itself on Wasm. eBPF programs are loaded as objects, so their
// executable form is the object.
func Executable(u Unit, foreign []Foreign) ([]byte, error) {
	t, err := lookupTarget(u.Triple)
	if err != nil {
		return nil, err
	}
	if !t.native() {
		if len(foreign) > 0 {
			return nil, fmt.Errorf("codegen: %s programs link no C code", u.Triple)
		}
		return Object(u)
	}
	o, err := elfObject(t, u)
	if err != nil {
		return nil, err
	}
	return linkObjects(t, []*link.Object{o}, u.Manifest, foreign)
}

// Link links ELF objects (separately compiled HILANG modules, the main
// module's first, and C objects) and the C objects and archives foreign
// into an executable for triple.
func Link(triple string, names []string, objects [][]byte, foreign []Foreign) ([]byte, error) {
	t, err := lookupTarget(triple)
	if err != nil {
		return nil, err
	}
	if !t.native() {
		return nil, fmt.Errorf("codegen: %s programs are not linked from objects", triple)
	}
	objs := make([]*link.Object, len(objects))
	for i, data := range objects {
		if objs[i], err = link.Read(names[i], data); err != nil {
			return nil, err
		}
		if objs[i].Machine != t.machine {
			return nil, fmt.Errorf("codegen: %s is not a %s object", names[i], triple)
		}
	}
	main, manifest, err := programManifest(objs)
	if err != nil {
		return nil, err
	}
	// The program's object goes first: its manifest note is the first in
	// the executable's, the one tools read.
	objs = append([]*link.Object{objs[main]}, append(objs[:main:main], objs[main+1:]...)...)
	return linkObjects(t, objs, manifest, foreign)
}

// programManifest is the manifest of the program's object, the one that
// defines the entry: the executable's manifest and build ID.
func programManifest(objs []*link.Object) (int, []byte, error) {
	for k, o := range objs {
		defines := false
		for _, s := range o.Symbols {
			defines = defines || s.Global && s.Section >= 0 && (s.Name == StartSymbol || s.Name == MainSymbol)
		}
		if i := o.Section(".note.hilang.manifest"); defines && i >= 0 {
			data := o.Sections[i].Data
			if len(data) < 12 {
				return 0, nil, fmt.Errorf("codegen: %s: truncated manifest note", o.Name)
			}
			namesz, descsz := binary.LittleEndian.Uint32(data), binary.LittleEndian.Uint32(data[4:])
			at := 12 + (uint64(namesz)+3)&^3
			if at+uint64(descsz) > uint64(len(data)) {
				return 0, nil, fmt.Errorf("codegen: %s: malformed manifest note", o.Name)
			}
			return k, data[at : at+uint64(descsz)], nil
		}
	}
	return 0, nil, fmt.Errorf("codegen: no object defines the program's entry (%s)", StartSymbol)
}

// linkObjects links objs and the C inputs foreign into an executable
// whose build ID is the manifest's content address; the program's
// manifest note comes first. A hosted executable with C code (a foreign
// input, or an object without a HILANG manifest) or HILANG code C calls
// starts at the foreign-code startup object (crt.go).
func linkObjects(t *target, objs []*link.Object, manifest []byte, foreign []Foreign) ([]byte, error) {
	id := hash.Bytes(manifest)
	opt := link.Options{Entry: StartSymbol, OSABI: t.osabi, BuildID: id[:]}
	hasC := len(foreign) > 0
	for _, o := range objs {
		hasC = hasC || o.Section(".note.hilang.manifest") < 0
	}
	for _, f := range foreign {
		if link.IsArchive(f.Data) {
			a, err := link.ReadArchive(f.Name, f.Data)
			if err != nil {
				return nil, err
			}
			for _, m := range a.Members {
				if m.Machine != t.machine {
					return nil, fmt.Errorf("codegen: %s is not a %s object", m.Name, t.triple)
				}
			}
			opt.Archives = append(opt.Archives, a)
			continue
		}
		o, err := link.Read(f.Name, f.Data)
		if err != nil {
			return nil, err
		}
		if o.Machine != t.machine {
			return nil, fmt.Errorf("codegen: %s is not a %s object", f.Name, t.triple)
		}
		objs = append(objs, o)
	}
	switch {
	case t.freestanding && hasC:
		return nil, fmt.Errorf("codegen: %s images link no C code: the foreign-code startup object needs Linux", t.triple)
	case t.freestanding:
		rt, err := runtimeObject(t, objs)
		if err != nil {
			return nil, err
		}
		// The startup code comes first, so a raw image starts with it.
		objs = append([]*link.Object{rt}, objs...)
		opt.Exec, opt.Base = true, t.base
	case hasC:
		crt, err := crtObject(t)
		if err != nil {
			return nil, err
		}
		objs = append(objs, crt)
		opt.Entry = CRTStartSymbol
	}
	return link.Link(objs, opt)
}
