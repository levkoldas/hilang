package compiler

import (
	"fmt"

	"hilang/internal/backend"
	"hilang/internal/cbor"
	"hilang/internal/codegen"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
	"hilang/internal/passes"
)

// size is the code size the artifact's grades report.
func (n nativeCode) size() int {
	if n.object != nil {
		return len(n.object.Text)
	}
	return 0
}

// emitArtifact writes the artifact cfg asks for from the backend's output
// and the manifest fields. On failure it returns the diagnostic code.
func emitArtifact(ctx *pass.Context, cfg config, m ir.Module, native nativeCode, fields map[string]any, loc *locator) ([]byte, string, error) {
	if passes.IsDomainEmit(cfg.emit) {
		out, err := emitDomain(ctx, cfg.emit, m)
		return out, "E.DOMAIN", err
	}
	if cfg.emit == "check" {
		return cbor.EncodeMaps(fields), "", nil
	}
	manifest := cbor.EncodeMaps(fields)
	if native.mir != nil {
		return emitLLVM(cfg, native.mir, manifest)
	}
	unit := codegen.Unit{Triple: cfg.target, Object: native.object, Manifest: manifest, Debug: debugInfo(loc, native.object), CPU: cfg.cpu}
	var out []byte
	var err error
	switch {
	case cfg.image != "":
		if out, err = codegen.Executable(unit); err == nil {
			out, err = codegen.Image(out, cfg.image)
		}
		return out, "E.IMAGE", err
	case cfg.emit == "elf" && cfg.separate:
		if out, err = codegen.Object(unit); err == nil {
			out, err = linkSeparate(cfg, loc, out)
		}
	case cfg.emit == "elf":
		out, err = codegen.Executable(unit)
	case cfg.emit == "obj":
		out, err = codegen.Object(unit)
	case cfg.emit == "asm":
		out, err = codegen.Assembly(unit)
	default:
		err = fmt.Errorf("unsupported emit mode %q", cfg.emit)
	}
	return out, "E.CODEGEN", err
}

// debugInfo locates the object's code in the sources the locator knows:
// every span the backend recorded becomes a file, line and column. Files
// are named by their location-independent debug names (the compiled
// file's base name, an import's path under its module-path directory)
// relative to the compilation directory ".", so the artifact is the same
// wherever the sources are built (A11); a debugger resolves the names
// against the directories it is given.
func debugInfo(loc *locator, obj *backend.Object) *codegen.Debug {
	if obj == nil || len(obj.Debug) == 0 {
		return nil
	}
	d := &codegen.Debug{Producer: "hic " + Version, CompDir: "."}
	files := map[string]int{}
	fileOf := func(path string) int {
		if i, ok := files[path]; ok {
			return i
		}
		files[path] = len(d.Files)
		d.Files = append(d.Files, path)
		return files[path]
	}
	fileOf(loc.primaryDebug)
	for _, s := range obj.Spans {
		file, line, col, ok := loc.debugPosition(s)
		if !ok {
			d.Positions = append(d.Positions, codegen.Position{})
			continue
		}
		d.Positions = append(d.Positions, codegen.Position{File: fileOf(file), Line: uint32(line), Col: uint32(col)})
	}
	return d
}

// emitLLVM writes the LLVM IR of the backend's optimized MIR (--emit=llvm)
// or, with --backend=llvm, compiles it with llc (and links it with ld.lld).
func emitLLVM(cfg config, mir *backend.Module, manifest []byte) ([]byte, string, error) {
	ir, err := codegen.LLVM(mir, cfg.target, manifest)
	if err != nil {
		return nil, "E.CODEGEN", err
	}
	switch {
	case cfg.emit == "llvm":
		return ir, "", nil
	case cfg.image != "":
		return nil, "E.IMAGE", fmt.Errorf("firmware images come from the custom backend (--backend=custom)")
	case cfg.emit == "elf" || cfg.emit == "obj":
		out, err := codegen.LLVMBuildWithID(ir, cfg.target, cfg.emit, hash.Bytes(manifest))
		return out, "E.CODEGEN", err
	}
	return nil, "E.CODEGEN", fmt.Errorf("--backend=llvm does not emit %s", cfg.emit)
}
