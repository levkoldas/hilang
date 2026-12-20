package backend

import "hilang/internal/core"

// Separate compilation. The compiler marks the CORE declarations of a
// module compiled on its own:
//
//   - "export" on a library module's functions other objects may call: the
//     library has no entry, and each exported function is compiled under
//     the name importers know it by, Module::name (exportName), as a
//     global symbol of the object;
//   - "extern" on the functions an importing module calls in another
//     object: they are not compiled, and a call to one is a relocation
//     against its name.
//
// Both sides apply the same rule to the same declaration (the importer's
// copy of an imported declaration is the library's, renamed), so they
// agree on which functions cross objects and on their names. Every other
// function a module reaches, including generic and higher-order ones, is
// compiled into the module's own object as a local symbol.
const (
	ModifierExport = core.ModifierExport
	ModifierExtern = core.ModifierExtern
)

// separateDecls are md's exported and external functions.
func separateDecls(md core.ModuleData) (exports, externs map[string]bool) {
	for i := range md.Decls {
		d := &md.Decls[i]
		for _, mod := range d.Modifiers {
			switch mod {
			case ModifierExport:
				if exports == nil {
					exports = map[string]bool{}
				}
				exports[d.Name] = true
			case ModifierExtern:
				if externs == nil {
					externs = map[string]bool{}
				}
				externs[d.Name] = true
			}
		}
	}
	return exports, externs
}

// EffectRoot is the entry core.LowerEffects lowers md's effects from: ""
// for a separately compiled library, whose exported functions are the
// roots, else the program's entry; false when md has neither.
func EffectRoot(md core.ModuleData) (string, bool) {
	if exports, _ := separateDecls(md); len(exports) > 0 {
		return "", true
	}
	if entry := EntryOf(md); entry != nil {
		return entry.Name, true
	}
	return "", false
}

// exportName is the symbol of the exported function name of module.
func exportName(module, name string) string { return module + "::" + name }

// externCall is the call into another object mi makes, if any: the
// relocated field of an x86 call or jump is its last four bytes, an
// AArch64 or RISC-V call relocation sits on the instruction itself.
func externCall(target Target, fm FuncMap, mi *machineInst) (ExternCall, bool) {
	at := mi.at
	if target == X86_64 || target == "" {
		at = mi.at + mi.size - 4
	}
	c, ok := fm.Calls[at]
	return c, ok
}
