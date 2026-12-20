package lambda

import (
	"fmt"
	"slices"

	"hilang/internal/backend"
	"hilang/internal/core"
)

// Handlers lists the module's handler declarations.
func Handlers(md *core.ModuleData) []string {
	var out []string
	for i := range md.Decls {
		if md.Decls[i].Kind == "handler" && !foreign(md.Decls[i].Name) {
			out = append(out, md.Decls[i].Name)
		}
	}
	return out
}

// EffectLowering is the certified effect lowering of a module.
type EffectLowering struct {
	// Entry is the root lowered from: the entry, or "" for a library
	// lowered from its exported functions.
	Entry string
	Stats core.EffectStats
	// Native are the operations left for the platform's default handler
	// (the native effects' system calls).
	Native []string
}

// LowerEffects runs the compiler's effect lowering from the module's
// roots (core.LowerEffects: the exported functions of a separately
// compiled library, else the entry) and certifies its result: no handle and no
// resume remains, and every perform left is an operation of a native
// effect, which the platform's default handler performs; every other
// operation was resolved to its clause at compile time. The statistics
// tell how many continuation constructors the non-tail-resumptive clauses
// needed — the only places a continuation is reified.
func LowerEffects(md *core.ModuleData) (EffectLowering, error) {
	root, ok := backend.EffectRoot(*md)
	if !ok {
		return EffectLowering{}, fmt.Errorf("lambda: the module has no entry to lower effects from")
	}
	out, stats, err := core.LowerEffects(*md, root)
	if err != nil {
		return EffectLowering{}, err
	}
	native := map[string]bool{}
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Kind == "effect" && d.HasAttr("native") {
			native[d.Name] = true
		}
	}
	res := EffectLowering{Entry: root, Stats: stats}
	var bad error
	var walk func(d *core.Decl, t *core.Term)
	walk = func(d *core.Decl, t *core.Term) {
		if t == nil || bad != nil {
			return
		}
		switch t.Kind {
		case core.KHandle, core.KResume:
			bad = fmt.Errorf("lambda: %s still has a %v after effect lowering", d.Name, t.Kind)
			return
		case core.KPerform:
			eff := core.OperationEffect(t.Name)
			// The built-in exception (exn<E>, `throw` of no declared
			// effect) is native: uncaught, it exits with its value.
			builtinThrow := eff == "" && t.Name == "throw"
			if !builtinThrow && !native[eff] && !nativeQualified(native, eff) {
				bad = fmt.Errorf("lambda: %s still performs %s after effect lowering", d.Name, t.Name)
				return
			}
			if !slices.Contains(res.Native, t.Name) {
				res.Native = append(res.Native, t.Name)
			}
		}
		for _, a := range t.Args {
			walk(d, a)
		}
		for _, k := range t.Cases {
			walk(d, k.Body)
		}
	}
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Kind != "handler" {
			walk(d, d.Body)
		}
	}
	if bad != nil {
		return EffectLowering{}, bad
	}
	slices.Sort(res.Native)
	return res, nil
}

// nativeQualified matches an effect named by its last path component.
func nativeQualified(native map[string]bool, eff string) bool {
	for n := range native {
		if n == eff || len(n) > len(eff) && n[len(n)-len(eff)-2:] == "::"+eff {
			return true
		}
	}
	return false
}
