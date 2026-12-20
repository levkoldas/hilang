package core

import (
	"fmt"

	"hilang/internal/ir"
	"hilang/internal/syntax"
)

// Memory-mapped I/O (choices.md C20). A device's registers are the bytes
// [base, base + len) of the physical address space, and the authority to
// touch them is the capability cap<MMIO(base, len), Rights, Role>, which
// only the platform grants (a parameter of the program's entry or an
// interrupt handler) and code passes on or attenuates explicitly:
//
//	mmio_read8/16/32/64 c a      the 1, 2, 4 or 8 bytes at address a,
//	                             zero-extended                      ! {mmio}
//	mmio_write8/16/32/64 c a v   stores the low 8, 16, 32 or 64 bits
//	                             of v at address a                  ! {mmio}
//	mmio_barrier c               orders every device access before it
//	                             before every one after it          ! {mmio}
//
// The capability argument c must be a capability variable live at the
// access (not revoked, revised, consumed or handed on as a unique value)
// for the resource MMIO, granting R for a read, W for a write and either
// for a barrier (checkCapabilities). The access must lie inside the
// capability's range and be naturally aligned: base ≤ a, a + w ≤ base +
// len and a mod w = 0 are verification conditions the kernel proves
// (vcgen). A capability is taken at multiplicity 1 like an array, so an
// unrestricted (ref, val, box) capability authorizes any number of
// accesses and a unique one exactly one. Every access is a volatile,
// single-width machine load or store the optimizer never removes,
// duplicates, merges or reorders with another access or barrier.

// MMIOResource is the resource name of a memory-mapped I/O capability.
const MMIOResource = "MMIO"

// mmioLabel is the effect of a device access.
const mmioLabel = "mmio"

// MMIOAccess describes one MMIO builtin: the access width in bytes (0 for
// the barrier) and whether it stores.
type MMIOAccess struct {
	Width   int
	Write   bool
	Barrier bool
}

// Arity is the builtin's runtime argument count, the capability included.
func (a MMIOAccess) Arity() int {
	switch {
	case a.Barrier:
		return 1
	case a.Write:
		return 3
	}
	return 2
}

// MMIOBuiltin reports the access builtin name performs.
func MMIOBuiltin(name string) (MMIOAccess, bool) {
	switch name {
	case "mmio_read8":
		return MMIOAccess{Width: 1}, true
	case "mmio_read16":
		return MMIOAccess{Width: 2}, true
	case "mmio_read32":
		return MMIOAccess{Width: 4}, true
	case "mmio_read64":
		return MMIOAccess{Width: 8}, true
	case "mmio_write8":
		return MMIOAccess{Width: 1, Write: true}, true
	case "mmio_write16":
		return MMIOAccess{Width: 2, Write: true}, true
	case "mmio_write32":
		return MMIOAccess{Width: 4, Write: true}, true
	case "mmio_write64":
		return MMIOAccess{Width: 8, Write: true}, true
	case "mmio_barrier":
		return MMIOAccess{Barrier: true}, true
	}
	return MMIOAccess{}, false
}

// mmioType is the type of an MMIO builtin: the capability's type is an
// implicit parameter, so any cap<MMIO(…)> argument fits it, and the
// capability itself is taken at multiplicity 1.
func mmioType(a MMIOAccess) *Term {
	i := con("Int")
	params := []*Term{{Kind: KVar, Name: "T"}}
	result := unitType()
	switch {
	case a.Write:
		params = append(params, i, i)
	case !a.Barrier:
		params = append(params, i)
		result = i
	}
	t := builtinPi(params, result, Row{Labels: []string{mmioLabel}})
	t.Binds[0].Mult = ir.Linear
	return elementPoly(t)
}

// isMMIOBuiltin reports whether t applies an MMIO builtin (not a
// declaration or local of the same name).
func isMMIOBuiltin(t *Term, k *kenv) (MMIOAccess, bool) {
	if t.Kind != KApp || len(t.Args) == 0 || t.Args[0].Kind != KVar {
		return MMIOAccess{}, false
	}
	name := t.Args[0].Name
	a, ok := MMIOBuiltin(name)
	if !ok || k.defs.At(name) != nil {
		return MMIOAccess{}, false
	}
	if _, local := k.lookup(name); local {
		return MMIOAccess{}, false
	}
	return a, true
}

// mmioCapArg is the capability argument of a full application of an MMIO
// builtin in elaborated CORE (after its implicit capability type).
func mmioCapArg(t *Term, a MMIOAccess) (*Term, error) {
	if len(t.Args) != a.Arity()+2 {
		return nil, typeError(t.Span, "%s takes a capability and %d more arguments and must be applied to all of them", t.Args[0].Name, a.Arity()-1)
	}
	return t.Args[2], nil
}

// checkMMIOAccess checks that an MMIO builtin application runs under a
// live MMIO capability with the rights it needs.
func checkMMIOAccess(t *Term, a MMIOAccess, live map[string]*Term) error {
	name := t.Args[0].Name
	c, err := mmioCapArg(t, a)
	if err != nil {
		return err
	}
	if c.Kind != KVar {
		return typeError(c.Span, "%s: the capability argument must be a capability variable", name)
	}
	ty := live[c.Name]
	if err := mmioCapMismatch(name, c, ty); err != nil {
		return err
	}
	var need syntax.Rights
	switch {
	case a.Barrier:
		if capRights(ty)&(syntax.RightRead|syntax.RightWrite) == 0 {
			return typeError(c.Span, "%s: %s grants neither R nor W", name, capString(ty))
		}
		return nil
	case a.Write:
		need = syntax.RightWrite
	default:
		need = syntax.RightRead
	}
	if missing := need &^ capRights(ty); missing != 0 {
		return typeError(c.Span, "%s: %s lacks the right %s", name, capString(ty), missing)
	}
	return nil
}

// mmioCapMismatch diagnoses a capability argument c of MMIO builtin name
// whose type (nil: none) is not a cap<MMIO(base, len)>. Refinement VCs
// are stated before the capability check runs, so both report the same
// cause.
func mmioCapMismatch(name string, c, ty *Term) error {
	switch {
	case ty == nil || ty.Kind != KCap:
		return typeError(c.Span, "%s: %s is not a live capability (it is not one, or it was revoked, revised, consumed or handed on)", name, c.Name)
	case ty.Name != MMIOResource || len(ty.Args) != 2:
		return typeError(c.Span, "%s needs a cap<%s(base, len)>, not %s", name, MMIOResource, capString(ty))
	}
	return nil
}

// mmioVCs states the range and alignment conditions of an MMIO access:
// with the capability cap<MMIO(base, len), …> of argument capTerm and the
// address addr, base ≤ addr, addr + w ≤ base + len and addr mod w = 0.
func (g *vcgen) mmioVCs(at *lctx, name string, a MMIOAccess, capTerm *Term, addr *LinExpr, span ir.Span) {
	ty := typeBase(unwrapComputation(g.typeOf(at, capTerm)))
	if err := mmioCapMismatch(name, capTerm, ty); err != nil {
		g.emit(at, "precondition", nil, span, err)
		return
	}
	base, size := g.eval(at, ty.Args[0]), g.eval(at, ty.Args[1])
	at = at.with(base.facts...).with(size.facts...).withInts(base.ints...).withInts(size.ints...)
	end, limit := linPlus(addr, linConstant(int64(a.Width)), 1), linPlus(base.lin, size.lin, 1)
	if base.lin == nil || size.lin == nil || end == nil || limit == nil {
		g.emit(at, "precondition", nil, span, fmt.Errorf("the range of an MMIO access overflows"))
		return
	}
	g.emit(at, "precondition", conj(atomF(cloneLin(addr), CompGe, cloneLin(base.lin)), atomF(end, CompLe, limit)), span, nil)
	if a.Width == 1 {
		return
	}
	w := linConstant(int64(a.Width))
	r, err := divValue(addr, w, true)
	if err != nil {
		g.emit(at, "precondition", nil, span, fmt.Errorf("the alignment of an MMIO access: %w", err))
		return
	}
	in := at
	if name, ok := singleAtom(r); ok {
		in = in.withInts(name)
	}
	if fs, err := remFacts(addr, w, r); err == nil {
		in = in.with(fs...)
	}
	g.emit(in, "precondition", atomF(cloneLin(r), CompEq, linConstant(0)), span, nil)
}
