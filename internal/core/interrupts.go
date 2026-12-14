package core

import (
	"slices"
	"strconv"
	"strings"

	"hilang/internal/syntax"
)

// Interrupt handlers (IMPLEMENTABLE-SPEC §5.5). The hardware performs the
// built-in effect interrupt<n> — the operation `fire` of vector n —
// asynchronously, between any two instructions; a declaration
//
//	handler tick (sbi : cap<SBI>) : interrupt<5> where
//	  op fire => body
//
// handles it for the whole program: the code generator puts a stub that
// saves the interrupted registers, calls the handler and returns from
// the interrupt into vector n of the target's table. So no program row
// ever carries interrupt<n>: the declaration discharges it.
//
// The handler elaborates to a function declaration with the attribute
// interrupt(n), whose body is the clause's: it takes no arguments (`fire`
// has none, and returning from the clause is the only way back to the
// interrupted code, so there is no continuation to name) and returns ().
// Its parameters are capabilities only, granted by the platform like the
// entry's (no ambient authority: everything else receives its
// capabilities as arguments); they have no runtime value, so the handler
// is a function of no arguments.
//
// The body runs while the interrupted code is suspended at an arbitrary
// point, so it may only perform effects that are safe there: the
// capability-gated platform calls (row label sbi). Allocation (the arena
// is the interrupted code's), standard I/O (its buffers are the
// interrupted code's), exceptions (nothing outside the handler can catch
// them) and every other effect are rejected.
const (
	interruptEffect = "interrupt"
	interruptOp     = "fire"
	interruptAttr   = "interrupt"
)

// interruptRow are the effect labels an interrupt handler's body may
// perform.
var interruptRow = []string{"sbi"}

// InterruptVector reports the vector of an interrupt handler's function
// declaration (its interrupt(n) attribute).
func InterruptVector(d *Decl) (int, bool) {
	for _, a := range d.Attributes {
		if arg, ok := strings.CutPrefix(a, interruptAttr+"("); ok {
			if n, err := strconv.Atoi(strings.TrimSuffix(arg, ")")); err == nil {
				return n, true
			}
		}
	}
	return 0, false
}

// isInterruptHandler reports whether sd declares an interrupt handler.
func isInterruptHandler(sd *syntax.Decl) bool {
	return sd.Kind == syntax.DeclHandler && sd.Path == interruptEffect
}

// elabInterruptHandler elaborates `handler h caps : interrupt<n>` into d,
// whose parameters (params, bound in k) declBinders elaborated.
func (e *elaborator) elabInterruptHandler(d *Decl, sd *syntax.Decl, k *kenv) error {
	if len(sd.TypeArgs) != 1 || sd.TypeArgs[0].Kind != syntax.TypeName {
		return typeError(sd.Span, "handler %s: interrupt takes one vector number: interrupt<n>", sd.Name)
	}
	n, err := strconv.ParseUint(sd.TypeArgs[0].Name, 10, 16)
	if err != nil {
		return typeError(sd.TypeArgs[0].Span, "handler %s: interrupt vector %s is not a natural number", sd.Name, sd.TypeArgs[0].Name)
	}
	if len(sd.Modifiers) > 0 {
		return typeError(sd.Span, "handler %s: an interrupt handler returns to the interrupted code exactly once; it cannot be %s", sd.Name, sd.Modifiers[0])
	}
	for _, p := range d.Params {
		if p.Type == nil || p.Type.Kind != KCap {
			return typeError(sd.Span, "handler %s: parameter %s is not a capability; an interrupt handler receives only the capabilities the platform grants", sd.Name, p.Name)
		}
	}
	if len(sd.Clauses) != 1 || sd.Clauses[0].Name != interruptOp || len(sd.Clauses[0].Patterns) != 0 || sd.Clauses[0].Body == nil {
		return typeError(sd.Span, "handler %s: an interrupt handler has exactly one clause, `op %s => …`", sd.Name, interruptOp)
	}
	e.rowExpect = Row{Labels: slices.Clone(interruptRow), Closed: true}
	body, err := e.checkExpr(k, sd.Clauses[0].Body, unitType())
	if err != nil {
		return err
	}
	if body.Effect.Tail != "" {
		return typeError(sd.Clauses[0].Span, "handler %s: the handler's effects must be known", sd.Name)
	}
	for _, l := range body.Effect.Labels {
		if !slices.Contains(interruptRow, effectLabelName(l)) {
			return typeError(sd.Clauses[0].Span, "handler %s: an interrupt handler cannot perform %s (it may perform only %s)", sd.Name, l, strings.Join(interruptRow, ", "))
		}
	}
	d.Kind = "fn"
	d.Result = unitType()
	d.Effect = body.Effect
	d.Body = body
	d.Attributes = append(d.Attributes, interruptAttr+"("+strconv.FormatUint(n, 10)+")")
	return nil
}
