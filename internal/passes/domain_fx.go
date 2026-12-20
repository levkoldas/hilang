package passes

import (
	"fmt"
	"maps"
	"slices"

	"hilang/internal/backend"
	"hilang/internal/domains"
	"hilang/internal/domains/fx"
)

var fxDomain = domainTable{
	location: "internal/domains/fx",
	subject:  "handler declaration",
	passes: map[string]domainPass{
		"cont-type-check":       {class: Check, run: fxRun(fxContTypes)},
		"resume-linearity":      {class: Report, run: fxReport(fxLinearity)},
		"multishot-grade-check": {class: Check, run: fxRun(fxMultiShot)},
		"stack-switch-verify":   {class: Report, run: fxReport(fxStackSwitch)},
		"handler-repr-select":   {class: Report, run: fxReport(fxRepr)},
		"wasmfx-runtime-select": {class: Report, run: fxReport(fxRuntime)},
		"asmfx-explore":         {class: Report, run: fxReport(fxExplore)},
		"wasmfx-lower":          {class: Artifact, run: fxRun(fxWasm)},
	},
	emitters: map[string]domainEmitter{"wasmfx": emitWasmFX},
}

// fxProgram is the module's handler program, if it declares handlers.
func fxProgram(v *domains.View) (fx.Program, bool, error) {
	ps, err := fx.Extract(v)
	if err != nil || len(ps) == 0 {
		return fx.Program{}, err != nil, err
	}
	return ps[0], true, nil
}

func fxRun(fn func(fx.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		p, ok, err := fxProgram(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		r, err := fn(p)
		return domainOutcome{artifact: r}, true, err
	}
}

func fxReport(fn func(fx.Program) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		p, ok, err := fxProgram(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		r, err := fn(p)
		return domainOutcome{artifact: r, fields: r}, true, err
	}
}

// fxLower lowers the handlers from the module's roots: its entry, or a
// library's exported functions (backend.EffectRoot).
func fxLower(p fx.Program) (fx.Lowering, error) {
	root, ok := backend.EffectRoot(*p.Data)
	if !ok {
		return fx.Lowering{}, fmt.Errorf("fx: %s has no entry to resolve its handlers from", p.Module)
	}
	return p.Lower(root)
}

func fxContTypes(p fx.Program) (any, error) {
	l, err := fxLower(p)
	if err != nil {
		return nil, err
	}
	return map[string]any{"continuations": l.Conts, "handles": l.Stats.Handlers, "specialized": l.Stats.Specialized}, nil
}

// fxLinearity records the resumptions of every one-shot clause. The
// kernel admits no handler that resumes a one-shot continuation twice on
// a path (choices.md C17), so the replay cannot fail on an admitted module.
func fxLinearity(p fx.Program) (map[string]any, error) {
	n, err := p.CheckLinearity()
	return map[string]any{"resumes": n}, err
}

func fxMultiShot(p fx.Program) (any, error) {
	n, err := p.CheckMultiShot()
	return map[string]any{"performs_checked": n}, err
}

// fxStackSwitch records how the lowering replaces stack switching: no
// handle or resume is left, and every continuation constructor has its
// arm in the continuation dispatcher, so every yield reaches its
// handler's prompt (fx.Lowering.CheckClosed).
func fxStackSwitch(p fx.Program) (map[string]any, error) {
	l, err := fxLower(p)
	if err != nil {
		return nil, err
	}
	if err := l.CheckClosed(); err != nil {
		return nil, err
	}
	return map[string]any{"continuations": len(l.Conts), "handles": l.Stats.Handlers, "specialized": l.Stats.Specialized}, nil
}

func fxRepr(p fx.Program) (map[string]any, error) {
	out := map[string]any{}
	for _, r := range p.SelectRepr() {
		out[r.Handler+"/"+r.Op] = map[string]any{"repr": r.Repr, "reason": r.Reason}
	}
	return out, nil
}

func fxRuntime(p fx.Program) (map[string]any, error) {
	return map[string]any{"wasmfx_instructions": p.SelectRuntime(), "tags": p.Yielding()}, nil
}

func fxExplore(p fx.Program) (map[string]any, error) {
	costs := p.Explore()
	out := map[string]any{}
	for _, k := range slices.Sorted(maps.Keys(costs)) {
		out[k] = costs[k]
	}
	return out, nil
}

func fxWasm(p fx.Program) (any, error) {
	w, err := p.Wasm()
	return map[string]any{"wat": w, "tags": p.Yielding()}, err
}

func emitWasmFX(v *domains.View) ([]byte, error) {
	p, ok, err := fxProgram(v)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("--emit wasmfx needs a handler declaration")
	}
	w, err := p.Wasm()
	return []byte(w), err
}
