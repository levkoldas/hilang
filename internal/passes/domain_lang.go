package passes

import (
	"fmt"

	"hilang/internal/domains"
	"hilang/internal/domains/lang"
)

// The §14.3 language mechanisms read the module's real CORE: borrows,
// binders and their reference-capability modes, class instances,
// attributes, std::genref's generational references. simd-lower, self-opt-jit and region-transfer are
// implemented by the backend and the CORE mid-end (registry.go).
var langDomain = domainTable{
	location: "internal/domains/lang",
	subject:  "borrow, mode, instance, generational reference or attributed declaration for this pass",
	effects:  nil,
	passes: map[string]domainPass{
		"borrow-check":            {class: Check, run: checkRecord(lang.BorrowCheck)},
		"deny-cap-check":          {class: Check, run: checkRecord(lang.DenyCheck)},
		"comptime-eval":           {class: Transform, run: comptimeEval},
		"dispatch-coherence":      {class: Check, run: checkMap(lang.Coherence)},
		"platform-boundary-check": {class: Check, run: checkRecord(lang.PlatformCheck)},
		"opaque-refine":           {class: Check, run: checkRecord(lang.OpaqueCheck)},
		"component-export":        {class: Artifact, run: componentExport},
		"generational-ref":        {class: Transform, run: generationalRef},
	},
	emitters: map[string]domainEmitter{"wit": emitWIT},
}

// checkRecord runs a check that returns what it verified; nothing to
// verify declines the pass.
func checkRecord[T any](check func(*domains.View) ([]T, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		r, err := check(v)
		if err != nil || len(r) == 0 {
			return domainOutcome{}, err != nil, err
		}
		return domainOutcome{artifact: r}, true, nil
	}
}

func checkMap[T any](check func(*domains.View) (map[string]T, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		r, err := check(v)
		if err != nil || len(r) == 0 {
			return domainOutcome{}, err != nil, err
		}
		return domainOutcome{artifact: r}, true, nil
	}
}

func comptimeEval(v *domains.View) (domainOutcome, bool, error) {
	md, folded, err := lang.Comptime(v)
	if err != nil || md == nil {
		return domainOutcome{}, err != nil, err
	}
	return domainOutcome{artifact: folded, module: md}, true, nil
}

// generationalRef proves the module's generational references
// monotone; its output (the module, unchanged when no check could go)
// is re-admitted by the kernel.
func generationalRef(v *domains.View) (domainOutcome, bool, error) {
	md, reads, err := lang.GenerationalRef(v)
	if err != nil || md == nil {
		return domainOutcome{}, err != nil, err
	}
	return domainOutcome{artifact: reads, module: md}, true, nil
}

func componentExport(v *domains.View) (domainOutcome, bool, error) {
	exports, err := lang.Exports(v)
	if err != nil || len(exports) == 0 {
		return domainOutcome{}, err != nil, err
	}
	text := lang.WIT(v.Module, exports)
	back, err := lang.ParseWIT(text)
	if err != nil {
		return domainOutcome{}, true, err
	}
	if !lang.SameSignatures(exports, back) {
		return domainOutcome{}, true, fmt.Errorf("wit: the emitted interface does not read back as the exports")
	}
	return domainOutcome{artifact: map[string]any{"exports": exports, "wit": text}}, true, nil
}

// emitWIT writes the component interface of the module's @[export]
// functions, validated by reading it back.
func emitWIT(v *domains.View) ([]byte, error) {
	exports, err := lang.Exports(v)
	if err != nil {
		return nil, err
	}
	if len(exports) == 0 {
		return nil, fmt.Errorf("--emit wit needs an @[export] function")
	}
	text := lang.WIT(v.Module, exports)
	back, err := lang.ParseWIT(text)
	if err != nil {
		return nil, err
	}
	if !lang.SameSignatures(exports, back) {
		return nil, fmt.Errorf("wit: the emitted interface does not read back as the exports")
	}
	return []byte(text), nil
}
