package core

import (
	"fmt"
	"slices"
)

// PassInput holds the immutable CORE input to a sequence of passes.
// It reuses wire normalization and name lookup, not check or rewrite results.
type PassInput struct {
	module     *ModuleData
	normalized *ModuleData
	checks     declCheckInput
}

// NewPassInput prepares to run passes on a read-only module.
func NewPassInput(module *ModuleData) PassInput { return PassInput{module: module} }

// Module returns the original read-only module, before any pass.
func (p *PassInput) Module() *ModuleData { return p.module }

// Run runs the CORE implementation of the selected registry pass.
// The artifact summarizes what the pass established or rewrote. The
// boolean reports whether the result may have a different wire encoding.
//
//   - Frontend checks (coverage, flow, termination, linear, capabilities,
//     sessions, laws, repr, effects, core-check, seal) re-run on the module
//     and fail when it no longer satisfies them; they never rewrite it.
//   - The remaining frontend names ran before CORE existed (lex … grades);
//     their artifact records the facts the module carries from them.
//   - Mid-end passes (MidendPasses) rewrite the module.
func (p *PassInput) Run(name string) (ModuleData, any, bool, error) {
	md := *p.module
	if !IsPass(name) {
		return md, nil, false, nil
	}
	if isMidendPass(name) {
		var rep MidendReport
		out := midendPass(name, md, &rep)
		// Mid-end passes only edit bodies and parameter lists, or append
		// declarations. They leave the input's shared nodes untouched.
		changed := len(out.Decls) != len(md.Decls)
		if !changed {
			for i := range md.Decls {
				a, b := &md.Decls[i], &out.Decls[i]
				if a.Body != b.Body || !slices.Equal(a.Params, b.Params) {
					changed = true
					break
				}
			}
		}
		return out, midendArtifact(name, rep), changed, nil
	}
	switch name {
	case "lex", "parse", "layout", "expand", "names", "elaborate", "unify", "refine", "grades":
		return md, map[string]any{
			"source":       md.Source,
			"decls":        uint64(len(md.Decls)),
			"obligations":  uint64(len(md.Obligations)),
			"certificates": uint64(len(md.Certificates)),
		}, false, nil
	case "core-check", "seal":
		if p.normalized == nil {
			decoded, err := normalizeModule(&md)
			if err != nil {
				return md, nil, false, err
			}
			p.normalized = &decoded
		}
		if name == "seal" {
			return md, map[string]any{"interface": p.normalized.InterfaceSeal()}, false, nil
		}
		if err := checkModule(*p.normalized); err != nil {
			return md, nil, false, err
		}
		return md, map[string]any{"decls": uint64(len(md.Decls))}, false, nil
	case "laws":
		laws, err := Laws(md)
		if err != nil {
			return md, nil, false, err
		}
		return md, map[string]any{"laws": uint64(len(laws))}, false, nil
	case "repr":
		hints := uint64(0)
		for i := range md.Decls {
			h, err := ReprOf(&md.Decls[i])
			if err != nil {
				return md, nil, false, err
			}
			if h != nil {
				hints++
			}
		}
		return md, map[string]any{"hints": hints}, false, nil
	case "coverage", "flow", "termination", "linear", "capabilities", "sessions", "effects":
		if p.checks.env == nil {
			p.checks = prepareDeclChecks(md)
		}
		artifact, err := p.checks.run(name, md)
		return md, artifact, false, err
	}
	return md, nil, false, fmt.Errorf("core: pass %s has no implementation", name)
}

// frontendPasses are the frontend pass names RunPass implements.
var frontendPasses = []string{
	"lex", "parse", "layout", "expand", "names", "elaborate", "unify", "refine", "grades",
	"core-check", "seal", "laws", "repr",
	"coverage", "flow", "termination", "linear", "capabilities", "sessions", "effects",
}

// IsPass reports whether RunPass implements the registry pass name.
func IsPass(name string) bool {
	if isMidendPass(name) {
		return true
	}
	for _, n := range frontendPasses {
		if n == name {
			return true
		}
	}
	return false
}

// declCheckInput holds the same lookup tables for Run and Validate; each
// invocation still traverses the declarations and recomputes the check.
type declCheckInput struct {
	env                 *kenv
	functions, handlers map[string]*Decl
}

func prepareDeclChecks(md ModuleData) declCheckInput {
	c := declCheckInput{env: moduleEnv(md), functions: map[string]*Decl{}, handlers: map[string]*Decl{}}
	for i := range md.Decls {
		d := &md.Decls[i]
		switch d.Kind {
		case "fn", "research":
			c.functions[d.Name] = d
		case "handler":
			c.handlers[d.Name] = d
		}
	}
	return c
}

func (c *declCheckInput) run(name string, md ModuleData) (map[string]any, error) {
	checked, findings := uint64(0), uint64(0)
	for i := range md.Decls {
		d := &md.Decls[i]
		var err error
		switch name {
		case "coverage":
			if d.Body == nil {
				continue
			}
			var diags []Diagnostic
			diags, err = checkCoverage(c.env, d)
			findings += uint64(len(diags))
		case "flow":
			if d.Body == nil {
				continue
			}
			err = checkFlow(d)
		case "effects":
			if d.Body == nil || (d.Kind != "fn" && d.Kind != "research") {
				continue
			}
			k := *c.env
			if len(d.Params) != 0 {
				k.bindings = make([]kBinding, len(d.Params))
				for i, b := range d.Params {
					k.bindings[i] = kBinding{Name: b.Name, Type: b.Type, Mult: b.Mult}
				}
			}
			var row Row
			row, err = effectOf(&k, d.Body, c.handlers)
			if err == nil && !rowIncludes(d.Effect, row) {
				err = fmt.Errorf("body performs %s outside its row %s", row, d.Effect)
			}
			findings += uint64(len(row.Labels))
		case "termination":
			var res *terminationResult
			res, err = checkTermination(c.env, d, c.functions, md.Source)
			if res != nil {
				findings++
			}
		case "linear":
			err = checkLinearity(c.env, d)
		case "capabilities":
			err = checkCapabilities(d, c.functions)
		case "sessions":
			if err = checkSessionProtocol(d); err == nil {
				err = checkSessionUse(d, c.env.protocols)
			}
		}
		if err != nil {
			return nil, fmt.Errorf("core: %s: %w", d.Name, err)
		}
		checked++
	}
	return map[string]any{"decls": checked, "findings": findings}, nil
}

// midendArtifact is the rewrite count of mid-end pass name.
func midendArtifact(name string, rep MidendReport) map[string]any {
	var n int
	switch name {
	case "proof-rewrite":
		n = rep.LawsApplied + rep.ValuesReused + rep.CastsErased
	case "bce":
		n = rep.BoundsChecksEliminated
	case "contract-specialize":
		n = rep.Specialized
	case "pre-minversion":
		n = rep.Versioned
	case "smt-peephole":
		n = rep.BranchesDecided + rep.ArithChecksEliminated
	case "effect-fuse":
		n = rep.StateOpsFused
	case "atom-linearize":
		n = rep.FencesElided
	case "inplace-update":
		n = rep.InPlaceUpdates
	case "lifetime-place":
		n = rep.ArraysReleased
	case "cap-strip":
		n = rep.CapsStripped
	}
	return map[string]any{"rewrites": uint64(n)}
}
