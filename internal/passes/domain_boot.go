package passes

import (
	"fmt"

	"hilang/internal/backend"
	"hilang/internal/domains"
	"hilang/internal/domains/boot"
	"hilang/internal/domains/feature"
	"hilang/internal/domains/weakmem"
)

var bootDomain = domainTable{
	location: "internal/domains/boot",
	effects:  []string{"Boot", "Feature"},
	passes: map[string]domainPass{
		"unikernel-lower": {class: Report, run: bootReport(func(g boot.Program) (any, error) { return g.Link() })},
		"sealed-world-verify": {class: Check, run: bootRun(func(g boot.Program) (any, error) {
			d, err := g.Seal()
			return map[string]any{"drivers": d}, err
		})},
		"system-call-erase": {class: Report, run: bootReport(func(g boot.Program) (any, error) {
			erased, kept, err := g.EraseSyscalls()
			return map[string]any{"erased": erased, "residual": kept}, err
		})},
		"image-emit": {class: Artifact, run: bootRun(func(g boot.Program) (any, error) {
			img, digest, err := bootImage(g)
			return map[string]any{"bytes": len(img), "digest": digest}, err
		})},
		"bootstrap-ladder": {class: Report, run: bootReport(func(g boot.Program) (any, error) {
			if len(g.Rungs) == 0 {
				return nil, fmt.Errorf("boot: %s: no bootstrap rungs", g.Decl)
			}
			path, cost, err := g.Ladder(g.Rungs[len(g.Rungs)-1].To)
			return map[string]any{"path": path, "cost": cost}, err
		})},
		"boot-provenance": {class: Check, run: bootRun(func(g boot.Program) (any, error) { return g.Provenance() })},
		"feature-typecheck": {class: Check, run: featureRun(func(g feature.Program) (any, error) {
			n, err := g.TypeCheck()
			return map[string]any{"calls": n}, err
		})},
		"feature-variant-check": {class: Check, run: featureRun(func(g feature.Program) (any, error) {
			return map[string]any{"selected": g.Selected}, g.CheckVariant()
		})},
		"feature-specialize": {class: Report, run: featureReport(func(g feature.Program) (any, error) {
			kept, removed, err := g.Specialize()
			return map[string]any{"kept": kept, "removed": removed}, err
		})},
		"concurrent-opt-verify": {class: Report, run: litmusReport(litmusOptimized)},
		"weak-mem-refine":       {class: Check, run: litmusRun(litmusRefine)},
		"stateless-model-check": {class: Check, run: litmusRun(litmusModelCheck)},
	},
	emitters: map[string]domainEmitter{"unikernel": emitUnikernel},
}

// perDecl runs fn on every model and records {decl, result}.
func perDecl[T any](xs []T, decl func(T) string, fn func(T) (any, error)) (domainOutcome, bool, error) {
	record := make([]any, 0, len(xs))
	for _, x := range xs {
		r, err := fn(x)
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": decl(x), "result": r})
	}
	return domainOutcome{artifact: record}, len(xs) > 0, nil
}

// reported records a run's artifact in the manifest.
func reported(run domainRun) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := run(v)
		if ok && err == nil {
			out.fields = map[string]any{"results": out.artifact}
		}
		return out, ok, err
	}
}

func bootPrograms(v *domains.View) ([]boot.Program, error) {
	entry := backend.EntryOf(*v.Data)
	if entry == nil {
		return nil, nil
	}
	return boot.Extract(v, entry.Name)
}

func bootRun(fn func(boot.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := bootPrograms(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		return perDecl(gs, func(g boot.Program) string { return g.Decl }, fn)
	}
}

func bootReport(fn func(boot.Program) (any, error)) domainRun { return reported(bootRun(fn)) }

// bootImage links the sealed image and validates it by parsing it back.
func bootImage(g boot.Program) ([]byte, string, error) {
	img, digest, err := g.Image()
	if err != nil {
		return nil, "", err
	}
	if _, err := boot.ParseImage(img); err != nil {
		return nil, "", err
	}
	return img, digest, nil
}

func emitUnikernel(v *domains.View) ([]byte, error) {
	gs, err := bootPrograms(v)
	if err != nil {
		return nil, err
	}
	if err := single("unikernel", "image description", len(gs)); err != nil {
		return nil, err
	}
	img, _, err := bootImage(gs[0])
	return img, err
}

func featureRun(fn func(feature.Program) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := feature.Extract(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		return perDecl(gs, func(g feature.Program) string { return g.Decl }, fn)
	}
}

func featureReport(fn func(feature.Program) (any, error)) domainRun {
	return reported(featureRun(fn))
}

// litmusRun runs fn on every `@[litmus]` test with its compiled threads.
func litmusRun(fn func(weakmem.Program, [][]weakmem.Instr) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		gs, err := weakmem.Extract(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		return perDecl(gs, func(g weakmem.Program) string { return g.Decl }, func(g weakmem.Program) (any, error) {
			machine, err := litmusMachine(*v.Data, g)
			if err != nil {
				return nil, err
			}
			return fn(g, machine)
		})
	}
}

func litmusReport(fn func(weakmem.Program, [][]weakmem.Instr) (any, error)) domainRun {
	return reported(litmusRun(fn))
}

// litmusOptimized records the compiled threads: the atomics keep their
// program order through the backend's optimizations, each store followed
// by its fence.
func litmusOptimized(g weakmem.Program, machine [][]weakmem.Instr) (any, error) {
	out := make([]any, len(machine))
	for t, code := range machine {
		var ops []string
		for _, in := range code {
			switch in.Op {
			case "st":
				ops = append(ops, fmt.Sprintf("st %s %d", in.Loc, in.Val))
			case "ld":
				ops = append(ops, fmt.Sprintf("ld %s %s", in.Reg, in.Loc))
			default:
				ops = append(ops, in.Op)
			}
		}
		out[t] = map[string]any{"thread": g.Fns[t], "code": ops}
	}
	return out, nil
}

func litmusRefine(g weakmem.Program, machine [][]weakmem.Instr) (any, error) {
	outs, err := g.Refines(machine)
	return map[string]any{"outcomes": outs}, err
}

// litmusModelCheck explores the compiled threads under x86-TSO with sleep
// sets and rejects a reachable forbidden outcome.
func litmusModelCheck(g weakmem.Program, machine [][]weakmem.Instr) (any, error) {
	m := weakmem.Program{Decl: g.Decl, Model: "tso", Threads: machine, Names: g.Names}
	execs, states, outs, err := m.ModelCheck()
	if err != nil {
		return nil, err
	}
	if err := g.CheckForbidden(outs); err != nil {
		return nil, err
	}
	return map[string]any{"executions": execs, "states": states, "outcomes": outs}, nil
}
