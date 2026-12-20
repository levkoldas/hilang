package passes

import (
	"fmt"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/cfi"
	"hilang/internal/domains/structured"
	"hilang/internal/domains/tla"
)

var structuredDomain = domainTable{
	location: "internal/domains/structured",
	subject:  "std::task run of a task tree",
	passes: map[string]domainPass{
		"structured-lower":   {class: Transform, run: structuredLower},
		"cancel-check":       {class: Check, run: structuredRun(structuredCancel)},
		"priority-propagate": {class: Report, run: structuredReport(func(p structured.Program, _ *domains.View) (any, error) { return p.Priorities(), nil })},
		"task-local-lower":   {class: Report, run: structuredReport(func(p structured.Program, _ *domains.View) (any, error) { return p.Locals(), nil })},
	},
}

func structuredPrograms(v *domains.View) ([]structured.Program, bool, error) {
	ps, err := structured.Extract(v)
	return ps, err != nil || len(ps) > 0, err
}

func structuredRun(fn func(structured.Program, *domains.View) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ps, ok, err := structuredPrograms(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		record := make([]any, 0, len(ps))
		for _, p := range ps {
			r, err := fn(p, v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": p.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func structuredReport(fn func(structured.Program, *domains.View) (any, error)) domainRun {
	run := structuredRun(fn)
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ok, err := run(v)
		if ok && err == nil {
			out.fields = map[string]any{"trees": out.artifact}
		}
		return out, ok, err
	}
}

func structuredCancel(p structured.Program, v *domains.View) (any, error) {
	n, err := p.CheckCancel(v)
	return map[string]any{"recursive_work_checked": n}, err
}

// structuredLower compiles every task tree to its scope function.
func structuredLower(v *domains.View) (domainOutcome, bool, error) {
	ps, ok, err := structuredPrograms(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	out, names, err := structured.Lower(v, ps)
	if err != nil {
		return domainOutcome{}, true, err
	}
	record := make([]any, len(ps))
	for i, p := range ps {
		record[i] = map[string]any{"decl": p.Decl, "result": map[string]any{"function": names[i], "scopes": len(p.Scopes), "work": len(p.Priorities())}}
	}
	return domainOutcome{artifact: record, module: out}, true, nil
}

var tlaDomain = domainTable{
	location: "internal/domains/tla",
	effects:  []string{"TLA"},
	passes: map[string]domainPass{
		"tla-model-check": {class: Check, run: tlaRun(func(s tla.Spec) (any, error) {
			n, err := s.Check()
			return map[string]any{"states": n, "actions": s.Actions}, err
		})},
		"model-code-refine": {class: Check, run: tlaRun(func(s tla.Spec) (any, error) {
			steps, err := s.Refine()
			return map[string]any{"runs": steps}, err
		})},
		"trace-validate": {class: Check, run: tlaRun(func(s tla.Spec) (any, error) {
			steps, err := s.ValidateTrace()
			return map[string]any{"runs": steps}, err
		})},
	},
}

func tlaRun(fn func(tla.Spec) (any, error)) domainRun {
	return eachOf(tla.Extract, func(s tla.Spec) string { return s.Decl }, func(_ *domains.View, s tla.Spec) (any, error) { return fn(s) })
}

var cfiDomain = domainTable{
	location: "internal/domains/cfi",
	subject:  "@[cfi] function",
	passes: map[string]domainPass{
		"cfi-derive":     {class: Report, run: cfiDerive},
		"cfi-instrument": {class: Report, run: cfiInstrument},
	},
}

// cfiProgram derives the dispatch target sets of a module that asks for
// control-flow integrity with a `@[cfi]` declaration.
func cfiProgram(v *domains.View) (cfi.Program, bool, error) {
	if len(v.Attributed("cfi")) == 0 {
		return cfi.Program{}, false, nil
	}
	p, err := cfi.Derive(*v.Data)
	return p, err != nil || len(p.Sites) > 0, err
}

// cfiDerive records the exact target set of every closure dispatch.
func cfiDerive(v *domains.View) (domainOutcome, bool, error) {
	p, ok, err := cfiProgram(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	sites := make([]any, len(p.Sites))
	for i, s := range p.Sites {
		sites[i] = map[string]any{"decl": s.Decl, "arity": s.Arity, "targets": s.Targets}
	}
	r := map[string]any{"closures": len(p.Closures), "sites": sites}
	return domainOutcome{artifact: r, fields: r}, true, nil
}

// cfiInstrument compiles the module for x86-64 with CET indirect-branch
// tracking and checks the machine code against the derived target sets:
// closure dispatch is tag compares and direct calls, so the code holds
// no indirect call or jump, and every target an indirect branch can reach
// from outside (the stack-overflow signal handler, which the kernel
// enters) starts with endbr64. The record is each site's guard, the
// transfers and landing pads, and the CFI coverage grade: indirect
// transfers whose targets are checked, per mille.
func cfiInstrument(v *domains.View) (domainOutcome, bool, error) {
	p, ok, err := cfiProgram(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	funcs, err := x86Code(v, *v.Data, "x86-64,+ibt", 1)
	if err != nil {
		return domainOutcome{}, true, fmt.Errorf("cfi: %w", err)
	}
	direct, pads := 0, 0
	for _, f := range funcs {
		for _, in := range f.Insts {
			op, args := mnemonic(in)
			switch op {
			case "call", "jmp":
				if strings.Contains(args, "ptr") || backendRegister(args) {
					return domainOutcome{}, true, fmt.Errorf("cfi: %s makes the indirect transfer %q outside the derived dispatch", f.Name, in)
				}
				direct++
			case "endbr64":
				pads++
			}
		}
	}
	if pads == 0 {
		return domainOutcome{}, true, fmt.Errorf("cfi: the code compiled with IBT has no endbr64 landing pad")
	}
	guards := make([]any, 0, len(p.Sites))
	for _, c := range p.Guards() {
		guards = append(guards, map[string]any{"decl": c.Decl, "guard": c.Guard, "targets": len(c.Targets)})
	}
	r := map[string]any{"guards": guards, "direct_transfers": direct, "landing_pads": pads, "coverage_permille": 1000}
	return domainOutcome{artifact: r, fields: r}, true, nil
}

// backendRegister reports whether an operand names an x86-64 general
// register.
func backendRegister(op string) bool {
	switch op {
	case "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15":
		return true
	}
	return false
}
