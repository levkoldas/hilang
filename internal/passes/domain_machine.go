package passes

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/fusion"
	"hilang/internal/domains/weakmem"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// machineFunc is one function of the x86-64 code the backend emits for a
// module: its instructions as the backend's listing decodes them (Intel
// syntax, one instruction per entry, branch targets by label).
type machineFunc struct {
	Name  string
	Insts []string
}

// x86Code compiles md with the native backend for x86-64 with the given
// CPU (`x86-64,+ibt`) and optimization level and decodes every function:
// the domain passes that check properties of the real lowering (CFI
// landing pads, the atomics' instruction sequences) read the bytes the
// compiler emits. The optimization changes the backend refused are noted
// on v (domains.View.NoteRefused), whose module md derives from.
func x86Code(v *domains.View, md core.ModuleData, cpu string, opt int) ([]machineFunc, error) {
	features, err := backend.ParseCPU(backend.X86_64, cpu, nil)
	if err != nil {
		return nil, err
	}
	store, err := query.NewStore("")
	if err != nil {
		return nil, err
	}
	engine := query.NewEngine(store)
	backend.RegisterQueries(engine)
	obj, rep, err := backend.Emit(md, hash.Bytes(core.Encode(md)), backend.Options{Target: backend.X86_64, CPU: features, Opt: opt}, engine)
	if err != nil {
		return nil, err
	}
	v.NoteRefused(rep.ChangesRefused)
	text, err := backend.Listing(backend.X86_64, obj.Text, obj.Funcs, obj.Relocs)
	if err != nil {
		return nil, err
	}
	var out []machineFunc
	for line := range strings.Lines(text) {
		line = strings.TrimRight(line, "\n")
		switch {
		case line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, "\t."):
		case strings.HasPrefix(line, "\t"):
			if len(out) > 0 {
				out[len(out)-1].Insts = append(out[len(out)-1].Insts, strings.TrimSpace(line))
			}
		case strings.HasSuffix(line, ":") && !strings.HasPrefix(line, "."):
			out = append(out, machineFunc{Name: strings.TrimSuffix(line, ":")})
		}
	}
	return out, nil
}

// mnemonic splits an instruction into its mnemonic (with a lock prefix)
// and operands.
func mnemonic(inst string) (string, string) {
	op, args, _ := strings.Cut(inst, " ")
	if op == "lock" {
		next, rest, _ := strings.Cut(args, " ")
		return "lock " + next, rest
	}
	return op, strings.TrimSpace(args)
}

// litmusMachine is the x86-64 code of a litmus test's threads as the
// backend compiles them, read back as weakmem instructions: an atomic
// load is `mov r11, qword ptr [r10]` (a plain load: TSO loads are
// ordered), an atomic store `xchg qword ptr [r10], r11` (a store and a
// full fence: xchg with memory is locked) and mfence a fence. The machine
// accesses are matched in order with the source's, whose locations,
// values and registers they take.
func litmusMachine(v *domains.View, g weakmem.Program) ([][]weakmem.Instr, error) {
	// The pipeline compiles the module after ad-lower, which performs
	// std::ad's native effect: no target implements it.
	md := *v.Data
	lowered, grads, err := fusion.Differentiate(domains.Load(&md))
	if err != nil {
		return nil, err
	}
	if len(grads) > 0 {
		md = *lowered
	}
	funcs, err := x86Code(v, asEntry(md, g.Decl), "x86-64", 0)
	if err != nil {
		return nil, err
	}
	byName := map[string]machineFunc{}
	for _, f := range funcs {
		byName[f.Name] = f
	}
	out := make([][]weakmem.Instr, len(g.Threads))
	for t, fn := range g.Fns {
		f, ok := byName[fn+"$body"]
		if !ok {
			if f, ok = byName[fn]; !ok {
				return nil, fmt.Errorf("weakmem: %s: no machine code for thread %s", g.Decl, fn)
			}
		}
		src := g.Threads[t]
		k := 0
		next := func(op string) (weakmem.Instr, error) {
			if k >= len(src) || src[k].Op != op {
				return weakmem.Instr{}, fmt.Errorf("weakmem: %s: thread %s's machine code has a %s where the source has %v", g.Decl, fn, op, src[min(k, len(src)-1)])
			}
			k++
			return src[k-1], nil
		}
		for _, in := range f.Insts {
			op, args := mnemonic(in)
			switch {
			case op == "mov" && args == "r11, qword ptr [r10]":
				ld, err := next("ld")
				if err != nil {
					return nil, err
				}
				out[t] = append(out[t], ld)
			case op == "xchg" && args == "qword ptr [r10], r11":
				st, err := next("st")
				if err != nil {
					return nil, err
				}
				out[t] = append(out[t], st, weakmem.Instr{Op: "fence"})
			case op == "mfence":
				out[t] = append(out[t], weakmem.Instr{Op: "fence"})
			case strings.HasPrefix(op, "lock "):
				return nil, fmt.Errorf("weakmem: %s: thread %s has the read-modify-write %q", g.Decl, fn, in)
			}
		}
		if k != len(src) {
			return nil, fmt.Errorf("weakmem: %s: thread %s's machine code makes %d of its %d atomic accesses", g.Decl, fn, k, len(src))
		}
	}
	return out, nil
}

// asEntry is md with the declaration decl as its entry, for the backend
// compiles only the code reachable from the entry: decl is renamed main,
// a declared main gets a fresh name, and every reference follows.
func asEntry(md core.ModuleData, decl string) core.ModuleData {
	if decl == "main" {
		return md
	}
	names := map[string]string{decl: "main"}
	if slices.ContainsFunc(md.Decls, func(d core.Decl) bool { return d.Name == "main" }) {
		names["main"] = domains.FreshName(&md, "main")
	}
	out := md
	out.Decls = slices.Clone(md.Decls)
	for i := range out.Decls {
		d := &out.Decls[i]
		if n, ok := names[d.Name]; ok {
			d.Name = n
		}
		d.Body = renameRefs(d.Body, names)
	}
	return out
}

// renameRefs copies the paths of t to references of renamed declarations.
func renameRefs(t *core.Term, names map[string]string) *core.Term {
	if t == nil {
		return nil
	}
	c := *t
	changed := false
	if n, ok := names[t.Name]; ok && t.Kind == core.KVar {
		c.Name, changed = n, true
	}
	if len(t.Args) > 0 {
		c.Args = slices.Clone(t.Args)
		for i, a := range t.Args {
			if r := renameRefs(a, names); r != a {
				c.Args[i], changed = r, true
			}
		}
	}
	if len(t.Cases) > 0 {
		c.Cases = slices.Clone(t.Cases)
		for i, k := range t.Cases {
			if r := renameRefs(k.Body, names); r != k.Body {
				nk := *k
				nk.Body = r
				c.Cases[i], changed = &nk, true
			}
		}
	}
	if !changed {
		return t
	}
	return &c
}
