package backend

import (
	"fmt"
	"math"
	"math/bits"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core"
)

const maxLowerDepth = 128

const powWorkerName = "__hi_pow"

func powType(name string) *core.Term { return &core.Term{Kind: core.KCon, Name: name} }

func powLit(value uint64) *core.Term {
	t := &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatUint(value, 10), Value: value}
	t.Type = powType("Int")
	return t
}

func powVar(name string) *core.Term {
	return &core.Term{Kind: core.KVar, Name: name, Type: powType("Int")}
}

func powPrim(name string, a, b *core.Term, boolean bool) *core.Term {
	t := &core.Term{Kind: core.KPrim, Name: name, Args: []*core.Term{a, b}}
	if boolean {
		t.Type = powType("Bool")
	} else {
		t.Type = powType("Int")
	}
	return t
}

func powIf(cond, then, els *core.Term) *core.Term {
	return &core.Term{Kind: core.KIf, Args: []*core.Term{cond, then, els}, Type: powType("Int")}
}

func generatedPowerDecl() *core.Decl {
	base := powVar("base")
	exp := powVar("exp")
	acc := powVar("acc")
	zero := powLit(0)
	two := powLit(2)
	done := powPrim("≤", exp, zero, true)
	even := powPrim("≡", powPrim("%", exp, two, false), zero, true)
	newAcc := powIf(even, acc, powPrim("*", acc, base, false))
	recurse := &core.Term{
		Kind: core.KApp,
		Args: []*core.Term{
			powVar(powWorkerName),
			powPrim("*", base, base, false),
			powPrim("/", exp, two, false),
			newAcc,
		},
		Type: powType("Int"),
	}
	return &core.Decl{
		Kind:   "fn",
		Name:   powWorkerName,
		Params: []*core.Binding{{Name: "base"}, {Name: "exp"}, {Name: "acc"}},
		Result: powType("Int"),
		Body:   powIf(done, acc, recurse),
	}
}

func rewritePowerTerms(t *core.Term, count *int) *core.Term {
	if t == nil {
		return nil
	}
	if t.Kind == core.KPrim && t.Name == "**" && len(t.Args) == 2 {
		*count++
		return &core.Term{
			Kind: core.KApp,
			Args: []*core.Term{powVar(powWorkerName), t.Args[0], t.Args[1], powLit(1)},
			Type: powType("Int"),
		}
	}
	var args []*core.Term
	for i, arg := range t.Args {
		if next := rewritePowerTerms(arg, count); next != arg {
			if args == nil {
				args = slices.Clone(t.Args)
			}
			args[i] = next
		}
	}
	var cases []*core.Case
	for i, cs := range t.Cases {
		if body := rewritePowerTerms(cs.Body, count); body != cs.Body {
			if cases == nil {
				cases = slices.Clone(t.Cases)
			}
			c := *cs
			c.Body = body
			cases[i] = &c
		}
	}
	if args == nil && cases == nil {
		return t
	}
	c := *t
	if args != nil {
		c.Args = args
	}
	if cases != nil {
		c.Cases = cases
	}
	return &c
}

// higherOrderCounts records what lowerHigherOrder did.
type higherOrderCounts struct {
	handlers int // handle expressions lowered (handler-specialize)
	closures int // closure constructors made
}

// lowerHigherOrder returns a copy of md without closures and effect
// handlers (core.LowerEffects: defunctionalization, then evidence
// translation with statically resolved handlers); every call of a closure
// known where it is made is specialized to that closure first
// (core.SpecializeKnownClosures). The roots of the evidence translation
// are a program's entry, or a separately compiled library's exported
// functions.
func lowerHigherOrder(md core.ModuleData) (core.ModuleData, higherOrderCounts, error) {
	var counts higherOrderCounts
	root, ok := EffectRoot(md)
	if !ok {
		out, closures, err := core.Defunctionalize(md)
		if err != nil {
			return md, counts, err
		}
		counts.closures = closures
		out, _ = core.SpecializeKnownClosures(out)
		return out, counts, nil
	}
	out, stats, err := core.LowerEffects(md, root)
	if err != nil {
		return md, counts, fmt.Errorf("backend: %w", err)
	}
	counts.handlers, counts.closures = stats.Handlers, stats.Closures
	return out, counts, nil
}

// Build lowers a CORE module to the backend's SSA form. The entry declaration
// becomes a small wrapper that obtains its argument, calls a worker function and
// exits with the worker's result. Worker functions hold the lowered CORE body
// and return their result to the wrapper. cpu is the target CPU's
// instruction-set extensions; it must be empty for targets without a CPU
// choice.
func Build(md core.ModuleData, target Target, cpu Features, constants map[string]uint64) (*Module, error) {
	m, _, err := build(md, target, cpu, constants, builderLowering)
	return m, err
}

// lowering generates the MIR of a module's functions: the optimizing
// builder (Build) or the reference lowering the build stage is validated
// against (reference.go). Both share build's skeleton: monomorphization,
// defunctionalization, the data layout, the functions' names, which
// functions the entry reaches, and the runtime functions the code calls.
// With partial set, a declaration the function lowering does not cover is
// left out of the module (its worker's reason in build's uncovered map)
// while the functions it calls are still built.
type lowering struct {
	function func(d *core.Decl, name string, byName map[string]*core.Decl, workers map[string]string, facts Facts, layout *dataLayout, target Target) (*Function, error)
	wrapper  func(d *core.Decl, shape EntryShape, worker string, facts Facts, layout *dataLayout, target Target) (Function, error)
	runtime  func(name string, layout *dataLayout, buffered bool, target Target) (Function, bool)
	partial  bool
}

var builderLowering = lowering{function: lowerFunction, wrapper: buildEntryWrapper, runtime: runtimeFunction}

func build(md core.ModuleData, target Target, cpu Features, constants map[string]uint64, lw lowering) (*Module, map[string]string, error) {
	var uncovered map[string]string
	if lw.partial {
		uncovered = map[string]string{}
	}
	m, err := buildModule(md, target, cpu, constants, lw, uncovered)
	return m, uncovered, err
}

func buildModule(md core.ModuleData, target Target, cpu Features, constants map[string]uint64, lw lowering, uncovered map[string]string) (*Module, error) {
	if err := validateTarget(target); err != nil {
		return nil, err
	}
	if cpu&^archFeatures(target) != 0 {
		return nil, fmt.Errorf("backend: CPU features %s do not belong to %s", cpu&^archFeatures(target), target)
	}
	// Erasure and monomorphization: from here on the code is first-order
	// over concrete types, without 0-multiplicity arguments.
	md, err := core.Monomorphize(md)
	if err != nil {
		return nil, err
	}
	if err := checkNativeEffects(md); err != nil {
		return nil, err
	}
	// The entry is chosen among the program's own functions, before
	// lowering adds generated ones.
	entryName := ""
	if d := EntryOf(md); d != nil {
		entryName = d.Name
	}
	md, lowered, err := lowerHigherOrder(md)
	if err != nil {
		return nil, err
	}
	laws, err := core.Laws(md)
	if err != nil {
		return nil, err
	}
	layout, err := buildDataLayout(md)
	if err != nil {
		return nil, err
	}
	layout.cpu = cpu
	powCount := 0
	for i := range md.Decls {
		if md.Decls[i].Body != nil {
			md.Decls[i].Body = rewritePowerTerms(md.Decls[i].Body, &powCount)
		}
	}
	if powCount > 0 {
		md.Decls = append(md.Decls, *generatedPowerDecl())
	}
	exports, externs := separateDecls(md)
	foreign, err := planForeign(md, target)
	if err != nil {
		return nil, err
	}
	layout.foreign = foreign
	funcs := compilableFunctions(md)
	if len(externs) > 0 {
		funcs = slices.DeleteFunc(funcs, func(d *core.Decl) bool { return externs[d.Name] })
	}
	if len(funcs) == 0 {
		return nil, fmt.Errorf("backend: module %q has no compilable function body", md.Module)
	}

	entry := pickEntry(funcs, md)
	for _, d := range funcs {
		if d.Name == entryName {
			entry = d
		}
	}
	if entry == nil {
		return nil, fmt.Errorf("backend: module %q has no function of its own to compile as the entry", md.Module)
	}
	byName := make(map[string]*core.Decl, len(funcs))
	taken := make(map[string]bool, len(md.Decls)*2)
	for _, d := range funcs {
		byName[d.Name] = d
		taken[d.Name] = true
	}

	workers := make(map[string]string, len(funcs)+len(externs))
	for i, d := range funcs {
		name := d.Name + "$body"
		if exports[d.Name] {
			name = exportName(md.Module, d.Name)
		}
		for taken[name] {
			name = fmt.Sprintf("%s$body%d", d.Name, i)
		}
		taken[name] = true
		workers[d.Name] = name
	}
	m := &Module{
		Target:           target,
		CPU:              cpu,
		Laws:             compileLaws(laws),
		data:             layout,
		rodata:           &layout.rodata,
		closures:         lowered.closures,
		handlersExpanded: lowered.handlers,
	}
	for i := range md.Decls {
		if d := &md.Decls[i]; externs[d.Name] {
			// Another object defines it, under its source name.
			workers[d.Name] = d.Name
			if m.External == nil {
				m.External = map[string]Signature{}
			}
			sig := externSignature(d)
			m.External[d.Name] = sig
			if len(sig.Params) != len(d.Params) {
				if layout.externClosures == nil {
					layout.externClosures = map[string][]int{}
				}
				layout.externClosures[d.Name] = core.ClosureParams(d)
			}
		}
	}
	for name, cc := range foreign.calls {
		// The C function another object (C code) defines.
		if m.External == nil {
			m.External = map[string]Signature{}
		}
		m.External[foreignTarget(name)] = cc.sig
	}

	// Interrupt handlers are roots like the entry: the startup object's
	// vector table enters them (freestanding.go).
	var interrupts []*core.Decl
	vectors := map[int]string{}
	for _, d := range funcs {
		v, ok := core.InterruptVector(d)
		if !ok {
			continue
		}
		if len(exports) > 0 {
			return nil, fmt.Errorf("backend: interrupt handler %s: interrupt handlers belong to the program's module, not a separately compiled one", d.Name)
		}
		if other, dup := vectors[v]; dup {
			return nil, fmt.Errorf("backend: interrupt<%d> has two handlers, %s and %s", v, other, d.Name)
		}
		if len(d.Params) > 0 {
			return nil, fmt.Errorf("backend: interrupt handler %s: capability %s is used as a value; a handler's capabilities only authorize calls", d.Name, d.Params[0].Name)
		}
		vectors[v] = d.Name
		interrupts = append(interrupts, d)
	}
	for _, p := range entry.Params {
		if t := unwrapType(p.Type); t != nil && t.Kind == core.KCap {
			return nil, fmt.Errorf("backend: entry %s: capability %s is used as a value; the entry's capabilities only authorize calls", entry.Name, p.Name)
		}
	}
	facts := factsFor(entry, constants)
	callsWorker := len(exports) > 0 || len(interrupts) > 0 || len(foreign.exports) > 0
	// Separately compiled objects share no standard-output buffer: they
	// write descriptor 1 directly.
	buffered := len(exports) == 0 && len(externs) == 0
	if len(exports) == 0 {
		shape, err := EntryShapeOf(entry, md)
		if err != nil {
			return nil, fmt.Errorf("backend: %w", err)
		}
		wrapper, err := lw.wrapper(entry, shape, workers[entry.Name], facts, layout, target)
		if err != nil {
			return nil, err
		}
		m.Entry = entry.Name
		m.Functions = []Function{wrapper}
		if usesOp(&wrapper, OpArgv) {
			m.argvProbes = entryArgvProbes(shape)
		}
		if m.BPF, err = bpfProgramOf(funcs, entry, shape, target); err != nil {
			return nil, err
		}
		// A constant or identity entry never reaches its worker, so there
		// is no reason to emit one. Every other entry needs the worker plus
		// the closure of functions reachable through KApp.
		for _, blk := range wrapper.Blocks {
			for _, inst := range blk.Insts {
				if inst.Op == OpCall && inst.Target == workers[entry.Name] {
					callsWorker = true
				}
			}
		}
	}
	if !callsWorker {
		addRuntime(m, layout, false, lw.runtime)
		return m, nil
	}

	seen := make(map[string]bool)
	var add func(*core.Decl) error
	// addCallable compiles d and the C-callable function name running
	// it, planned as cc (cffi.go).
	callables := map[string]bool{}
	addCallable := func(d *core.Decl, name string, cc *cCall) error {
		if callables[name] {
			return nil
		}
		callables[name] = true
		if taken[name] {
			return fmt.Errorf("backend: the C symbol %s of %s names another function", name, d.Name)
		}
		if err := add(d); err != nil {
			return err
		}
		worker := workers[d.Name]
		i := slices.IndexFunc(m.Functions, func(f Function) bool { return f.Name == worker })
		if i < 0 {
			return fmt.Errorf("backend: %s, which C calls, has no code", d.Name)
		}
		fn, err := cCallableFunction(name, worker, cc, d, m.Functions[i].Params, m.Functions[i].Facts)
		if err != nil {
			return err
		}
		m.Functions = append(m.Functions, fn)
		return nil
	}
	add = func(d *core.Decl) error {
		if seen[d.Name] {
			return nil
		}
		seen[d.Name] = true
		// The entry wrapper and worker share the facts of one declaration.
		fnFacts := facts
		if d != entry || len(exports) > 0 {
			fnFacts = factsFor(d, constants)
		}
		fn, err := lw.function(d, workers[d.Name], byName, workers, fnFacts, layout, target)
		switch {
		case err != nil && uncovered != nil:
			uncovered[workers[d.Name]] = err.Error()
		case err != nil:
			return err
		default:
			m.Functions = append(m.Functions, *fn)
		}

		var called, refs []string
		if !isBPFMapDecl(d) { // its body only names the map's type
			collectCalls(d.Body, &called, &refs)
		}
		for _, name := range refs {
			// A parameterless function used as a value is called.
			if callee := byName[name]; callee != nil && len(callee.Params) == 0 {
				if err := add(callee); err != nil {
					return err
				}
			}
		}
		for _, name := range called {
			callee := byName[name]
			if cc := foreign.calls[name]; callee == nil && cc != nil {
				// The C function is another object's; a callback it
				// takes runs a closure through its C-callable entry.
				for _, t := range cc.decl.Params {
					if t.Kind != core.ForeignClosure {
						continue
					}
					entry := byName[core.ClosureEntryName(len(t.Params))]
					if entry == nil {
						return fmt.Errorf("backend: %s takes a callback of %d arguments, but defunctionalization made no %s", name, len(t.Params), core.ClosureEntryName(len(t.Params)))
					}
					ecc, err := planCCall(target, closureEntrySignature(t))
					if err != nil {
						return err
					}
					if err := addCallable(entry, cCallableName(workers[entry.Name]), ecc); err != nil {
						return err
					}
				}
				continue
			}
			if ks := layout.externClosures[name]; callee == nil && ks != nil {
				// Another object's function taking closures: each
				// crosses through the closure ABI entry of its arity.
				for _, k := range ks {
					if k == 0 {
						continue
					}
					entry := byName[core.ClosureEntryName(k)]
					if entry == nil {
						return fmt.Errorf("backend: %s takes a closure of %d arguments, but defunctionalization made no %s", name, k, core.ClosureEntryName(k))
					}
					if err := add(entry); err != nil {
						return err
					}
				}
				continue
			}
			if callee == nil && (core.IsBuiltin(name) || layout.byCtor[name] != nil || externs[name] || name == core.CallIndirectBuiltin) {
				continue // lowered inline, or defined by another object
			}
			if callee == nil {
				return fmt.Errorf("backend: call to unknown function %q", name)
			}
			if err := add(callee); err != nil {
				return err
			}
		}
		for _, name := range cFunctionTargets(d.Body, nil) {
			callee := byName[name]
			if callee == nil {
				return fmt.Errorf("backend: %s %s: no function %s", core.CFunctionBuiltin, name, name)
			}
			cc, err := callable(target, callee, md)
			if err != nil {
				return err
			}
			if err := addCallable(callee, cCallableName(workers[name]), cc); err != nil {
				return err
			}
		}
		return nil
	}
	roots := []*core.Decl{entry}
	if len(exports) > 0 {
		roots = roots[:0]
		for _, d := range funcs {
			if exports[d.Name] {
				roots = append(roots, d)
				m.Exports = append(m.Exports, workers[d.Name])
			}
		}
	}
	for _, d := range interrupts {
		v, _ := core.InterruptVector(d)
		roots = append(roots, d)
		m.Exports = append(m.Exports, workers[d.Name])
		m.Interrupts = append(m.Interrupts, Interrupt{Vector: v, Func: workers[d.Name]})
	}
	for _, d := range roots {
		if err := add(d); err != nil {
			return nil, err
		}
	}
	for _, d := range funcs {
		sym, ok := foreign.exports[d.Name]
		if !ok {
			continue
		}
		cc, err := callable(target, d, md)
		if err != nil {
			return nil, err
		}
		if err := addCallable(d, sym, cc); err != nil {
			return nil, err
		}
		m.Exports = append(m.Exports, sym)
	}
	addRuntime(m, layout, buffered && usesStdout(m), lw.runtime)
	if err := storeArgBlock(m, layout); err != nil {
		return nil, err
	}
	if len(exports) > 0 || len(externs) > 0 {
		// Separately compiled objects share one ABI: every object reserves
		// the arena registers, and the program's entry maps the arena.
		m.Heap = true
	}
	bpfRuntimeExternals(m)
	spawned := map[string]bool{}
	for fi := range m.Functions {
		for bi := range m.Functions[fi].Blocks {
			for _, inst := range m.Functions[fi].Blocks[bi].Insts {
				switch inst.Op {
				case OpAlloc:
					m.Heap = true
				case OpSpawn:
					spawned[inst.Target] = true
				}
			}
		}
	}
	for fi := range m.Functions {
		if fn := &m.Functions[fi]; spawned[fn.Name] {
			// A new thread enters it with the closure and the argument
			// in integer registers and takes its result from one.
			clear(fn.Params)
			fn.Result = ClassInt
		}
	}
	if target == BPF && (len(exports) > 0 || len(externs) > 0) {
		// The verifier admits only statically bounded stack memory and
		// no allocator: there is no arena for separately compiled objects
		// to share. An eBPF program's own allocations move to its stack
		// after optimization, or are rejected then (bpf_stack.go).
		return nil, limitf(CapHeap, "backend: eBPF programs have no heap: separately compiled objects need the arena")
	}
	if len(layout.rodata.bytes) != 0 && target == BPF {
		return nil, limitf(CapConstantPool, "backend: eBPF programs have no constant pool; strings are not supported on bpf")
	}
	return m, nil
}

func validateTarget(target Target) error {
	switch target {
	case X86_64, AArch64, RISCV64, BPF, WASM32, WASM64:
		return nil
	default:
		return fmt.Errorf("backend: unsupported target %q", target)
	}
}

// compilableFunctions are the declarations with bodies Emit compiles as
// functions (handlers are lowered separately).
func compilableFunctions(md core.ModuleData) []*core.Decl {
	funcs := make([]*core.Decl, 0, len(md.Decls))
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Kind != "handler" && d.Body != nil {
			funcs = append(funcs, d)
		}
	}
	return funcs
}

// EntryOf returns the declaration Emit compiles as the program entry, or
// nil when the module has no function body of its own.
func EntryOf(md core.ModuleData) *core.Decl {
	return pickEntry(compilableFunctions(md), md)
}

// pickEntry chooses the entry among the module's own functions: an
// imported declaration (its name is path-qualified, a::b::f) is never the
// program entry. A declared entry point wins whatever its parameters
// (EntryShapeOf checks them), matching the compiler's entry evaluation;
// then the first function of one parameter the entry ABI admits, then the
// first admitted one of none, then the first function (which EntryShapeOf
// then rejects).
func pickEntry(decls []*core.Decl, md core.ModuleData) *core.Decl {
	admitted := func(d *core.Decl) bool {
		_, err := EntryShapeOf(d, md)
		return err == nil
	}
	for _, want := range [...]func(*core.Decl) bool{
		func(d *core.Decl) bool { return d.Name == "main" || d.Name == "hi_main" || d.Name == "@main" },
		func(d *core.Decl) bool { return len(d.Params) == 1 && admitted(d) },
		func(d *core.Decl) bool { return len(d.Params) == 0 && admitted(d) },
		func(*core.Decl) bool { return true },
	} {
		for _, d := range decls {
			if !strings.Contains(d.Name, "::") && want(d) {
				return d
			}
		}
	}
	return nil
}

func factsFor(d *core.Decl, constants map[string]uint64) Facts {
	labels := append([]string(nil), d.Effect.Labels...)
	openRow := d.Effect.Tail != ""
	if len(labels) == 0 && d.Body != nil {
		collected, collectedOpen := effectsFromTerm(d.Body)
		labels, openRow = collected, collectedOpen
	}
	sort.Strings(labels)
	slots := make(map[string]int, len(labels))
	for i, label := range labels {
		slots[canonicalEffectLabel(label)] = i
	}
	f := Facts{
		// A partial function may not terminate (A2): its row does not
		// say so, but it is no more pure than one with div.
		Pure:          len(labels) == 0 && !openRow && !slices.Contains(d.Modifiers, "partial"),
		Effects:       append([]string(nil), labels...),
		EvidenceSlots: slots,
		OpenRow:       openRow,
	}
	f.ColdPaths = coldPaths(d)
	paramIndex := map[string]int{}
	for i, p := range d.Params {
		paramIndex[p.Name] = i
	}
	for _, c := range d.Contracts {
		switch {
		case c == nil:
		case c.Kind == "constant_time" && c.Term != nil && c.Term.Kind == core.KVar:
			if i, ok := paramIndex[c.Term.Name]; ok {
				f.Secret = append(f.Secret, i)
			}
		case c.Kind == "flow" && len(c.Values) == 4 && c.Values[1] != "Public" && c.Values[2] == "result" && c.Values[3] == "Public":
			if i, ok := paramIndex[c.Values[0]]; ok {
				f.FlowSecret = append(f.FlowSecret, i)
			}
		case c.Kind == "no_alloc", c.Kind == "allocation" && c.Grade != nil && c.Grade.String() == "0":
			// no-alloc-verify: allocation ≤ 0 is the no_alloc contract.
			f.NoAlloc = true
		}
	}
	if args, ok := d.Attr("size"); ok {
		if n, err := strconv.Atoi(args[0]); err == nil && n > 0 {
			f.SizeBudget = n
		}
	}
	if isBPFMapDecl(d) {
		// Its value is the map the loader patches in, never its body's.
	} else if v, ok := constants[d.Name]; ok {
		f.Constant = &v
	} else if v, ok := declaredConstant(d); ok {
		f.Constant = &v
	} else if v, ok := constValue(d.Body, f, nil, 0); ok {
		f.Constant = &v
	}
	return f
}

func declaredConstant(d *core.Decl) (uint64, bool) {
	for _, c := range d.Contracts {
		if c == nil {
			continue
		}
		kind := strings.ToLower(c.Kind + " " + c.Text)
		if !strings.Contains(kind, "const") && !strings.Contains(kind, "value") {
			continue
		}
		for _, v := range c.Values {
			if n, ok := parseConstToken(v); ok {
				return n, true
			}
		}
		if n, ok := parseConstToken(c.Text); ok {
			return n, true
		}
	}
	return 0, false
}

func coldPaths(d *core.Decl) []int {
	var out []int
	seen := map[int]bool{}
	add := func(s string) {
		if n, ok := parseConstToken(s); ok && n <= 1024 && !seen[int(n)] {
			seen[int(n)] = true
			out = append(out, int(n))
		}
	}
	for _, c := range d.Contracts {
		if c != nil && strings.Contains(strings.ToLower(c.Kind+" "+c.Text), "cold") {
			add(c.Text)
			for _, v := range c.Values {
				add(v)
			}
		}
	}
	return out
}

// parseConstToken extracts an unsigned integer from spellings such as
// "constant=9", "constant(9)", "cold:1" or plain decimal text.
func parseConstToken(s string) (uint64, bool) {
	s = strings.TrimSpace(s)
	if i := strings.LastIndexAny(s, "=(:,"); i >= 0 {
		s = s[i+1:]
	}
	s = strings.TrimSpace(s)
	s = strings.Trim(s, " )]}\t")
	if s == "" {
		return 0, false
	}
	v, err := strconv.ParseUint(s, 0, 64)
	return v, err == nil
}

func lowerFunction(d *core.Decl, name string, byName map[string]*core.Decl, workers map[string]string, facts Facts, layout *dataLayout, target Target) (*Function, error) {
	if fn, ok := bpfMapFunction(d, name, facts); ok {
		return fn, nil
	}
	b := newBuilder(name, d.Params, facts)
	b.fn.Result = classOf(d.Result)
	b.target = target
	b.data = layout
	b.fn.src = funcSource{name: d.Name, span: layout.spans.of(d.Span)}
	for _, p := range d.Params {
		b.fn.src.params = append(b.fn.src.params, p.Name)
	}
	result, err := b.lower(d.Body, byName, workers, 0)
	if err != nil {
		return nil, err
	}
	b.current().Term = Term{Kind: TermReturn, Value: result}
	b.fn.regionResets, b.fn.arraysFreed, b.fn.exnJoins = b.regionResets, b.arraysFreed, b.exnJoins
	b.fn.fences, b.fn.fencesElided, b.fn.sessionOps = b.fences, b.fencesElided, b.sessionOps
	b.fn.tensorRewrites, b.fn.tensorFusions, b.fn.tensorClaims = b.tensorRewrites, b.tensorFusions, b.tensorClaims
	b.fn.tensorSaturated, b.fn.tensorBudgetHit = b.tensorSaturated, b.tensorBudgetHit
	return b.fn, nil
}

type builder struct {
	fn              *Function
	facts           Facts
	env             map[string]Value
	patternBindings []savedBinding[Value]
	// cells are the cells of the enclosing matches marked for cell reuse,
	// innermost last; NoValue in an arm that matches no constructor
	// (data.go constructAt).
	cells           []Value
	blockIdx        map[string]int
	nextBlockSuffix map[string]int
	curIdx          int
	nextReg         int
	regionResets    int
	arraysFreed     int
	exnJoins        int
	fences          int
	fencesElided    int
	sessionOps      int
	data            *dataLayout
	// matDims holds the dimensions of matrices whose shape is known at
	// compile time; tensor* count the tensor e-graph's work (tensor.go).
	matDims         map[Value][2]uint64
	tensorRewrites  int
	tensorFusions   int
	tensorSaturated int
	tensorBudgetHit int
	tensorClaims    []string
	// lazyTensor holds let-bound tensor expressions fused into their
	// single use (fusibleLet); target selects the product kernel.
	lazyTensor map[string]*core.Term
	target     Target
}

// classOf is the class a value of type t is passed in: ClassFloat for
// Float (under refinements, grades and computation types), ClassInt for
// everything else.
func classOf(t *core.Term) Class {
	for t != nil {
		switch t.Kind {
		case core.KComputation, core.KGradeAnn, core.KMult, core.KRefine:
			if len(t.Args) == 0 {
				return ClassInt
			}
			t = t.Args[0]
		case core.KCon:
			if t.Name == "Float" && len(t.Args) == 0 {
				return ClassFloat
			}
			return ClassInt
		default:
			return ClassInt
		}
	}
	return ClassInt
}

func newBuilder(name string, params []*core.Binding, facts Facts) *builder {
	b := &builder{
		fn:         &Function{Name: name, Params: make([]Class, len(params)), Facts: facts},
		facts:      facts,
		env:        make(map[string]Value),
		blockIdx:   make(map[string]int),
		matDims:    make(map[Value][2]uint64),
		lazyTensor: make(map[string]*core.Term),
	}
	b.addBlock("entry")
	for i, binding := range params {
		if binding == nil {
			continue
		}
		b.fn.Params[i] = classOf(binding.Type)
		if binding.Name == "" {
			continue
		}
		v := b.newVReg()
		b.emit(OpLoadParam, v, Value{}, immediate(uint64(i)))
		b.env[binding.Name] = v
	}
	return b
}

func (b *builder) newVReg() Value {
	v := regValue(b.nextReg)
	b.nextReg++
	return v
}

func (b *builder) addBlock(label string) string {
	name := label
	if _, taken := b.blockIdx[label]; taken {
		// Labels never leave blockIdx. Start after suffixes already
		// tested for this base, but still check collisions with other bases.
		suffix := max(1, b.nextBlockSuffix[label])
		for {
			name = label + strconv.Itoa(suffix)
			suffix++
			if _, taken := b.blockIdx[name]; !taken {
				break
			}
		}
		if b.nextBlockSuffix == nil {
			b.nextBlockSuffix = make(map[string]int)
		}
		b.nextBlockSuffix[label] = suffix
	}
	b.blockIdx[name] = len(b.fn.Blocks)
	b.fn.Blocks = append(b.fn.Blocks, Block{Label: name})
	return name
}

func (b *builder) current() *Block {
	return &b.fn.Blocks[b.curIdx]
}

func (b *builder) emit(op Opcode, dst, a, other Value) *Inst {
	blk := b.current()
	blk.Insts = append(blk.Insts, Inst{Op: op, Dst: dst, A: a, B: other})
	return &blk.Insts[len(blk.Insts)-1]
}

// blockSys appends dst = the system call kind(args...).
func (b *builder) blockSys(dst Value, kind string, args ...Value) {
	blk := b.current()
	blk.Insts = append(blk.Insts, Inst{Op: OpSys, Dst: dst, Target: kind, Args: args})
}

// emitCall appends dst = call target(args...).
func (b *builder) emitCall(dst Value, target string, args []Value) {
	blk := b.current()
	blk.Insts = append(blk.Insts, Inst{Op: OpCall, Dst: dst, Target: target, Args: args})
}

func (b *builder) copyTo(dst, src Value) {
	b.emit(OpMov, dst, src, Value{})
}

// phi starts the current block with a phi joining incoming values. A single
// distinct incoming value needs no phi at all.
func (b *builder) phi(incoming []PhiArg) Value {
	same := true
	for _, in := range incoming[1:] {
		if in.Value != incoming[0].Value {
			same = false
			break
		}
	}
	if same {
		return incoming[0].Value
	}
	dst := b.newVReg()
	blk := b.current()
	blk.Insts = append([]Inst{{Op: OpPhi, Dst: dst, Phi: incoming}}, blk.Insts...)
	return dst
}

type savedBinding[V any] struct {
	name    string
	value   V
	present bool
}

func bindValue[V any](env map[string]V, name string, value V) savedBinding[V] {
	old, present := env[name]
	env[name] = value
	return savedBinding[V]{name: name, value: old, present: present}
}

func (s savedBinding[V]) restore(env map[string]V) {
	if s.present {
		env[s.name] = s.value
	} else {
		delete(env, s.name)
	}
}

func (b *builder) restorePatternBindings(mark int) {
	for i := len(b.patternBindings) - 1; i >= mark; i-- {
		b.patternBindings[i].restore(b.env)
	}
	b.patternBindings = b.patternBindings[:mark]
}

func immValue(v uint64) Value { return Value{Kind: Immediate, Imm: v} }
func regValue(id int) Value   { return Value{Kind: VReg, ID: id} }

func (b *builder) lowerTerm(t *core.Term, byName map[string]*core.Decl, workers map[string]string, depth int) (Value, error) {
	if t == nil || depth > maxLowerDepth {
		return Value{}, fmt.Errorf("backend: CORE term is missing or nesting is too deep")
	}
	switch t.Kind {
	case core.KLit:
		switch t.Name {
		case "int", "nat", "char":
			return immValue(t.Value), nil
		case "bool":
			if strings.EqualFold(t.Text, "true") || (t.Text == "" && t.Value != 0) {
				return immValue(1), nil
			}
			return immValue(0), nil
		case "string":
			return b.stringLiteral(t.Text), nil
		case "float":
			f, err := strconv.ParseFloat(strings.ReplaceAll(t.Text, "_", ""), 64)
			if err != nil {
				return Value{}, fmt.Errorf("backend: float literal %q: %w", t.Text, err)
			}
			return immValue(math.Float64bits(f)), nil
		default:
			return Value{}, fmt.Errorf("backend: unsupported literal %q", t.Name)
		}
	case core.KVar:
		if v, ok := b.env[t.Name]; ok {
			return v, nil
		}
		if b.data != nil && b.data.byCtor[t.Name] != nil {
			return b.construct(t.Name, nil)
		}
		// A parameterless function used as a value is its call.
		if d := byName[t.Name]; d != nil && len(d.Params) == 0 && workers[t.Name] != "" {
			dst := b.newVReg()
			b.emitCall(dst, workers[t.Name], nil)
			return dst, nil
		}
		if cc := b.foreignCall(t.Name); cc != nil && len(cc.decl.Params) == 0 {
			return b.lowerCCall(t.Name, cc, nil, workers)
		}
		return Value{}, fmt.Errorf("backend: unbound variable %q", t.Name)
	case core.KUnit:
		return immValue(0), nil
	case core.KProd, core.KInl, core.KInr:
		parts := make([]Value, 0, len(t.Args))
		for _, arg := range t.Args {
			value, err := b.lower(arg, byName, workers, depth+1)
			if err != nil {
				return Value{}, err
			}
			parts = append(parts, value)
		}
		return b.construct(structuralCtor(t.Kind), parts)
	case core.KProj:
		if len(t.Args) != 1 || (t.Value != 1 && t.Value != 2) {
			return Value{}, fmt.Errorf("backend: malformed projection")
		}
		inner, err := b.lower(t.Args[0], byName, workers, depth+1)
		if err != nil {
			return Value{}, err
		}
		return b.field(pairCtor, inner, int(t.Value-1)), nil
	case core.KBorrow:
		if len(t.Args) != 1 || len(t.Binds) == 0 || t.Binds[0] == nil {
			return Value{}, fmt.Errorf("backend: malformed borrow")
		}
		saved := bindValue(b.env, t.Binds[0].Name, immValue(0))
		result, err := b.lower(t.Args[0], byName, workers, depth+1)
		saved.restore(b.env)
		return result, err
	case core.KNewRegion:
		if len(t.Args) != 1 || len(t.Binds) == 0 || t.Binds[0] == nil {
			return Value{}, fmt.Errorf("backend: malformed region")
		}
		// region-arena: allocations inside the region come from the arena
		// above the mark taken here; its exit reclaims them (regionExit:
		// a reset, or an evacuation of the result's memory). A region
		// that keeps its memory (regionKeeps) takes no mark.
		keeps := b.regionKeeps(t.Args[0].Type)
		var mark Value
		if !keeps {
			mark = b.newVReg()
			b.emit(OpRegionEnter, mark, Value{}, Value{})
		}
		saved := bindValue(b.env, t.Binds[0].Name, immValue(0))
		result, err := b.lower(t.Args[0], byName, workers, depth+1)
		saved.restore(b.env)
		if err != nil || keeps {
			return result, err
		}
		return b.regionExit(mark, result, t.Args[0].Type), nil
	case core.KDrop:
		if len(t.Args) != 1 {
			return Value{}, fmt.Errorf("backend: malformed drop")
		}
		if _, err := b.lower(t.Args[0], byName, workers, depth+1); err != nil {
			return Value{}, err
		}
		return immValue(0), nil
	case core.KProof:
		if len(t.Args) == 1 {
			return b.lower(t.Args[0], byName, workers, depth+1)
		}
		return immValue(0), nil
	case core.KLam:
		return Value{}, fmt.Errorf("backend: lambda survived defunctionalization")
	case core.KLet:
		// Lower straight-line let chains iteratively so deeply nested lets
		// (hundreds of sequential bindings) never hit maxLowerDepth.
		type letFrame struct {
			saved    savedBinding[Value]
			lazyName string
			isLazy   bool
		}
		var frames []letFrame
		cur := t
		defer func() {
			for i := len(frames) - 1; i >= 0; i-- {
				if frames[i].isLazy {
					delete(b.lazyTensor, frames[i].lazyName)
				} else {
					frames[i].saved.restore(b.env)
				}
			}
		}()
		for cur != nil && cur.Kind == core.KLet {
			if len(cur.Args) != 2 || len(cur.Binds) == 0 || cur.Binds[0] == nil {
				return Value{}, fmt.Errorf("backend: malformed let binding")
			}
			name := cur.Binds[0].Name
			if b.fusibleLet(cur, byName) {
				b.lazyTensor[name] = cur.Args[0]
				frames = append(frames, letFrame{lazyName: name, isLazy: true})
				cur = cur.Args[1]
				continue
			}
			bound, err := b.lower(cur.Args[0], byName, workers, depth+1)
			if err != nil {
				return Value{}, err
			}
			frames = append(frames, letFrame{saved: bindValue(b.env, name, bound)})
			cur = cur.Args[1]
		}
		result, err := b.lower(cur, byName, workers, depth+1)
		if err == nil {
			for i := len(frames) - 1; i >= 0; i-- {
				if frames[i].isLazy {
					if _, unused := b.lazyTensor[frames[i].lazyName]; unused {
						return Value{}, fmt.Errorf("backend: fused tensor %q was not consumed", frames[i].lazyName)
					}
				}
			}
		}
		return result, err
	case core.KPrim:
		if t.Name == "fneg" || floatPrimitives[t.Name].op != 0 {
			return b.lowerFloatPrim(t, byName, workers, depth)
		}
		if len(t.Args) != 2 {
			return Value{}, fmt.Errorf("backend: malformed primitive %q", t.Name)
		}
		op, ok := primitive(t.Name)
		if !ok {
			return Value{}, fmt.Errorf("backend: unsupported primitive %q", t.Name)
		}
		left, err := b.lower(t.Args[0], byName, workers, depth+1)
		if err != nil {
			return Value{}, err
		}
		right, err := b.lower(t.Args[1], byName, workers, depth+1)
		if err != nil {
			return Value{}, err
		}
		if left.Kind == Immediate && right.Kind == Immediate {
			// A constant operation that traps is emitted and traps
			// when it runs.
			if value, ok := foldPrimitive(op, left.Imm, right.Imm); ok {
				return immValue(value), nil
			}
		}
		if op == primPow {
			if right.Kind != Immediate || right.Imm > 63 {
				return Value{}, fmt.Errorf("backend: exponent must be a small immediate")
			}
			return b.power(left, right.Imm), nil
		}
		if op == primDiv || op == primMod {
			return b.divide(op.arithmetic(), left, right), nil
		}
		dst := b.newVReg()
		if op.isComparison() {
			b.emit(op.setcc(), dst, left, right)
			return dst, nil
		}
		b.emit(op.arithmetic(), dst, left, right)
		return dst, nil
	case core.KIf:
		if len(t.Args) != 3 {
			return Value{}, fmt.Errorf("backend: malformed conditional")
		}
		cond, err := b.lower(t.Args[0], byName, workers, depth+1)
		if err != nil {
			return Value{}, err
		}
		if cond.Kind == Immediate {
			if cond.Imm != 0 {
				return b.lower(t.Args[1], byName, workers, depth+1)
			}
			return b.lower(t.Args[2], byName, workers, depth+1)
		}
		return b.lowerBranch(t, cond, byName, workers, depth)
	case core.KMatch:
		if len(t.Args) != 1 || len(t.Cases) == 0 {
			return Value{}, fmt.Errorf("backend: malformed match")
		}
		scrut, err := b.lower(t.Args[0], byName, workers, depth+1)
		if err != nil {
			return Value{}, err
		}
		return b.lowerMatch(t, scrut, byName, workers, depth+1)
	case core.KApp:
		if len(t.Args) == 1 && t.Args[0].Kind == core.KVar {
			// An application to no arguments is its head: a nullary
			// function's call or constructor.
			return b.lower(t.Args[0], byName, workers, depth+1)
		}
		if len(t.Args) < 2 || t.Args[0].Kind != core.KVar {
			return Value{}, fmt.Errorf("backend: malformed application")
		}
		if name := t.Args[0].Name; b.data != nil && b.data.byCtor[name] != nil && byName[name] == nil {
			args := make([]Value, 0, len(t.Args)-1)
			for _, a := range t.Args[1:] {
				v, err := b.lower(a, byName, workers, depth+1)
				if err != nil {
					return Value{}, err
				}
				args = append(args, v)
			}
			return b.constructAt(t, name, args)
		}
		if f, ok := core.CFunctionTarget(t); ok {
			// The address of f's C-callable function (cffi.go).
			if workers[f] == "" {
				return Value{}, fmt.Errorf("backend: %s %s: no function %s", core.CFunctionBuiltin, f, f)
			}
			return b.funcAddr(cCallableName(workers[f])), nil
		}
		if cc := b.foreignCall(t.Args[0].Name); cc != nil {
			args := make([]Value, 0, len(t.Args)-1)
			for _, a := range t.Args[1:] {
				v, err := b.lower(a, byName, workers, depth+1)
				if err != nil {
					return Value{}, err
				}
				args = append(args, v)
			}
			return b.lowerCCall(t.Args[0].Name, cc, args, workers)
		}
		if name := t.Args[0].Name; core.IsBuiltin(name) && byName[name] == nil {
			lower := func(t *core.Term, depth int) (Value, error) { return b.lower(t, byName, workers, depth) }
			if tensorOps[name] > 0 {
				return b.lowerTensor(t, byName, lower, depth)
			}
			if name == "matrix_get" && len(t.Args) == 4 && b.isTensorTerm(t.Args[1], byName) {
				return b.lowerTensorPoint(t, byName, lower, depth)
			}
			args := make([]Value, 0, len(t.Args)-1)
			for _, a := range t.Args[1:] {
				v, err := b.lower(a, byName, workers, depth+1)
				if err != nil {
					return Value{}, err
				}
				args = append(args, v)
			}
			if name == "spawn" {
				// The thread runs the worker of apply%1.
				worker := workers[spawnTarget]
				if worker == "" {
					return Value{}, fmt.Errorf("backend: spawn without %s", spawnTarget)
				}
				task, err := b.lowerBuiltin(name, args)
				if err != nil {
					return Value{}, err
				}
				insts := b.current().Insts
				insts[len(insts)-1].Target = worker
				return task, nil
			}
			return b.lowerBuiltin(name, args)
		}
		if t.Args[0].Name == core.CallIndirectBuiltin {
			args := make([]Value, 0, len(t.Args)-1)
			for _, a := range t.Args[1:] {
				v, err := b.lower(a, byName, workers, depth+1)
				if err != nil {
					return Value{}, err
				}
				args = append(args, v)
			}
			return b.lowerCallIndirect(t.Args[0], args)
		}
		callee := workers[t.Args[0].Name]
		if callee == "" {
			return Value{}, fmt.Errorf("backend: call to unknown function %q", t.Args[0].Name)
		}
		args := make([]Value, 0, len(t.Args)-1)
		for _, a := range t.Args[1:] {
			v, err := b.lower(a, byName, workers, depth+1)
			if err != nil {
				return Value{}, err
			}
			args = append(args, v)
		}
		args, err := b.closureABIArgs(t.Args[0].Name, args, workers)
		if err != nil {
			return Value{}, err
		}
		dst := b.newVReg()
		b.emitCall(dst, callee, args)
		return dst, nil
	case core.KPerform:
		// session-lower: protocol operations on a session endpoint become
		// operations on the endpoint's channel buffer.
		if len(t.Args) >= 1 && isSessionEndpoint(t.Args[0]) {
			switch label := core.OperationName(t.Name); label {
			case "send", "select", "recv", "offer":
				args := make([]Value, 0, len(t.Args))
				for _, a := range t.Args {
					v, err := b.lower(a, byName, workers, depth+1)
					if err != nil {
						return Value{}, err
					}
					args = append(args, v)
				}
				return b.channelOp(label, args)
			}
		}
		// exn-to-join: the built-in throw leaves the program from a cold
		// block: an Int exits with the thrown value, a
		// String is written to standard error and exits with status 1. The
		// computation after it is unreachable, and no unwinding tables are
		// needed.
		// std::bpf's helpers (bpf_program.go).
		if core.OperationEffect(t.Name) == "Bpf" {
			return b.lowerBpf(t, func(a *core.Term) (Value, error) { return b.lower(a, byName, workers, depth+1) })
		}
		// The default handler of std::io's native Io effect.
		if core.OperationEffect(t.Name) == "Io" {
			args := make([]Value, 0, len(t.Args))
			for _, a := range t.Args {
				v, err := b.lower(a, byName, workers, depth+1)
				if err != nil {
					return Value{}, err
				}
				args = append(args, v)
			}
			return b.lowerIo(core.OperationName(t.Name), args)
		}
		if effectName(t.Name) == "throw" && len(t.Args) == 1 {
			v, err := b.lower(t.Args[0], byName, workers, depth+1)
			if err != nil {
				return Value{}, err
			}
			raise := b.addBlock("throw")
			b.fn.Blocks[b.blockIdx[raise]].Cold = true
			b.current().Term = Term{Kind: TermBranch, Then: raise}
			b.curIdx = b.blockIdx[raise]
			if isStringTerm(t.Args[0]) {
				b.programExit(immValue(uncaughtStringExitCode), v, b.stringLiteral("\n"))
			} else {
				b.programExit(v)
			}
			b.curIdx = b.blockIdx[b.addBlock("after_throw")]
			b.exnJoins++
			return immValue(0), nil
		}
		// core.LowerEffects compiled every handled operation away, so only
		// operations without a native lowering arrive here.
		return Value{}, fmt.Errorf("backend: operation %q has no native lowering", t.Name)
	case core.KAssume:
		return immValue(0), nil
	case core.KCast, core.KTick:
		// A cast and a tick (a cost annotation) are their operand.
		if len(t.Args) >= 1 {
			return b.lower(t.Args[0], byName, workers, depth+1)
		}
	case core.KAtomic:
		if len(t.Args) != 1 {
			break
		}
		// atom-linearize: an atomic section that touches shared memory is
		// bracketed by full fences; one whose arrays are all exclusively
		// owned (marked by the mid-end) needs none.
		fence := t.Text != core.AtomicExclusive && touchesMemory(t.Args[0])
		if fence {
			b.emit(OpFence, Value{}, Value{}, Value{})
			b.fences++
		} else if touchesMemory(t.Args[0]) {
			b.fencesElided++
		}
		v, err := b.lower(t.Args[0], byName, workers, depth+1)
		if err == nil && fence {
			b.emit(OpFence, Value{}, Value{}, Value{})
			b.fences++
		}
		return v, err
	case core.KGradeAnn:
		if len(t.Args) == 1 {
			return b.lower(t.Args[0], byName, workers, depth+1)
		}
	}
	return Value{}, fmt.Errorf("backend: unsupported CORE term %s %q", t.Kind, t.Name)
}

func (b *builder) lowerBranch(t *core.Term, cond Value, byName map[string]*core.Decl, workers map[string]string, depth int) (Value, error) {
	thenLabel := b.addBlock("then")
	elseLabel := b.addBlock("else")
	joinLabel := b.addBlock("join")
	b.current().Term = branchOn(b.current(), cond, thenLabel, elseLabel)
	for _, cold := range b.facts.ColdPaths {
		if cold == 0 {
			b.fn.Blocks[b.blockIdx[thenLabel]].Cold = true
		}
		if cold == 1 {
			b.fn.Blocks[b.blockIdx[elseLabel]].Cold = true
		}
	}
	// Each arm's lexical bindings are restored by lower before it returns.
	incoming := make([]PhiArg, 0, 2)
	for i, label := range []string{thenLabel, elseLabel} {
		b.curIdx = b.blockIdx[label]
		value, err := b.lower(t.Args[1+i], byName, workers, depth+1)
		if err != nil {
			return Value{}, err
		}
		incoming = append(incoming, PhiArg{Pred: b.current().Label, Value: value})
		b.current().Term = Term{Kind: TermBranch, Then: joinLabel}
	}
	b.curIdx = b.blockIdx[joinLabel]
	return b.phi(incoming), nil
}

// branchOn is the conditional branch on cond at the end of blk: a compare
// and branch on the comparison's operands when blk's last instruction is
// the comparison computing cond (the canonical loop test the vectorizer
// and the encoders' fused compare-and-jump expect), a test of cond against
// zero otherwise. The comparison itself stays for any other use of cond;
// dead-code elimination removes it when the branch was the only one.
func branchOn(blk *Block, cond Value, then, els string) Term {
	t := Term{Kind: TermIf, Cmp: CondNZ, A: cond, Then: then, Else: els}
	if n := len(blk.Insts); n > 0 && cond.Kind == VReg {
		if last := &blk.Insts[n-1]; last.Dst == cond && isSetOp(last.Op) {
			c, _ := CondOf(last.Op)
			t.Cmp, t.A, t.B = c, last.A, last.B
			if t.A.Kind == Immediate && t.B.Kind != Immediate {
				t.Cmp, t.A, t.B = c.Swapped(), last.B, last.A
			}
		}
	}
	return t
}

// lowerMatch materializes a decision chain: each case tests its pattern
// (constructor tags by representation, literals, nested fields) and falls
// to the next case on a mismatch; every arm flows into one join block
// whose phi selects the matched arm's value. Coverage checking makes the
// chain exhaustive for total functions; a partial function's unmatched
// value traps.
func (b *builder) lowerMatch(t *core.Term, scrut Value, byName map[string]*core.Decl, workers map[string]string, depth int) (Value, error) {
	if v, ok := b.lookupTable(t, scrut); ok {
		return v, nil
	}
	joinLabel := b.addBlock("match_join")
	incoming := make([]PhiArg, 0, len(t.Cases))
	for _, c := range t.Cases {
		if c == nil || c.Pattern == nil {
			return Value{}, fmt.Errorf("backend: malformed match case")
		}
		next := b.addBlock("match_next")
		mark := len(b.patternBindings)
		if err := b.matchPattern(c.Pattern, scrut, next); err != nil {
			b.restorePatternBindings(mark)
			return Value{}, err
		}
		cells := b.enterArm(t, c, scrut)
		value, err := b.lower(c.Body, byName, workers, depth+1)
		b.leaveArm(cells)
		b.restorePatternBindings(mark)
		if err != nil {
			return Value{}, err
		}
		incoming = append(incoming, PhiArg{Pred: b.current().Label, Value: value})
		b.current().Term = Term{Kind: TermBranch, Then: joinLabel}
		b.curIdx = b.blockIdx[next]
	}
	b.fn.Blocks[b.curIdx].Cold = true
	b.current().Term = Term{Kind: TermExit, Value: immValue(trapExitCode)}
	b.curIdx = b.blockIdx[joinLabel]
	if len(incoming) == 0 {
		return Value{}, fmt.Errorf("backend: match has no cases")
	}
	return b.phi(incoming), nil
}

// Thresholds of lookupTable: at least minTableCases literal arms, whose
// keys fill at least 2/5 of the table (LLVM's SimplifyCFG uses the same).
const minTableCases = 4

// lookupTable lowers a match of an Int against integer literals, every
// arm a constant word (constValue) and the last arm a default, to one load from a
// constant table indexed by the scrutinee (keys the match does not list
// hold the default), guarded by a range test that yields the default: the
// switch-to-lookup-table transformation. A chain of k comparisons becomes
// two comparisons and a load, which is what makes tables written as
// matches (std::float's powers of ten) cost O(1). eBPF has no constant
// pool, so its matches stay comparisons.
func (b *builder) lookupTable(t *core.Term, scrut Value) (Value, bool) {
	n := len(t.Cases) - 1
	if n < minTableCases || b.target == BPF || b.data == nil {
		return Value{}, false
	}
	intLit := func(body *core.Term) (uint64, bool) { return constValue(body, Facts{}, nil, 0) }
	last := t.Cases[n]
	if last == nil || last.Pattern == nil || (last.Pattern.Kind != core.PatWildcard && last.Pattern.Kind != core.PatVar) {
		return Value{}, false
	}
	def, ok := intLit(last.Body)
	if !ok {
		return Value{}, false
	}
	values := make(map[int64]uint64, n)
	lo, hi := int64(math.MaxInt64), int64(math.MinInt64)
	for _, c := range t.Cases[:n] {
		if c == nil || c.Pattern == nil || c.Pattern.Kind != core.PatLiteral {
			return Value{}, false
		}
		key, err := strconv.ParseInt(c.Pattern.Lit, 0, 64)
		if err != nil {
			return Value{}, false // true, false, () or a non-Int literal
		}
		v, ok := intLit(c.Body)
		if !ok {
			return Value{}, false
		}
		if _, dup := values[key]; !dup {
			values[key] = v // the first arm of a repeated key wins
		}
		lo, hi = min(lo, key), max(hi, key)
	}
	span := uint64(hi) - uint64(lo) + 1
	if span > uint64(len(values))*5/2 {
		return Value{}, false
	}
	words := make([]uint64, span)
	for i := range words {
		words[i] = def
	}
	for key, v := range values {
		words[uint64(key)-uint64(lo)] = v
	}
	index := scrut
	if lo != 0 {
		index = b.newVReg()
		b.emit(OpSub, index, scrut, immValue(uint64(lo)))
	}
	inRange, above, load, join := b.addBlock("table_low"), b.addBlock("table_high"), b.addBlock("table_load"), b.addBlock("table_join")
	b.current().Term = Term{Kind: TermIf, Cmp: CondGe, A: scrut, B: immValue(uint64(lo)), Then: inRange, Else: above}
	b.curIdx = b.blockIdx[inRange]
	b.current().Term = Term{Kind: TermIf, Cmp: CondLe, A: scrut, B: immValue(uint64(hi)), Then: load, Else: above}
	b.curIdx = b.blockIdx[above]
	b.current().Term = Term{Kind: TermBranch, Then: join}
	b.curIdx = b.blockIdx[load]
	table := b.newVReg()
	b.current().Insts = append(b.current().Insts, Inst{Op: OpDataAddr, Dst: table, Target: b.data.rodata.wordsSymbol(words)})
	word := b.newVReg()
	b.emit(OpLoad, word, table, index)
	b.current().Term = Term{Kind: TermBranch, Then: join}
	b.curIdx = b.blockIdx[join]
	return b.phi([]PhiArg{{Pred: load, Value: word}, {Pred: above, Value: immValue(def)}}), true
}

// power computes base**exp for a constant exponent by left-to-right binary
// exponentiation: floor(log2 exp) squarings and popcount(exp)-1 multiplies.
// Every intermediate is base**j for some j ≤ exp, so checking each
// multiply traps exactly when the power overflows.
func (b *builder) power(base Value, exp uint64) Value {
	if exp == 0 {
		return immValue(1)
	}
	result := base
	for bit := 62 - bits.LeadingZeros64(exp); bit >= 0; bit-- {
		sq := b.newVReg()
		b.emit(OpMulChecked, sq, result, result)
		result = sq
		if exp&(1<<uint(bit)) != 0 {
			next := b.newVReg()
			b.emit(OpMulChecked, next, result, base)
			result = next
		}
	}
	return result
}

// divide lowers the source language's / (op OpDiv) and % (OpMod) of a by
// d so that the machine division never faults: a zero divisor exits with
// divZeroExitCode, and a divisor of -1 negates with a checked subtraction
// (MinInt / -1 exits with overflowExitCode) or yields 0. A constant
// divisor other than 0 and -1 needs no guard; constant guards fold.
func (b *builder) divide(op Opcode, a, d Value) Value {
	dst := b.newVReg()
	if safeDivisor(d) {
		b.emit(op, dst, a, d)
		return dst
	}
	b.trapUnlessCode(CondNe, d, immValue(0), "div_zero", divZeroExitCode)
	neg := b.addBlock("div_neg")
	by := b.addBlock("div_by")
	join := b.addBlock("div_join")
	b.current().Term = Term{Kind: TermIf, Cmp: CondEq, A: d, B: immValue(^uint64(0)), Then: neg, Else: by}
	b.curIdx = b.blockIdx[neg]
	negated := immValue(0)
	if op == OpDiv {
		negated = b.newVReg()
		b.emit(OpSubChecked, negated, immValue(0), a)
	}
	b.current().Term = Term{Kind: TermBranch, Then: join}
	b.curIdx = b.blockIdx[by]
	b.emit(op, dst, a, d)
	b.current().Term = Term{Kind: TermBranch, Then: join}
	b.curIdx = b.blockIdx[join]
	return b.phi([]PhiArg{{Pred: neg, Value: negated}, {Pred: by, Value: dst}})
}

type primitiveKind uint8

const (
	primAdd primitiveKind = iota
	primSub
	primMul
	primDiv
	primMod
	primAnd
	primOr
	primXor
	primShl
	primShr
	primPow
	primAddWrap
	primSubWrap
	primMulWrap
	primDivUnchecked
	primModUnchecked
	primEq
	primNe
	primLt
	primLe
	primGt
	primGe
)

func (p primitiveKind) isComparison() bool { return p >= primEq }

func (p primitiveKind) arithmetic() Opcode {
	switch p {
	case primAdd:
		return OpAddChecked
	case primSub:
		return OpSubChecked
	case primMul:
		return OpMulChecked
	case primAddWrap:
		return OpAdd
	case primSubWrap:
		return OpSub
	case primDiv, primDivUnchecked:
		return OpDiv
	case primMod, primModUnchecked:
		return OpMod
	case primAnd:
		return OpAnd
	case primOr:
		return OpOr
	case primXor:
		return OpXor
	case primShl:
		return OpShl
	case primShr:
		return OpSar
	default:
		return OpMul
	}
}

func (p primitiveKind) setcc() Opcode {
	switch p {
	case primEq:
		return OpSetEq
	case primNe:
		return OpSetNe
	case primLt:
		return OpSetLt
	case primLe:
		return OpSetLe
	case primGt:
		return OpSetGt
	default:
		return OpSetGe
	}
}

// floatPrimitive is the opcode of a binary64 primitive (core.FloatPrim);
// fgt and fge are flt and fle with swapped operands.
type floatPrimitive struct {
	op   Opcode
	swap bool
}

var floatPrimitives = map[string]floatPrimitive{
	"fadd": {OpFAdd, false}, "fsub": {OpFSub, false}, "fmul": {OpFMul, false}, "fdiv": {OpFDiv, false},
	"feq": {OpFEq, false}, "fne": {OpFNe, false}, "flt": {OpFLt, false}, "fle": {OpFLe, false},
	"fgt": {OpFLt, true}, "fge": {OpFLe, true},
}

// lowerFloatPrim lowers a binary64 primitive. Negation flips the sign bit,
// exactly as IEEE-754 negate does (also for zeros and NaNs).
func (b *builder) lowerFloatPrim(t *core.Term, byName map[string]*core.Decl, workers map[string]string, depth int) (Value, error) {
	args := make([]Value, len(t.Args))
	for i, a := range t.Args {
		v, err := b.lower(a, byName, workers, depth+1)
		if err != nil {
			return Value{}, err
		}
		args[i] = v
	}
	dst := b.newVReg()
	if t.Name == "fneg" {
		if len(args) != 1 {
			return Value{}, fmt.Errorf("backend: malformed primitive %q", t.Name)
		}
		b.emit(OpXor, dst, args[0], immValue(1<<63))
		return dst, nil
	}
	if len(args) != 2 {
		return Value{}, fmt.Errorf("backend: malformed primitive %q", t.Name)
	}
	p := floatPrimitives[t.Name]
	if p.swap {
		args[0], args[1] = args[1], args[0]
	}
	b.emit(p.op, dst, args[0], args[1])
	return dst, nil
}

func primitive(name string) (primitiveKind, bool) {
	switch name {
	case "+", "add":
		return primAdd, true
	case "-", "sub":
		return primSub, true
	case "*", "mul":
		return primMul, true
	case "/", "div":
		return primDiv, true
	case "%", "mod":
		return primMod, true
	case "&", "and", "&&", "∧":
		return primAnd, true
	case "|", "or", "||", "∨":
		return primOr, true
	case "^", "xor":
		return primXor, true
	case "<<", "shl":
		return primShl, true
	case ">>", "shr":
		return primShr, true
	case "**", "pow":
		return primPow, true
	case core.PrimAddWrap:
		return primAddWrap, true
	case core.PrimSubWrap:
		return primSubWrap, true
	case core.PrimMulWrap:
		return primMulWrap, true
	case core.DivUnchecked:
		return primDivUnchecked, true
	case core.ModUnchecked:
		return primModUnchecked, true
	case "=", "==", "≡", "eq":
		return primEq, true
	case "≠", "!=", "ne":
		return primNe, true
	case "<", "lt":
		return primLt, true
	case "≤", "<=", "le":
		return primLe, true
	case ">", "gt":
		return primGt, true
	case "≥", ">=", "ge":
		return primGe, true
	default:
		return 0, false
	}
}

// EvalPrimitive evaluates the CORE integer primitive name on constants
// with exactly the semantics of native code (choices.md C1); ok is false
// for an unknown primitive and for one that traps when it runs.
func EvalPrimitive(name string, a, b uint64) (uint64, bool) {
	op, ok := primitive(name)
	if !ok {
		return 0, false
	}
	return foldPrimitive(op, a, b)
}

// foldPrimitive evaluates a primitive on constants. It declines when the
// operation traps (checked overflow, a zero divisor, MinInt / -1, a
// negative exponent), so the trap happens at run time.
func foldPrimitive(op primitiveKind, a, b uint64) (uint64, bool) {
	switch op {
	case primAdd:
		return evalOp(OpAddChecked, a, b)
	case primSub:
		return evalOp(OpSubChecked, a, b)
	case primMul:
		return evalOp(OpMulChecked, a, b)
	case primAddWrap:
		return a + b, true
	case primSubWrap:
		return a - b, true
	case primMulWrap:
		return a * b, true
	case primDiv, primDivUnchecked:
		return evalOp(OpDiv, a, b)
	case primMod, primModUnchecked:
		return evalOp(OpMod, a, b)
	case primPow:
		if int64(b) < 0 {
			return 0, false
		}
		result, base := uint64(1), a
		for exp := b; exp > 0; exp >>= 1 {
			var ok bool
			if exp&1 != 0 {
				if result, ok = evalOp(OpMulChecked, result, base); !ok {
					return 0, false
				}
			}
			if exp > 1 {
				if base, ok = evalOp(OpMulChecked, base, base); !ok {
					return 0, false
				}
			}
		}
		return result, true
	case primAnd:
		return a & b, true
	case primOr:
		return a | b, true
	case primXor:
		return a ^ b, true
	case primShl:
		if b >= 64 {
			return 0, false
		}
		return a << b, true
	case primShr:
		if b >= 64 {
			return 0, false
		}
		return uint64(int64(a) >> b), true
	case primEq:
		if a == b {
			return 1, true
		}
		return 0, true
	case primNe:
		if a != b {
			return 1, true
		}
		return 0, true
	case primLt:
		if int64(a) < int64(b) {
			return 1, true
		}
		return 0, true
	case primLe:
		if int64(a) <= int64(b) {
			return 1, true
		}
		return 0, true
	case primGt:
		if int64(a) > int64(b) {
			return 1, true
		}
		return 0, true
	case primGe:
		if int64(a) >= int64(b) {
			return 1, true
		}
		return 0, true
	}
	return 0, false
}

func effectName(name string) string {
	if i := strings.Index(name, "("); i >= 0 {
		return name[:i]
	}
	return name
}

func canonicalEffectLabel(name string) string {
	label := effectName(name)
	if i := strings.IndexAny(label, "<:"); i >= 0 {
		label = label[:i]
	}
	return strings.ToLower(strings.TrimSpace(label))
}

// effectsFromTerm recovers the effective row of a declaration when the decoded
// declaration node lacks its effect summary. It unions subterm rows, which is
// conservative for handled effects and exact for perform sites.
func effectsFromTerm(root *core.Term) ([]string, bool) {
	labels := map[string]bool{}
	open := false
	var walk func(*core.Term)
	walk = func(t *core.Term) {
		if t == nil {
			return
		}
		for _, label := range t.Effect.Labels {
			labels[label] = true
		}
		if t.Effect.Tail != "" {
			open = true
		}
		for _, arg := range t.Args {
			walk(arg)
		}
		for _, c := range t.Cases {
			if c != nil {
				walk(c.Body)
			}
		}
		for _, b := range t.Binds {
			if b != nil {
				walk(b.Type)
			}
		}
	}
	walk(root)
	out := make([]string, 0, len(labels))
	for label := range labels {
		out = append(out, label)
	}
	sort.Strings(out)
	return out, open
}

func constValue(t *core.Term, facts Facts, env map[string]uint64, depth int) (uint64, bool) {
	if t == nil || depth > maxLowerDepth {
		return 0, false
	}
	switch t.Kind {
	case core.KLit:
		switch t.Name {
		case "int", "nat":
			return t.Value, true
		case "bool":
			if strings.EqualFold(t.Text, "true") || (t.Text == "" && t.Value != 0) {
				return 1, true
			}
			return 0, true
		}
	case core.KVar:
		v, ok := env[t.Name]
		return v, ok
	case core.KUnit:
		return 0, true
	case core.KPrim:
		if len(t.Args) != 2 {
			return 0, false
		}
		op, ok := primitive(t.Name)
		if !ok {
			return 0, false
		}
		left, ok := constValue(t.Args[0], facts, env, depth+1)
		if !ok {
			return 0, false
		}
		right, ok := constValue(t.Args[1], facts, env, depth+1)
		if !ok {
			return 0, false
		}
		return foldPrimitive(op, left, right)
	case core.KIf:
		if len(t.Args) != 3 {
			return 0, false
		}
		cond, ok := constValue(t.Args[0], facts, env, depth+1)
		if !ok {
			return 0, false
		}
		if cond != 0 {
			return constValue(t.Args[1], facts, env, depth+1)
		}
		return constValue(t.Args[2], facts, env, depth+1)
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 || t.Binds[0] == nil {
			return 0, false
		}
		value, ok := constValue(t.Args[0], facts, env, depth+1)
		if !ok {
			return 0, false
		}
		if env == nil {
			env = make(map[string]uint64)
		}
		saved := bindValue(env, t.Binds[0].Name, value)
		result, ok := constValue(t.Args[1], facts, env, depth+1)
		saved.restore(env)
		return result, ok
	case core.KCast, core.KAssume, core.KGradeAnn, core.KTick, core.KAtomic:
		if len(t.Args) == 1 {
			return constValue(t.Args[0], facts, env, depth+1)
		}
	}
	return 0, false
}

// collectCalls records the worker names reachable from t.
func collectCalls(t *core.Term, out, refs *[]string) {
	if t == nil {
		return
	}
	if t.Kind == core.KVar {
		*refs = append(*refs, t.Name)
	}
	if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
		*out = append(*out, t.Args[0].Name)
		if t.Args[0].Name == "spawn" {
			*out = append(*out, spawnTarget) // the spawned thread runs it
		}
	}
	for _, arg := range t.Args {
		collectCalls(arg, out, refs)
	}
	for _, c := range t.Cases {
		if c != nil {
			collectCalls(c.Body, out, refs)
		}
	}
}

// uncaughtStringExitCode is the exit status of a String exception no
// handler catches; its message and a newline go to standard error.
const uncaughtStringExitCode = 1

// isStringTerm reports whether t elaborated to a String.
func isStringTerm(t *core.Term) bool {
	if t.Kind == core.KLit {
		return t.Name == "string"
	}
	return t.Type != nil && t.Type.Kind == core.KCon && t.Type.Name == "String"
}

// trapExitCode is the exit status of a failed bounds check (EX_SOFTWARE).
const trapExitCode = 70

// trapUnless continues in a fresh block when a cmp b holds and exits with
// trapExitCode otherwise.
func (b *builder) trapUnless(cmp Cond, a, x Value, what string) {
	ok := b.addBlock(what + "_ok")
	trap := b.addBlock(what + "_trap")
	b.fn.Blocks[b.blockIdx[trap]].Cold = true
	b.fn.Blocks[b.blockIdx[trap]].Term = Term{Kind: TermExit, Value: immValue(trapExitCode)}
	b.current().Term = Term{Kind: TermIf, Cmp: cmp, A: a, B: x, Then: ok, Else: trap}
	b.curIdx = b.blockIdx[ok]
}

// boundsCheck traps unless 0 ≤ i < length(arr).
func (b *builder) boundsCheck(arr, i Value) {
	n := b.newVReg()
	b.emit(OpLoad, n, arr, immValue(^uint64(0)))
	b.trapUnless(CondGe, i, immValue(0), "bounds_lo")
	b.trapUnless(CondLt, i, n, "bounds_hi")
}

// countedLoop emits for k in [0, n): body(k), leaving the builder after
// the loop.
func (b *builder) countedLoop(n Value, body func(k Value)) {
	pre := b.current().Label
	head := b.addBlock("loop_head")
	bodyLabel := b.addBlock("loop_body")
	exit := b.addBlock("loop_exit")
	k, next := b.newVReg(), b.newVReg()
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.curIdx = b.blockIdx[head]
	b.current().Insts = append(b.current().Insts, Inst{Op: OpPhi, Dst: k, Phi: []PhiArg{{Pred: pre, Value: immValue(0)}}})
	b.current().Term = Term{Kind: TermIf, Cmp: CondLt, A: k, B: n, Then: bodyLabel, Else: exit}
	b.curIdx = b.blockIdx[bodyLabel]
	body(k)
	b.emit(OpAdd, next, k, immValue(1))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}
	h := &b.fn.Blocks[b.blockIdx[head]].Insts[0]
	h.Phi = append(h.Phi, PhiArg{Pred: latch, Value: next})
	b.curIdx = b.blockIdx[exit]
}

// countedLoopAcc is countedLoop carrying an accumulator: it starts at
// init, body maps (k, acc) to the next accumulator, and the result is the
// accumulator after the last iteration.
func (b *builder) countedLoopAcc(n, init Value, body func(k, acc Value) Value) Value {
	pre := b.current().Label
	head := b.addBlock("loop_head")
	bodyLabel := b.addBlock("loop_body")
	exit := b.addBlock("loop_exit")
	k, acc, next := b.newVReg(), b.newVReg(), b.newVReg()
	b.current().Term = Term{Kind: TermBranch, Then: head}
	b.curIdx = b.blockIdx[head]
	b.current().Insts = append(b.current().Insts,
		Inst{Op: OpPhi, Dst: k, Phi: []PhiArg{{Pred: pre, Value: immValue(0)}}},
		Inst{Op: OpPhi, Dst: acc, Phi: []PhiArg{{Pred: pre, Value: init}}})
	b.current().Term = Term{Kind: TermIf, Cmp: CondLt, A: k, B: n, Then: bodyLabel, Else: exit}
	b.curIdx = b.blockIdx[bodyLabel]
	accNext := body(k, acc)
	b.emit(OpAdd, next, k, immValue(1))
	latch := b.current().Label
	b.current().Term = Term{Kind: TermBranch, Then: head}
	hb := &b.fn.Blocks[b.blockIdx[head]]
	hb.Insts[0].Phi = append(hb.Insts[0].Phi, PhiArg{Pred: latch, Value: next})
	hb.Insts[1].Phi = append(hb.Insts[1].Phi, PhiArg{Pred: latch, Value: accNext})
	b.curIdx = b.blockIdx[exit]
	return acc
}

// newArray allocates n copies of x behind a length header and returns the
// address of element 0.
func (b *builder) newArray(n, x Value) Value {
	arr := b.allocArray(n)
	b.countedLoop(n, func(k Value) {
		b.emit(OpStore, Value{}, arr, k).C = x
	})
	return arr
}

// resizeArray is array_resize a n x: n elements, the first min(n, len a)
// copied from a, the rest x.
func (b *builder) resizeArray(a, n, x Value) Value {
	arr := b.allocArray(n)
	old := b.newVReg()
	b.emit(OpLoad, old, a, immValue(^uint64(0)))
	keep := b.choose(CondLt, n, old, n, old)
	b.countedLoop(keep, func(k Value) {
		v := b.newVReg()
		b.emit(OpLoad, v, a, k)
		b.emit(OpStore, Value{}, arr, k).C = v
	})
	rest := b.newVReg()
	b.emit(OpSub, rest, n, keep)
	b.countedLoop(rest, func(k Value) {
		at := b.newVReg()
		b.emit(OpAdd, at, keep, k)
		b.emit(OpStore, Value{}, arr, at).C = x
	})
	return arr
}

// allocArray allocates n uninitialized elements behind a length header
// and returns the address of element 0; the caller stores every element.
func (b *builder) allocArray(n Value) Value {
	b.trapUnless(CondGe, n, immValue(0), "length")
	words := b.newVReg()
	b.emit(OpAdd, words, n, immValue(1))
	block := b.newVReg()
	b.emit(OpAlloc, block, words, Value{})
	b.emit(OpStore, Value{}, block, immValue(0)).C = n
	arr := b.newVReg()
	b.emit(OpAdd, arr, block, immValue(8))
	return arr
}

// lowerBuiltin lowers the array primitives (see core/builtins.go). Checked
// accesses trap out of bounds; the %unchecked forms carry a bounds proof
// from the mid-end; %inplace updates the array the caller no longer uses.
func (b *builder) lowerBuiltin(name string, args []Value) (Value, error) {
	if a, ok := core.MMIOBuiltin(name); ok {
		return b.lowerMMIO(name, a, args)
	}
	want := map[string]int{"array_new": 2, "array_len": 1, "array_get": 2, core.ArrayGetUnchecked: 2, core.ArrayGetLast: 2, core.ArrayGetLastUnchecked: 2,
		"print_int": 1, "channel_new": 1, "channel_peer": 1,
		"float_of_int": 1, "int_of_float": 1, "float_sqrt": 1, "float_bits": 1, "float_from_bits": 1,
		"popcount": 1, "clz": 1, "ctz": 1, "mulhi": 2, "umulhi": 2, "sbi_call": 5, "sbi_value": 5,
		"string_len": 1, "string_byte": 2, "string_concat": 2, "string_slice": 3, "string_eq": 2, "string_of_bytes": 3,
		"char_code": 1, "char_of_code": 1,
		"print_string": 1,
		"shared_new":   1, "atomic_get": 2, "atomic_set": 3, "atomic_add": 3, "atomic_cas": 4, "spawn": 2, "join": 1,
		"array_set": 3, core.ArraySetUnchecked: 3, core.ArraySetInPlace: 3, core.ArraySetInPlaceUnchecked: 3,
		"matrix_new": 2, "matrix_rows": 1, "matrix_cols": 1, "matrix_get": 3, "matrix_set": 4,
		"array_prefetch": 2, "numa_bind": 2, "generation_check": 3, "array_resize": 3}[name]
	if len(args) != want {
		return Value{}, fmt.Errorf("backend: %s takes %d arguments, got %d", name, want, len(args))
	}
	if v, ok := b.lowerString(name, args); ok {
		return v, nil
	}
	if v, ok := b.lowerConcurrency(name, args); ok {
		return v, nil
	}
	if v, ok := b.lowerMatrix(name, args); ok {
		return v, nil
	}
	switch name {
	case "float_bits", "float_from_bits":
		return args[0], nil // a Float is its bit pattern
	case "float_of_int", "int_of_float", "float_sqrt", "popcount", "clz", "ctz":
		op := map[string]Opcode{"float_of_int": OpIntToFloat, "int_of_float": OpFloatToInt, "float_sqrt": OpFSqrt,
			"popcount": OpPopcnt, "clz": OpClz, "ctz": OpCtz}[name]
		dst := b.newVReg()
		b.emit(op, dst, args[0], Value{})
		return dst, nil
	case "mulhi", "umulhi":
		op := map[string]Opcode{"mulhi": OpMulHi, "umulhi": OpUMulHi}[name]
		dst := b.newVReg()
		b.emit(op, dst, args[0], args[1])
		return dst, nil
	case "sbi_call", "sbi_value":
		// The startup object's ecall (freestanding.go); the capability
		// argument was erased.
		dst := b.newVReg()
		b.emitCall(dst, map[string]string{"sbi_call": rtSBICall, "sbi_value": rtSBIValue}[name], args)
		return dst, nil
	case "print_int":
		// The decimal value and a newline on standard output.
		b.emitCall(b.newVReg(), rtWriteInt, []Value{immValue(1), args[0], immValue(1)})
		return args[0], nil
	case "channel_new":
		// [head, tail, capacity, messages…]
		b.trapUnless(CondGt, args[0], immValue(0), "capacity")
		words := b.newVReg()
		b.emit(OpAdd, words, args[0], immValue(3))
		c := b.newVReg()
		b.emit(OpAlloc, c, words, Value{})
		b.emit(OpStore, Value{}, c, immValue(0)).C = immValue(0)
		b.emit(OpStore, Value{}, c, immValue(1)).C = immValue(0)
		b.emit(OpStore, Value{}, c, immValue(2)).C = args[0]
		return c, nil
	case "channel_peer":
		return args[0], nil
	case "array_new":
		return b.newArray(args[0], args[1]), nil
	case "array_resize":
		return b.resizeArray(args[0], args[1], args[2]), nil
	case "array_prefetch":
		b.emit(OpPrefetch, Value{}, args[0], args[1])
		return immValue(0), nil
	case "generation_check":
		b.trapUnlessCode(CondEq, args[0], args[1], "generation", generationExitCode)
		return args[2], nil
	case "numa_bind":
		b.numaBind(args[0], args[1])
		return immValue(0), nil
	case "array_len":
		n := b.newVReg()
		b.emit(OpLoad, n, args[0], immValue(^uint64(0)))
		return n, nil
	case "array_get", core.ArrayGetUnchecked, core.ArrayGetLast, core.ArrayGetLastUnchecked:
		if name != core.ArrayGetUnchecked && name != core.ArrayGetLastUnchecked {
			b.boundsCheck(args[0], args[1])
		}
		v := b.newVReg()
		b.emit(OpLoad, v, args[0], args[1])
		if name == core.ArrayGetLast || name == core.ArrayGetLastUnchecked {
			b.freeIfTop(args[0])
		}
		return v, nil
	case core.ArraySetInPlace, core.ArraySetInPlaceUnchecked:
		if name == core.ArraySetInPlace {
			b.boundsCheck(args[0], args[1])
		}
		b.emit(OpStore, Value{}, args[0], args[1]).C = args[2]
		return args[0], nil
	}
	// array_set: a fresh copy with one element replaced.
	src := args[0]
	if name == "array_set" {
		b.boundsCheck(src, args[1])
	}
	n := b.newVReg()
	b.emit(OpLoad, n, src, immValue(^uint64(0)))
	dst := b.allocArray(n)
	b.countedLoop(n, func(k Value) {
		v := b.newVReg()
		b.emit(OpLoad, v, src, k)
		b.emit(OpStore, Value{}, dst, k).C = v
	})
	b.emit(OpStore, Value{}, dst, args[1]).C = args[2]
	return dst, nil
}

// freeIfTop releases array arr when it is the most recent allocation —
// LIFO reuse of the arena at a linear array's last use (lifetime-place).
func (b *builder) freeIfTop(arr Value) {
	b.emit(OpFreeTop, Value{}, arr, Value{})
	b.arraysFreed++
}

// isSessionEndpoint reports whether t is typed by a session type.
func isSessionEndpoint(t *core.Term) bool {
	ty := t.Type
	if ty != nil && ty.Kind == core.KComputation && len(ty.Args) > 0 {
		ty = ty.Args[0]
	}
	return ty != nil && ty.Kind == core.KSess
}

// touchesMemory reports whether a term reads or writes arrays.
func touchesMemory(t *core.Term) bool {
	if t == nil {
		return false
	}
	if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar && strings.HasPrefix(t.Args[0].Name, "array_") {
		return true
	}
	for _, a := range t.Args {
		if touchesMemory(a) {
			return true
		}
	}
	for _, c := range t.Cases {
		if touchesMemory(c.Body) {
			return true
		}
	}
	return false
}

// channelOp enqueues (send/select) or dequeues (recv/offer) on a channel
// [head, tail, capacity, messages…]. A sequential program that sends into
// a full buffer or receives from an empty one could never continue: it
// traps (72 full, 73 empty — a deadlock).
func (b *builder) channelOp(label string, args []Value) (Value, error) {
	c := args[0]
	head, tail, capacity := b.newVReg(), b.newVReg(), b.newVReg()
	b.emit(OpLoad, head, c, immValue(0))
	b.emit(OpLoad, tail, c, immValue(1))
	b.emit(OpLoad, capacity, c, immValue(2))
	b.sessionOps++
	slot := func(i Value) Value {
		r, at := b.newVReg(), b.newVReg()
		b.emit(OpMod, r, i, capacity)
		b.emit(OpAdd, at, r, immValue(3))
		return at
	}
	if label == "send" || label == "select" {
		if len(args) != 2 {
			return Value{}, fmt.Errorf("backend: %s takes an endpoint and a message", label)
		}
		used := b.newVReg()
		b.emit(OpSub, used, tail, head)
		b.trapUnlessCode(CondLt, used, capacity, "channel_full", 72)
		b.emit(OpStore, Value{}, c, slot(tail)).C = args[1]
		next := b.newVReg()
		b.emit(OpAdd, next, tail, immValue(1))
		b.emit(OpStore, Value{}, c, immValue(1)).C = next
		return args[1], nil
	}
	b.trapUnlessCode(CondNe, head, tail, "channel_empty", 73)
	v := b.newVReg()
	b.emit(OpLoad, v, c, slot(head))
	next := b.newVReg()
	b.emit(OpAdd, next, head, immValue(1))
	b.emit(OpStore, Value{}, c, immValue(0)).C = next
	return v, nil
}

// trapUnlessCode is trapUnless with an explicit exit status.
func (b *builder) trapUnlessCode(cmp Cond, a, x Value, what string, code uint64) {
	ok := b.addBlock(what + "_ok")
	trap := b.addBlock(what + "_trap")
	b.fn.Blocks[b.blockIdx[trap]].Cold = true
	b.fn.Blocks[b.blockIdx[trap]].Term = Term{Kind: TermExit, Value: immValue(code)}
	b.current().Term = Term{Kind: TermIf, Cmp: cmp, A: a, B: x, Then: ok, Else: trap}
	b.curIdx = b.blockIdx[ok]
}
