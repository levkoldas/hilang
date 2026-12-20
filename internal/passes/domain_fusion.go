package passes

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/fusion"
	"hilang/internal/domains/weakmem"
)

var fusionDomain = domainTable{
	location: "internal/domains/fusion",
	subject:  "fusable pipeline, @[incr], @[grad] or @[sfi] function, matrix expression, CRDT, @[litmus] test or contract",
	effects:  []string{"Crdt"},
	passes: map[string]domainPass{
		"stream-fuse": {class: Transform, run: fuseRun(false)},
		"vector-fuse": {class: Transform, run: fuseRun(true)},
		"incr-name": {class: Transform, run: fusionTransform(fusion.Memoize, func(m fusion.Memoized) any {
			return map[string]any{"decl": m.Decl, "memo": m.Function, "names": m.Names}
		})},
		"ad-lower": {class: Transform, run: fusionTransform(fusion.Differentiate, func(g fusion.Grad) any {
			return map[string]any{"decl": g.Decl, "derivative": g.Function, "params": g.Params, "finite_difference_checks": g.Checked}
		})},
		"sfi-lower": {class: Transform, run: fusionTransform(fusion.Sandbox, func(s fusion.Sandboxed) any {
			return map[string]any{"decl": s.Decl, "guarded": s.Guarded}
		})},
		"tensor-lower": {class: Transform, run: fusionTransform(fusion.LowerTensors, func(l fusion.Lowered) any {
			return map[string]any{"decl": l.Decl, "loop_nest": l.Function, "products": l.Products}
		})},
		"crdt-law-check":           {class: Check, run: crdtLawCheck},
		"memory-model-check":       {class: Check, run: litmusRun(litmusModels)},
		"litmus-gen":               {class: Artifact, run: litmusRun(litmusText)},
		"contract-boundary-insert": {class: Report, run: contractBoundaries},
		"blame-track":              {class: Report, run: blameTrack},
	},
	emitters: map[string]domainEmitter{"litmus": emitLitmus},
}

// fusionTransform runs a fusion rewrite and records what it rewrote.
func fusionTransform[T any](rewrite func(*domains.View) (*core.ModuleData, []T, error), record func(T) any) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, xs, err := rewrite(v)
		if err != nil || len(xs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		r := make([]any, len(xs))
		for i, x := range xs {
			r[i] = record(x)
		}
		return domainOutcome{artifact: r, module: out}, true, nil
	}
}

// fuseRun fuses the module's std::list pipelines (vector: std::vector
// pipelines) into generated loops.
func fuseRun(vector bool) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		out, ps, err := fusion.Fuse(v, vector)
		if err != nil || len(ps) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, len(ps))
		for i, p := range ps {
			record[i] = map[string]any{"decl": p.Decl, "stages": p.Stages, "consumer": p.Consumer, "loop": p.Function}
		}
		return domainOutcome{artifact: record, module: out}, true, nil
	}
}

// crdtLawCheck checks the library CRDTs a module names and the merge
// functions it writes in HILANG.
func crdtLawCheck(v *domains.View) (domainOutcome, bool, error) {
	cs, err := fusion.CRDTs(v)
	if err != nil {
		return domainOutcome{}, true, err
	}
	ms, err := fusion.Merges(v)
	if err != nil {
		return domainOutcome{}, true, err
	}
	var record []any
	for _, c := range cs {
		n, err := c.Check()
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": c.Decl, "crdt": c.Kind, "laws_checked": n})
	}
	for _, m := range ms {
		n, err := m.CheckMerge(v)
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": m.Decl, "merge": m.Fn, "laws_checked": n})
	}
	return domainOutcome{artifact: record}, len(record) > 0, nil
}

// litmusModels checks the compiled threads under both presentations of
// x86-TSO: the operational store-buffer machine and the axiomatic model
// must give the same outcomes, and the test's forbidden outcome must be
// absent from both.
func litmusModels(g weakmem.Program, machine [][]weakmem.Instr) (any, error) {
	m := weakmem.Program{Decl: g.Decl, Model: "tso", Threads: machine, Names: g.Names}
	op, _ := m.Outcomes(machine)
	ax := m.Axiomatic(machine)
	ops, axs := sortedKeys(op), sortedKeys(ax)
	if !slices.Equal(ops, axs) {
		return nil, domains.Diagnostic(weakmem.DiagCode, g.Span, "%s: operational x86-TSO allows %v, axiomatic %v", g.Decl, ops, axs)
	}
	if err := g.CheckForbidden(ops); err != nil {
		return nil, err
	}
	return map[string]any{"outcomes": ops}, nil
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

// litmusSource renders a litmus test as herd7 x86 litmus text over the
// compiled threads: stores are XCHG, loads MOV, fences MFENCE; the final
// condition is the forbidden outcome, if any.
func litmusSource(g weakmem.Program, machine [][]weakmem.Instr) (string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "X86 %s\n{ }\n", g.Decl)
	cols := make([][]string, len(machine))
	rows := 0
	for t, code := range machine {
		for _, in := range code {
			switch in.Op {
			case "st":
				cols[t] = append(cols[t], fmt.Sprintf("XCHG [%s],$%d", in.Loc, in.Val))
			case "ld":
				cols[t] = append(cols[t], fmt.Sprintf("MOV E%s,[%s]", strings.ToUpper(in.Reg), in.Loc))
			case "fence":
				cols[t] = append(cols[t], "MFENCE")
			}
		}
		rows = max(rows, len(cols[t]))
	}
	b.WriteString(" " + strings.Join(g.Names, " | ") + " ;\n")
	for r := range rows {
		cells := make([]string, len(cols))
		for t := range cols {
			if r < len(cols[t]) {
				cells[t] = cols[t][r]
			}
		}
		b.WriteString(" " + strings.Join(cells, " | ") + " ;\n")
	}
	if g.Forbid != "" {
		var conds []string
		for _, o := range strings.Fields(g.Forbid) {
			reg, val, _ := strings.Cut(o, "=")
			thread, r, _ := strings.Cut(reg, ".")
			conds = append(conds, fmt.Sprintf("%s:E%s=%s", strings.TrimPrefix(thread, "T"), strings.ToUpper(r), val))
		}
		fmt.Fprintf(&b, "~exists (%s)\n", strings.Join(conds, " /\\ "))
	}
	return b.String(), validateLitmus(b.String(), len(machine))
}

// validateLitmus reads litmus text back: a header, an initial state, one
// thread header with n threads and rows of n cells.
func validateLitmus(text string, n int) error {
	lines := strings.Split(strings.TrimRight(text, "\n"), "\n")
	if len(lines) < 3 || !strings.HasPrefix(lines[0], "X86 ") || lines[1] != "{ }" {
		return fmt.Errorf("litmus: malformed header")
	}
	for _, l := range lines[2:] {
		if strings.HasPrefix(l, "~exists") {
			continue
		}
		if !strings.HasSuffix(l, " ;") || len(strings.Split(l, "|")) != n {
			return fmt.Errorf("litmus: row %q does not have %d threads", l, n)
		}
	}
	return nil
}

func litmusText(g weakmem.Program, machine [][]weakmem.Instr) (any, error) {
	text, err := litmusSource(g, machine)
	return map[string]any{"litmus": text}, err
}

func emitLitmus(v *domains.View) ([]byte, error) {
	gs, err := weakmem.Extract(v)
	if err != nil {
		return nil, err
	}
	var b strings.Builder
	for _, g := range gs {
		machine, err := litmusMachine(v, g)
		if err != nil {
			return nil, err
		}
		text, err := litmusSource(g, machine)
		if err != nil {
			return nil, err
		}
		b.WriteString(text)
	}
	if b.Len() == 0 {
		return nil, fmt.Errorf("--emit litmus needs a @[litmus] test")
	}
	return []byte(b.String()), nil
}

// contractBoundaries reports the contract boundaries of the module: every
// call of a function with requires or ensures contracts from another
// function, whose contracts the kernel discharges statically there.
func contractBoundaries(v *domains.View) (domainOutcome, bool, error) {
	bs := contractCalls(v)
	if len(bs) == 0 {
		return domainOutcome{}, false, nil
	}
	var record []any
	for _, b := range bs {
		record = append(record, map[string]any{"caller": b.caller, "callee": b.callee, "contracts": b.kinds})
	}
	r := map[string]any{"boundaries": record}
	return domainOutcome{artifact: r, fields: r}, true, nil
}

// blameTrack assigns each boundary's blame: a failed requires blames the
// caller, a failed ensures the callee (Findler and Felleisen's
// higher-order contracts, first order here).
func blameTrack(v *domains.View) (domainOutcome, bool, error) {
	bs := contractCalls(v)
	if len(bs) == 0 {
		return domainOutcome{}, false, nil
	}
	var record []any
	for _, b := range bs {
		for _, k := range b.kinds {
			party := b.callee
			if k == "requires" {
				party = b.caller
			}
			record = append(record, map[string]any{"boundary": b.caller + "→" + b.callee, "contract": k, "blames": party})
		}
	}
	r := map[string]any{"blame": record}
	return domainOutcome{artifact: r, fields: r}, true, nil
}

type boundary struct {
	caller, callee string
	kinds          []string
}

func contractCalls(v *domains.View) []boundary {
	var out []boundary
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Body == nil || strings.HasPrefix(d.Name, "std::") {
			continue
		}
		seen := map[string]bool{}
		var visit func(t *core.Term)
		visit = func(t *core.Term) {
			if t == nil || t.IsType() {
				return
			}
			if t.Kind == core.KVar && t.Name != d.Name && !seen[t.Name] {
				if c := v.Decl(t.Name); c != nil && c.Kind == "fn" {
					var kinds []string
					for _, k := range c.Contracts {
						if k != nil && (k.Kind == "requires" || k.Kind == "ensures") && !slices.Contains(kinds, k.Kind) {
							kinds = append(kinds, k.Kind)
						}
					}
					if len(kinds) > 0 {
						seen[t.Name] = true
						out = append(out, boundary{caller: d.Name, callee: t.Name, kinds: kinds})
					}
				}
			}
			for _, a := range t.Args {
				visit(a)
			}
			for _, c := range t.Cases {
				visit(c.Body)
			}
		}
		visit(d.Body)
	}
	return out
}
