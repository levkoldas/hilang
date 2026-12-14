// Package checks implements four §18.9 passes over a module's real code:
// productivity of guarded corecursive definitions, speculative constant
// time of the backend's machine IR (the Spectre-v1 bounds-check-bypass
// pattern), validation of a learned cost model's choice of optimization
// level, and gradual verification (which contracts the kernel proved and
// which are monitored at the program's boundary).
package checks

import (
	"fmt"
	"slices"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/native"
	"hilang/internal/domains/typed"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the checks passes.
const DiagCode = "domain-checks"

func hasAttr(d *core.Decl, name string) bool {
	for _, a := range d.Attributes {
		if domains.AttributeName(a) == name {
			return true
		}
	}
	return false
}

// local is the module's own declarations with attribute name.
func local(v *domains.View, name string) []*core.Decl {
	var out []*core.Decl
	for _, d := range v.Attributed(name) {
		if !strings.Contains(d.Name, "::") {
			out = append(out, d)
		}
	}
	return out
}

// Corecursion is the module's group of @[corecursive] definitions.
type Corecursion struct {
	View  *domains.View
	Group []*core.Decl
}

// ExtractCorecursion reads the @[corecursive] functions.
func ExtractCorecursion(v *domains.View) (*Corecursion, bool) {
	g := local(v, "corecursive")
	if len(g) == 0 {
		return nil, false
	}
	return &Corecursion{View: v, Group: g}, true
}

// CheckGuards proves the group productive by guardedness (Coquand 1993;
// "guard-check"): every reference to a function of the group occurs under
// a constructor application — directly as a constructor's argument, or
// inside a λ that is one — and never in a destructed position (a match
// scrutinee, a let-bound value, a condition) or as the argument of an
// ordinary function, which may force it; a reference applied to all its
// arguments forces the definition and is unguarded too. Every unfolding
// of a guarded group then produces a constructor before recurring. It
// returns, per definition, the number of guarded references.
func (c *Corecursion) CheckGuards() (map[string]any, error) {
	group := map[string]*core.Decl{}
	for _, d := range c.Group {
		if d.Body == nil {
			return nil, domains.Diagnostic(DiagCode, d.Span, "corecursive %s has no body", d.Name)
		}
		group[d.Name] = d
	}
	arity := func(d *core.Decl) int {
		n := 0
		for _, p := range d.Params {
			if p != nil && p.Mult != ir.Erased {
				n++
			}
		}
		return n
	}
	out := map[string]any{}
	for _, d := range c.Group {
		refs := 0
		var bad error
		var walk func(t *core.Term, guarded bool, under string)
		visit := func(ts []*core.Term, guarded bool, under string) {
			for _, a := range ts {
				walk(a, guarded, under)
			}
		}
		walk = func(t *core.Term, guarded bool, under string) {
			if t == nil || bad != nil {
				return
			}
			switch t.Kind {
			case core.KVar:
				if g := group[t.Name]; g != nil {
					if !guarded {
						bad = domains.Diagnostic(DiagCode, t.Span, "%s refers to %s %s, outside a constructor guard: the definition may not be productive", d.Name, t.Name, under)
						return
					}
					refs++
				}
				return
			case core.KApp:
				if len(t.Args) == 0 {
					return
				}
				head := t.Args[0]
				if head.Kind == core.KVar {
					if _, ctor := c.View.Ctor(head.Name); ctor {
						visit(t.Args[1:], true, "")
						return
					}
					if g := group[head.Name]; g != nil {
						args := typed.Call{Term: t}.Args()
						if len(args) >= arity(g) {
							walk(head, false, "in a call that forces it")
						} else {
							walk(head, guarded, "")
						}
						visit(args, false, "in an argument of "+head.Name)
						return
					}
					visit(t.Args[1:], false, "in an argument of "+head.Name)
					return
				}
				visit(t.Args, false, "in an applied expression")
				return
			case core.KLam:
				visit(t.Args, guarded, under)
				return
			case core.KLet:
				if len(t.Args) == 2 {
					walk(t.Args[0], false, "in a let-bound value")
					walk(t.Args[1], guarded, under)
					return
				}
			case core.KIf:
				if len(t.Args) == 3 {
					walk(t.Args[0], false, "in a condition")
					walk(t.Args[1], guarded, under)
					walk(t.Args[2], guarded, under)
					return
				}
			case core.KMatch:
				visit(t.Args, false, "in a match scrutinee")
				for _, k := range t.Cases {
					if k != nil {
						walk(k.Body, guarded, under)
					}
				}
				return
			}
			visit(t.Args, false, "in an operand of "+t.String())
			for _, k := range t.Cases {
				if k != nil {
					walk(k.Body, false, "in a case")
				}
			}
		}
		walk(d.Body, false, "before any constructor")
		if bad != nil {
			return nil, bad
		}
		out[d.Name] = uint64(refs)
	}
	return out, nil
}

// Speculation is the module's @[spec_ct] functions and its MIR.
type Speculation struct {
	Funcs  []*core.Decl
	Module *backend.Module
	// Window is the speculation window in MIR instructions.
	Window int
}

// window is the number of instructions a mispredicted branch may run
// ahead: the depth of a reorder buffer's worth of simple instructions.
const window = 64

// ExtractSpeculation compiles a module with @[spec_ct] functions to its
// optimized MIR.
func ExtractSpeculation(v *domains.View) (*Speculation, bool, error) {
	fs := local(v, "spec_ct")
	if len(fs) == 0 {
		return nil, false, nil
	}
	m, _, err := native.Lower(v.Data, 4)
	if err != nil {
		return nil, true, domains.Diagnostic(DiagCode, fs[0].Span, "spec-ct-check compiles the module: %v", err)
	}
	return &Speculation{Funcs: fs, Module: m, Window: window}, true, nil
}

// CheckSpecCT proves the compiled program speculatively
// noninterferent against bounds-check bypass (Spectre v1; Cauligi et al.,
// PLDI 2020) once any of its functions is marked @[spec_ct]: the check
// reads the optimized MIR of every function, after inlining, so a marked
// function is checked wherever its code ends up. After a conditional
// branch, the next Window instructions along either successor may run
// before the branch resolves. A load in that window whose index (not
// merely its block's address) depends on the program's inputs (parameters and command-line arguments) may
// read out of bounds, so its value is transient; a load whose address or
// index depends on a transient value transmits it through the cache and
// is rejected. A fence ends speculation. It returns the loads checked per
// function.
func (s *Speculation) CheckSpecCT() (map[string]any, error) {
	out := map[string]any{}
	for i := range s.Module.Functions {
		fn := &s.Module.Functions[i]
		n, leak := s.check(fn)
		name := strings.TrimSuffix(fn.Name, "$body")
		if leak != "" {
			return nil, domains.Diagnostic(DiagCode, s.Funcs[0].Span, "the compiled code of %s: %s", name, leak)
		}
		out[name] = uint64(n)
	}
	return out, nil
}

func (s *Speculation) check(fn *backend.Function) (int, string) {
	blocks := map[string]*backend.Block{}
	for i := range fn.Blocks {
		blocks[fn.Blocks[i].Label] = &fn.Blocks[i]
	}
	// Data dependences: the values each register depends on, as flags.
	const attacker, transient = 1, 2
	flags := map[int]int{}
	use := func(v backend.Value) int {
		if v.Kind == backend.VReg {
			return flags[v.ID]
		}
		return 0
	}
	// speculative: the instructions (block, index) within the window of
	// some conditional branch, by DFS over successors with an
	// instruction budget, stopped by fences.
	speculative := map[*backend.Block]map[int]bool{}
	var reach func(b *backend.Block, budget int, seen map[*backend.Block]int)
	reach = func(b *backend.Block, budget int, seen map[*backend.Block]int) {
		if b == nil || budget <= 0 || seen[b] >= budget {
			return
		}
		seen[b] = budget
		if speculative[b] == nil {
			speculative[b] = map[int]bool{}
		}
		for i := range b.Insts {
			if budget == 0 || b.Insts[i].Op == backend.OpFence {
				return
			}
			speculative[b][i] = true
			budget--
		}
		switch b.Term.Kind {
		case backend.TermBranch:
			reach(blocks[b.Term.Then], budget, seen)
		case backend.TermIf:
			reach(blocks[b.Term.Then], budget, seen)
			reach(blocks[b.Term.Else], budget, seen)
		}
	}
	for i := range fn.Blocks {
		if b := &fn.Blocks[i]; b.Term.Kind == backend.TermIf {
			seen := map[*backend.Block]int{}
			reach(blocks[b.Term.Then], s.Window, seen)
			reach(blocks[b.Term.Else], s.Window, seen)
		}
	}
	// Propagate to a fixed point: phis carry flags around loops.
	loads := 0
	leak := ""
	for changed := true; changed; {
		changed = false
		loads = 0
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			for i := range b.Insts {
				in := &b.Insts[i]
				f := 0
				switch in.Op {
				case backend.OpLoadParam, backend.OpArgv:
					f = attacker
				case backend.OpLoad, backend.OpLoadByte:
					loads++
					addr := use(in.A) | use(in.B)
					if speculative[b][i] && addr&transient != 0 && leak == "" {
						leak = fmt.Sprintf("a load in block %s indexes memory with a value loaded under misspeculation, transmitting it through the cache (bounds-check bypass); insert a fence or index the second access by a value the bounds check covers", b.Label)
					}
					// An input-controlled index may run past the block
					// under misspeculation; an input-derived base alone
					// stays in bounds.
					// What memory at an input-derived place holds is input.
					f = addr & attacker
					if speculative[b][i] && use(in.B)&attacker != 0 {
						f |= transient
					}
				case backend.OpCall:
					for _, a := range in.Args {
						f |= use(a)
					}
				default:
					f = use(in.A) | use(in.B) | use(in.C) | use(in.D)
					for _, p := range in.Phi {
						f |= use(p.Value)
					}
					for _, a := range in.Args {
						f |= use(a)
					}
				}
				if in.Dst.Kind == backend.VReg && flags[in.Dst.ID]|f != flags[in.Dst.ID] {
					flags[in.Dst.ID] |= f
					changed = true
				}
			}
		}
	}
	return loads, leak
}

// CostModel is a learned linear cost model over a compiled program.
type CostModel struct {
	Decl                                    *core.Decl
	PerInstruction, PerBlock, PerCall, Load int64
}

// Choice is ml-cost-model's decision for one model: the optimization
// level the model predicts cheapest, whether it passed the backend's
// validation, the level compiled, and the regret against the cheapest
// level the reference interpreter measured.
type Choice struct {
	Model     string           `json:"model"`
	Predicted map[string]int64 `json:"predicted"`
	Measured  map[string]int64 `json:"measured"`
	Suggested int              `json:"suggested"`
	Chosen    int              `json:"chosen"`
	Source    string           `json:"source"`
	Regret    int64            `json:"regret"`
}

// ExtractModels reads the module's CostModel constants.
func ExtractModels(v *domains.View) ([]CostModel, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []CostModel
	for _, gl := range typed.Globals(v, "std::codegen::CostModel") {
		at := gl.Decl.Span
		m := CostModel{Decl: gl.Decl}
		for _, f := range []struct {
			name string
			dst  *int64
		}{{"perInstruction", &m.PerInstruction}, {"perBlock", &m.PerBlock}, {"perCall", &m.PerCall}, {"perLoad", &m.Load}} {
			x, err := r.IntField(gl.Value, f.name, at)
			if err != nil {
				return nil, err
			}
			*f.dst = x
		}
		out = append(out, m)
	}
	return out, nil
}

// levels are the optimization levels a cost model chooses among.
var levels = []int{0, 1, 2, 3, 4}

// fuel bounds a measuring run of the reference interpreter.
const fuel = 1 << 22

// ValidateModel lets the model choose the optimization level of the
// module ("ml-cost-model"): the level it predicts cheapest over the
// optimized MIR is taken only when the backend compiles it with every
// stage translation-validated (backend.Emit); otherwise the cheapest
// validated level by measurement. The measured cost is the number of MIR
// blocks the reference interpreter executes for the entry; the regret is
// the chosen level's cost above the cheapest.
func (m CostModel) ValidateModel(md *core.ModuleData) (Choice, error) {
	c := Choice{Model: m.Decl.Name, Predicted: map[string]int64{}, Measured: map[string]int64{}, Suggested: -1}
	valid := map[int]bool{}
	var best int64 = -1
	bestLevel := -1
	for _, l := range levels {
		mod, _, err := native.Lower(md, l)
		if err != nil {
			return c, domains.Diagnostic(DiagCode, m.Decl.Span, "ml-cost-model compiles the module at -O%d: %v", l, err)
		}
		insts, blocks, calls, loads := 0, 0, 0, 0
		for _, fn := range mod.Functions {
			for _, b := range fn.Blocks {
				blocks++
				insts += len(b.Insts)
				for _, in := range b.Insts {
					switch in.Op {
					case backend.OpCall:
						calls++
					case backend.OpLoad, backend.OpLoadByte:
						loads++
					}
				}
			}
		}
		key := fmt.Sprintf("O%d", l)
		p := m.PerInstruction*int64(insts) + m.PerBlock*int64(blocks) + m.PerCall*int64(calls) + m.Load*int64(loads)
		c.Predicted[key] = p
		if c.Suggested < 0 || p < c.Predicted[fmt.Sprintf("O%d", c.Suggested)] {
			c.Suggested = l
		}
		run, err := backend.Interpret(mod, nil, fuel, nil)
		if err != nil {
			return c, domains.Diagnostic(DiagCode, m.Decl.Span, "ml-cost-model measures the entry at -O%d: %v", l, err)
		}
		c.Measured[key] = int64(run.Steps)
		if _, _, err := native.Emit(md, l); err == nil {
			valid[l] = true
			if best < 0 || int64(run.Steps) < best {
				best, bestLevel = int64(run.Steps), l
			}
		}
	}
	if bestLevel < 0 {
		return c, domains.Diagnostic(DiagCode, m.Decl.Span, "no optimization level of the module passes the backend's validation")
	}
	c.Chosen, c.Source = c.Suggested, "model"
	if !valid[c.Suggested] {
		c.Chosen, c.Source = bestLevel, "validated fallback"
	}
	c.Regret = c.Measured[fmt.Sprintf("O%d", c.Chosen)] - best
	return c, nil
}

// Contract is one function contract as gradual verification classifies
// it: proved by the kernel, or monitored at the program boundary.
type Contract struct {
	Function string `json:"function"`
	Kind     string `json:"kind"`
	Text     string `json:"text"`
	Mode     string `json:"mode"`
}

// Gradual classifies the module's contracts ("gradual-verify", Bader,
// Aldrich & Tanter 2018): a requires or ensures clause of a function is
// static when every obligation the kernel generated inside the function
// is discharged with a certificate; the refinements of the entry's
// parameters are the program's boundary — the command line supplies them
// — and are monitored there by the entry's argument check (exit 64,
// choices.md C12) instead.
func Gradual(v *domains.View) ([]Contract, bool) {
	entry := backend.EntryOf(*v.Data)
	var out []Contract
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if strings.Contains(d.Name, "::") || d.Kind != "fn" {
			continue
		}
		proved := true
		for _, o := range v.Data.Obligations {
			if within(o.Span, d.Span) && (!o.Discharged || o.CertHash == (hash.Hash{})) {
				proved = false
			}
		}
		mode := "static"
		if !proved {
			mode = "unproved"
		}
		for _, c := range d.Contracts {
			if c == nil || c.Kind != "requires" && c.Kind != "ensures" {
				continue
			}
			out = append(out, Contract{Function: d.Name, Kind: c.Kind, Text: c.Text, Mode: mode})
		}
		if entry != nil && entry.Name == d.Name {
			for _, p := range d.Params {
				if p != nil && p.Type != nil && p.Type.Kind == core.KRefine {
					out = append(out, Contract{Function: d.Name, Kind: "parameter " + p.Name, Text: p.Type.String(), Mode: "monitored at the program boundary"})
				}
			}
		}
	}
	slices.SortStableFunc(out, func(a, b Contract) int { return strings.Compare(a.Function, b.Function) })
	return out, len(out) > 0
}

func within(s, outer ir.Span) bool {
	return s.File == outer.File && s.Lo >= outer.Lo && s.Hi <= outer.Hi && s != (ir.Span{})
}
