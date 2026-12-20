package dist

import (
	"slices"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
)

// Extraction is the replica code of a verified protocol with its proof
// attached ("distributed-extract"): the module's own declarations the
// replicas execute — the step, actor and decision functions and everything
// they reference — each by its CORE content address, bound to the digest
// of the transition system the model checker verified them on.
type Extraction struct {
	Decls     []string          `json:"decls"`
	Digests   map[string]string `json:"digests"`
	States    int               `json:"states"`
	FaultKind string            `json:"fault_kind"`
	Faults    int               `json:"faults"`
	System    string            `json:"system"`
}

// ExtractCode collects the replica code of the protocol checked on g. Every
// function of the code must be total, so the extracted replica terminates
// on every step.
func (m Model) ExtractCode(g *Graph) (Extraction, error) {
	p := m.Protocol
	v := p.view
	need := map[string]bool{}
	var visit func(name string) error
	var walk func(t *core.Term) error
	walk = func(t *core.Term) error {
		if t == nil {
			return nil
		}
		if (t.Kind == core.KVar || t.Kind == core.KCon) && v.Decl(t.Name) != nil {
			if err := visit(t.Name); err != nil {
				return err
			}
		}
		if t.Kind == core.KVar {
			if c, ok := v.Ctor(t.Name); ok {
				if err := visit(c.Data.Name); err != nil {
					return err
				}
			}
		}
		for _, a := range t.Args {
			if err := walk(a); err != nil {
				return err
			}
		}
		for _, b := range t.Binds {
			if b != nil {
				if err := walk(b.Type); err != nil {
					return err
				}
			}
		}
		for _, c := range t.Cases {
			if c != nil {
				if err := walk(c.Body); err != nil {
					return err
				}
			}
		}
		return nil
	}
	visit = func(name string) error {
		if need[name] {
			return nil
		}
		d := v.Decl(name)
		need[name] = true
		if d.Kind == "fn" && !slices.Contains(d.Modifiers, "total") {
			return domains.Diagnostic(DiagCode, d.Span, "%s: the replica code calls %s, which is not total", m.Decl, name)
		}
		for _, b := range d.Params {
			if b != nil {
				if err := walk(b.Type); err != nil {
					return err
				}
			}
		}
		if err := walk(d.Result); err != nil {
			return err
		}
		return walk(d.Body)
	}
	for _, root := range []string{p.Step, p.Actor, p.Decision} {
		if err := visit(root); err != nil {
			return Extraction{}, err
		}
	}
	x := Extraction{Digests: map[string]string{}, States: g.States(), FaultKind: m.FaultKind, Faults: m.Faults}
	for _, d := range v.Data.Decls {
		if need[d.Name] {
			x.Decls = append(x.Decls, d.Name)
			x.Digests[d.Name] = hash.Bytes(core.Encode(core.ModuleData{Decls: []core.Decl{d}})).String()
		}
	}
	x.System = g.Digest().String()
	return x, nil
}

// Digest is the content address of the explored transition system: every
// state with its faulty replicas and successors, in exploration order.
func (g *Graph) Digest() hash.Hash {
	rows := make([]any, len(g.nodes))
	for i, n := range g.nodes {
		succ := make([]any, len(n.succ))
		for j, e := range n.succ {
			succ[j] = strconv.Itoa(e.to)
		}
		rows[i] = []any{key(n.st, n.faulty), succ}
	}
	return hash.From(rows)
}
