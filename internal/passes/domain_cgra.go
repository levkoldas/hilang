package passes

import (
	"encoding/json"

	"hilang/internal/domains"
	"hilang/internal/domains/cgra"
)

// cgraKernel is one mapped kernel.
type cgraKernel struct {
	g   cgra.DFG
	m   cgra.Mapping
	mii int
}

// cgraKernels maps every `@[cgra]` kernel onto its target and verifies
// the embedding; each §40.2 pass records the part of the result it is
// responsible for.
func cgraKernels(v *domains.View) ([]cgraKernel, bool, error) {
	gs, err := cgra.Kernels(v)
	if err != nil || len(gs) == 0 {
		return nil, err != nil, err
	}
	out := make([]cgraKernel, 0, len(gs))
	for _, g := range gs {
		m, mii, err := cgra.Map(g.Target, g)
		if err != nil {
			return nil, true, err
		}
		if err := cgra.Verify(g.Target, g, m); err != nil {
			return nil, true, err
		}
		out = append(out, cgraKernel{g: g, m: m, mii: mii})
	}
	return out, true, nil
}

// cgraReport is a Report pass whose fields hold, per kernel, the part of
// the mapping pick returns.
func cgraReport(pick func(cgraKernel) any) domainPass {
	return domainPass{class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
		ks, ok, err := cgraKernels(v)
		if err != nil || !ok {
			return domainOutcome{}, ok, err
		}
		fields := make(map[string]any, len(ks))
		record := make([]any, len(ks))
		for i, k := range ks {
			fields[k.g.Decl] = pick(k)
			record[i] = map[string]any{"decl": k.g.Decl, "result": fields[k.g.Decl]}
		}
		return domainOutcome{artifact: record, fields: fields}, true, nil
	}}
}

var cgraDomain = domainTable{
	location: "internal/domains/cgra",
	subject:  "@[cgra] kernel",
	passes: map[string]domainPass{
		"dfg-extract": cgraReport(func(k cgraKernel) any {
			ops := make([]any, len(k.g.Nodes))
			var edges [][2]int
			for v, n := range k.g.Nodes {
				ops[v] = map[string]any{"op": n.Op, "class": n.Class}
				for _, u := range k.g.Preds[v] {
					edges = append(edges, [2]int{u, v})
				}
			}
			return map[string]any{"ops": ops, "edges": edges}
		}),
		"mrrg-build": cgraReport(func(k cgraKernel) any {
			r := cgra.BuildMRRG(k.g.Target, k.m.II)
			return map[string]any{"ii": r.II, "nodes": r.Nodes, "edges": r.Edges}
		}),
		"ii-select":       cgraReport(func(k cgraKernel) any { return map[string]any{"mii": k.mii, "ii": k.m.II} }),
		"modulo-schedule": cgraReport(func(k cgraKernel) any { return map[string]any{"ii": k.m.II, "time": k.m.Time} }),
		"pe-place":        cgraReport(func(k cgraKernel) any { return map[string]any{"pe": k.m.PE} }),
		"branch-dim-lower": cgraReport(func(k cgraKernel) any {
			return map[string]any{"shared": cgra.SharedPairs(k.g, k.m)}
		}),
		"route-lower":        {class: Artifact, run: cgraRoutes},
		"graph-minor-verify": {class: Check, run: cgraVerify},
	},
	emitters: map[string]domainEmitter{"cgra": emitCGRA},
}

// cgraVerify maps every kernel and checks the mapping embeds its DFG in
// the MRRG; a kernel the target cannot execute is rejected at the
// operation no PE runs.
func cgraVerify(v *domains.View) (domainOutcome, bool, error) {
	ks, ok, err := cgraKernels(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	record := make([]any, len(ks))
	for i, k := range ks {
		record[i] = map[string]any{"decl": k.g.Decl, "result": map[string]any{"embedded": true, "ii": k.m.II}}
	}
	return domainOutcome{artifact: record}, true, nil
}

// cgraConfig is the configuration a kernel's mapping loads into the
// fabric: per operation its PE and cycle (its modulo slot is cycle mod
// II), and per dependence its route.
type cgraConfig struct {
	Kernel string      `json:"kernel"`
	Target cgra.Array  `json:"target"`
	II     int         `json:"ii"`
	Ops    []cgraOp    `json:"ops"`
	Routes []cgraRoute `json:"routes"`
}

type cgraOp struct {
	Op    string `json:"op"`
	Class string `json:"class"`
	PE    int    `json:"pe"`
	Cycle int    `json:"cycle"`
}

type cgraRoute struct {
	From  int   `json:"from"`
	To    int   `json:"to"`
	Start int   `json:"start"`
	Path  []int `json:"path"`
}

func configOf(k cgraKernel) cgraConfig {
	c := cgraConfig{Kernel: k.g.Decl, Target: k.g.Target, II: k.m.II}
	for v, n := range k.g.Nodes {
		c.Ops = append(c.Ops, cgraOp{n.Op, n.Class, k.m.PE[v], k.m.Time[v]})
	}
	for _, r := range k.m.Routes {
		c.Routes = append(c.Routes, cgraRoute{r.From, r.To, r.Start, r.Path})
	}
	return c
}

// cgraRoutes lowers every kernel to its verified configuration
// (--emit cgra writes it).
func cgraRoutes(v *domains.View) (domainOutcome, bool, error) {
	ks, ok, err := cgraKernels(v)
	if err != nil || !ok {
		return domainOutcome{}, ok, err
	}
	record := make([]any, len(ks))
	for i, k := range ks {
		routes := make([]any, len(k.m.Routes))
		for j, r := range k.m.Routes {
			routes[j] = map[string]any{"from": r.From, "to": r.To, "start": r.Start, "path": r.Path}
		}
		record[i] = map[string]any{"decl": k.g.Decl, "result": map[string]any{"ii": k.m.II, "routes": routes}}
	}
	return domainOutcome{artifact: record}, true, nil
}

// emitCGRA writes the module's single kernel's configuration, its
// embedding verified (cgra.Verify) before it is returned.
func emitCGRA(v *domains.View) ([]byte, error) {
	ks, _, err := cgraKernels(v)
	if err != nil {
		return nil, err
	}
	if err := single("cgra", "@[cgra] kernel", len(ks)); err != nil {
		return nil, err
	}
	return json.MarshalIndent(configOf(ks[0]), "", " ")
}
