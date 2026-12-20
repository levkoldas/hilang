package passes

import (
	"fmt"
	"math/rand/v2"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/shader"
)

// The shader passes read the `@[shader]` compute kernels, the workgroup
// code performing std::shader `Gpu` operations, the frame-typed geometry
// and the kernel fusions a program asks for (§35.3); --emit spirv lowers
// the module's kernel to SPIR-V.
var shaderDomain = domainTable{
	location: "internal/domains/shader",
	effects:  []string{"Gpu", "Shader"},
	subject:  "@[shader] kernel, @[differentiable] function, frame-typed geometry or operation of effect Gpu, Shader for this pass",
	passes: map[string]domainPass{
		"uniformity-check": {class: Check, run: eachWorkgroup(func(w shader.Workgroup) (any, error) {
			return map[string]any{"barriers": uint64(len(w.Barriers))}, w.CheckUniformity()
		})},
		"barrier-sync-verify": {class: Check, run: eachWorkgroup(func(w shader.Workgroup) (any, error) {
			return map[string]any{"race_free": true}, w.CheckBarriers()
		})},
		"warp-divergence-check": {class: Report, run: divergenceGrade},
		"geometry-type-check":   {class: Check, run: geometryCheck},
		"shader-ad-type-check":  {class: Check, run: adTypeCheck},
		"shader-numeric-check": {class: Check, run: eachKernel(func(k shader.Kernel) (any, error) {
			iv, err := k.Check()
			if err != nil {
				return nil, err
			}
			r := iv[k.Graph.Result]
			return map[string]any{"result_range": []int64{r.Lo, r.Hi}, "lanes": uint64(32)}, nil
		})},
		"shader-backend-fuzz": {class: Check, run: eachKernel(func(k shader.Kernel) (any, error) {
			module, err := k.SPIRV()
			if err != nil {
				return nil, err
			}
			ext, err := shader.Validate(module)
			if err != nil {
				return nil, domains.Diagnostic(shader.DiagCode, k.Span, "%s: the SPIR-V module is invalid: %v", k.Decl, err)
			}
			n, err := k.Fuzz(module, 256, 35)
			return map[string]any{"cases": uint64(n), "external": ext.Record()}, err
		})},
		"shader-fusion-metamorphic": {class: Transform, run: fuseKernels},
	},
	emitters: map[string]domainEmitter{"spirv": emitSPIRV},
}

func eachWorkgroup(fn func(shader.Workgroup) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ws, err := shader.Workgroups(v)
		if err != nil || len(ws) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(ws))
		for _, w := range ws {
			r, err := fn(w)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": w.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

func eachKernel(fn func(shader.Kernel) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		ks, err := shader.Kernels(v)
		if err != nil || len(ks) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(ks))
		for _, k := range ks {
			r, err := fn(k)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": k.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// divergenceGrade reports each workgroup function's divergence grade:
// the deepest nesting of conditionals that diverge across invocations.
func divergenceGrade(v *domains.View) (domainOutcome, bool, error) {
	ws, err := shader.Workgroups(v)
	if err != nil || len(ws) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, 0, len(ws))
	fields := map[string]any{}
	for _, w := range ws {
		r := map[string]any{"grade": uint64(w.Depth)}
		record = append(record, map[string]any{"decl": w.Decl, "result": r})
		fields[w.Decl] = r
	}
	return domainOutcome{artifact: record, fields: fields}, true, nil
}

func geometryCheck(v *domains.View) (domainOutcome, bool, error) {
	n, err := shader.CheckGeometry(v)
	if err != nil {
		return domainOutcome{}, true, err
	}
	if n == 0 {
		return domainOutcome{}, false, nil
	}
	return domainOutcome{artifact: map[string]any{"functions": uint64(n)}}, true, nil
}

func adTypeCheck(v *domains.View) (domainOutcome, bool, error) {
	r, err := shader.TypeAD(v)
	if err != nil || len(r) == 0 {
		return domainOutcome{}, err != nil, err
	}
	rec, err := jsonRecord(r)
	if err != nil {
		return domainOutcome{}, true, err
	}
	return domainOutcome{artifact: rec}, true, nil
}

// fuseKernels adds every requested fusion k2 ∘ k1 as one HILANG kernel
// (shader.Fusion.Function) and checks the metamorphic relation
// fused(x) = k2(k1(x)) on random inputs in k1's parameter range; the
// kernel re-admits the module.
func fuseKernels(v *domains.View) (domainOutcome, bool, error) {
	fs, err := shader.Fusions(v)
	if err != nil || len(fs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	record := make([]any, 0, len(fs))
	for _, f := range fs {
		first := v.Decl(f.First)
		d, err := f.Function(first)
		if err != nil {
			return domainOutcome{}, true, err
		}
		if slices.ContainsFunc(out.Decls, func(x core.Decl) bool { return x.Name == d.Name }) {
			return domainOutcome{}, true, domains.Diagnostic(shader.DiagCode, f.Span, "the fused kernel %s would redefine a declaration", d.Name)
		}
		checked, err := metamorphic(v, f, d)
		if err != nil {
			return domainOutcome{}, true, err
		}
		out.Decls = append(out.Decls, d)
		record = append(record, map[string]any{"decl": d.Name, "result": map[string]any{"nodes": uint64(len(f.Graph.Nodes)), "checked_inputs": uint64(checked)}})
	}
	return domainOutcome{artifact: record, module: &out}, true, nil
}

// metamorphic evaluates the fused function and the composition of the
// two kernels through the CORE evaluator on random 16-bit inputs; inputs
// where the composition traps are skipped, and the fused kernel must
// agree on all others.
func metamorphic(v *domains.View, f shader.Fusion, fused core.Decl) (int, error) {
	ext := *v.Data
	ext.Decls = append(slices.Clone(v.Data.Decls), fused)
	ev := domains.Load(&ext)
	intT := &core.Term{Kind: core.KCon, Name: "Int"}
	lit := func(n int64) *core.Term {
		return &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(n), Value: uint64(n), Type: intT}
	}
	call := func(fn string, a *core.Term) *core.Term {
		return &core.Term{Kind: core.KApp, Args: []*core.Term{{Kind: core.KVar, Name: fn}, a}, Type: intT}
	}
	r := rand.New(rand.NewPCG(35, 3))
	checked := 0
	for range 128 {
		x := lit(r.Int64N(1<<16) - 1<<15)
		want, ok := ev.Eval(call(f.Second, call(f.First, x)))
		if !ok {
			continue
		}
		got, ok := ev.Eval(call(fused.Name, x))
		if !ok || got.Int != want.Int || got.Bool != want.Bool {
			return checked, domains.Diagnostic(shader.DiagCode, f.Span, "the fused kernel %s differs from %s ∘ %s on %s", fused.Name, f.Second, f.First, x.Text)
		}
		checked++
	}
	if checked == 0 {
		return 0, domains.Diagnostic(shader.DiagCode, f.Span, "%s ∘ %s traps on every sampled input", f.Second, f.First)
	}
	return checked, nil
}

// emitSPIRV writes the module's single kernel as SPIR-V, validated by
// shader.Validate (spirv-val when installed) and differentially fuzzed
// against the kernel.
func emitSPIRV(v *domains.View) ([]byte, error) {
	ks, err := shader.Kernels(v)
	if err != nil {
		return nil, err
	}
	if err := single("spirv", "@[shader] kernel", len(ks)); err != nil {
		return nil, err
	}
	module, err := ks[0].SPIRV()
	if err != nil {
		return nil, err
	}
	if _, err := shader.Validate(module); err != nil {
		return nil, err
	}
	if _, err := ks[0].Fuzz(module, 256, 35); err != nil {
		return nil, err
	}
	return module, nil
}
