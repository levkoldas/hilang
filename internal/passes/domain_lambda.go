package passes

import (
	"slices"

	"hilang/internal/backend"
	"hilang/internal/domains"
	"hilang/internal/domains/attest"
	"hilang/internal/domains/lambda"
)

// The typed-lowering passes (§20.8) certify the compiler's own lowering of
// the module's CORE (internal/domains/lambda); the supply-chain, replay,
// cryptography and privacy passes read the module, its @[crypto]
// functions and its std::replay and std::privacy values
// (internal/domains/attest).
var lambdaDomain = domainTable{
	location: "internal/domains/lambda",
	subject:  "effectful, higher-order, @[diverse], @[wasm] or @[ebpf] code, @[provenance] or @[material] declaration, @[crypto] function, or std::replay or std::privacy value for this pass",
	passes: map[string]domainPass{
		"anf-convert": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			res, err := lambda.ANF(v.Data)
			if err != nil || res.Module == nil {
				return domainOutcome{}, err != nil, err
			}
			fields := map[string]any{}
			for name, n := range res.Named {
				fields[name] = uint64(n)
			}
			return domainOutcome{artifact: map[string]any{"named": fields, "kernel_readmitted": true}, fields: fields}, true, nil
		}},
		"cps-convert": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			if len(lambda.Handlers(v.Data)) == 0 {
				return domainOutcome{}, false, nil
			}
			l, err := lambda.LowerEffects(v.Data)
			if err != nil {
				return domainOutcome{}, true, err
			}
			fields := map[string]any{"entry": l.Entry, "handlers": uint64(l.Stats.Handlers), "specialized": uint64(l.Stats.Specialized),
				"continuations": uint64(l.Stats.Continuations), "closures": uint64(l.Stats.Closures), "native_operations": l.Native}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"closure-convert": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			c, err := lambda.Defunctionalize(v.Data)
			if err != nil || len(c.Closures) == 0 {
				return domainOutcome{}, err != nil, err
			}
			envs := map[string]any{}
			for _, cl := range c.Closures {
				envs[cl.Ctor] = cl.Captures
			}
			fields := map[string]any{"closures": envs, "lambdas": uint64(c.Lambdas), "linear_captures": nonNilStrings(c.LinearCaptures)}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"defunctionalize": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			c, err := lambda.Defunctionalize(v.Data)
			if err != nil || len(c.Closures) == 0 {
				return domainOutcome{}, err != nil, err
			}
			arms := map[string]any{}
			for _, cl := range c.Closures {
				arms[cl.Apply] = append(asStrings(arms[cl.Apply]), cl.Ctor)
			}
			fields := map[string]any{"apply_arms": arms, "first_order": true}
			val, ok, err := lambda.Validate(v.Data, v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			if ok {
				fields["validated_entry"] = val.Entry
				fields["validated_runs"] = uint64(len(val.Inputs))
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"variant-gen": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			if len(v.Attributed("diverse")) == 0 {
				return domainOutcome{}, false, nil
			}
			md, added, err := lambda.Variants(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record := map[string]any{}
			for f, names := range added {
				record[f] = names
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"wasm-lower": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			if len(v.Attributed("wasm")) == 0 {
				return domainOutcome{}, false, nil
			}
			r, err := wasmImage(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: r.report}, true, nil
		}},
		"ebpf-lower": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			if len(v.Attributed("ebpf")) == 0 {
				return domainOutcome{}, false, nil
			}
			r, err := bpfImage(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: r.report}, true, nil
		}},
		"provenance-emit": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			if len(v.Attributed("provenance")) == 0 && len(v.Attributed("material")) == 0 {
				return domainOutcome{}, false, nil
			}
			env, s, err := attest.Emit(v.Data)
			if err != nil {
				return domainOutcome{}, true, err
			}
			deps := map[string]any{}
			for _, d := range s.Predicate.BuildDefinition.ResolvedDependencies {
				deps[d.Name] = d.Digest
			}
			return domainOutcome{artifact: map[string]any{"subject": s.Subject[0].Digest, "dependencies": deps, "envelope_bytes": uint64(len(env))}}, true, nil
		}},
		"provenance-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			pins, err := attest.Pins(v)
			if err != nil || len(pins) == 0 {
				return domainOutcome{}, err != nil, err
			}
			env, _, err := attest.Emit(v.Data)
			if err != nil {
				return domainOutcome{}, true, err
			}
			n, err := attest.Verify(v.Data, env)
			if err != nil {
				return domainOutcome{}, true, err
			}
			pinned, err := attest.CheckPins(v, pins)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: map[string]any{"digests": uint64(n), "pinned": pinned}}, true, nil
		}},
		"record-replay-instrument": {class: Transform, run: func(v *domains.View) (domainOutcome, bool, error) {
			recs, err := attest.Recordings(v)
			if err != nil || len(recs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			md := *v.Data
			md.Decls = slices.Clone(v.Data.Decls)
			record := map[string]any{}
			for _, r := range recs {
				repro, err := r.Minimize()
				if err != nil {
					return domainOutcome{}, true, err
				}
				if _, err := r.Splice(&md, repro); err != nil {
					return domainOutcome{}, true, err
				}
				record[r.Decl.Name] = map[string]any{"recorded": uint64(len(r.Inputs)), "reproducer": repro}
			}
			return domainOutcome{artifact: record, module: &md}, true, nil
		}},
		"crypto-verify": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			fns, err := attest.CryptoFunctions(v)
			if err != nil || len(fns) == 0 {
				return domainOutcome{}, err != nil, err
			}
			r, err := attest.CheckCrypto(v, fns)
			return domainOutcome{artifact: r}, true, err
		}},
		"dp-sensitivity-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			bs, err := attest.Budgets(v)
			if err != nil || len(bs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, b := range bs {
				r, err := b.Check()
				if err != nil {
					return domainOutcome{}, true, err
				}
				record[b.Decl.Name] = r
			}
			return domainOutcome{artifact: record}, true, nil
		}},
	},
	emitters: map[string]domainEmitter{
		"wasm": func(v *domains.View) ([]byte, error) {
			r, err := wasmImage(v)
			return r.image, err
		},
		"ebpf": func(v *domains.View) ([]byte, error) {
			r, err := bpfImage(v)
			return r.image, err
		},
		"provenance": func(v *domains.View) ([]byte, error) {
			env, _, err := attest.Emit(v.Data)
			return env, err
		},
	},
}

type image struct {
	image  []byte
	report map[string]any
}

// wasmImage compiles the module for wasm32 and validates the module.
func wasmImage(v *domains.View) (image, error) {
	mod, err := lambda.Emit(v.Data, backend.WASM32)
	if err != nil {
		return image{}, err
	}
	r, err := lambda.ValidateWasm(mod)
	if err != nil {
		return image{}, err
	}
	return image{mod, map[string]any{"bytes": uint64(r.Bytes), "functions": uint64(r.Functions), "types": uint64(r.Types),
		"imports": r.Imports, "exports": r.Exports, "digest": r.Digest}}, nil
}

// bpfImage compiles the module for eBPF and verifies the program.
func bpfImage(v *domains.View) (image, error) {
	text, err := lambda.Emit(v.Data, backend.BPF)
	if err != nil {
		return image{}, err
	}
	r, err := lambda.ValidateBPF(text)
	if err != nil {
		return image{}, err
	}
	return image{text, map[string]any{"instructions": uint64(r.Instructions), "back_edges": uint64(r.BackEdges),
		"calls": uint64(r.Calls), "stack_bytes": uint64(r.StackBytes), "digest": r.Digest}}, nil
}

func nonNilStrings(xs []string) []string {
	if xs == nil {
		return []string{}
	}
	return xs
}

func asStrings(v any) []string {
	if xs, ok := v.([]string); ok {
		return xs
	}
	return nil
}
