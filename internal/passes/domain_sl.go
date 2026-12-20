package passes

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/sem"
	"hilang/internal/domains/sl"
	"hilang/internal/domains/tal"
	"hilang/internal/domains/types"
)

// The formal-foundations passes (§16.11) read the module's own code: its
// std::heap and std::pmem functions (sl), its machine code (tal), its
// structures, lenses, reversible and quotient functions and list
// recursions (types), and its total functions (sem).
var slDomain = domainTable{
	location: "internal/domains/sl",
	subject:  "@[sl] or @[pmem] function, @[pcc] declaration, @[subtype] type, std::lens constant, @[reversible] or @[quotient] function, list recursion, total function, @[fuzz] function or @[oracle] entry for this pass",
	passes: map[string]domainPass{
		"sl-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			fs, err := sl.Extract(v)
			if err != nil || len(fs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, f := range fs {
				final, err := f.Check()
				if err != nil {
					return domainOutcome{}, true, err
				}
				record[f.Decl.Name] = final
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"pmem-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ps, err := sl.ExtractPmem(v)
			if err != nil || len(ps) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, p := range ps {
				n, err := p.CheckCrashes()
				if err != nil {
					return domainOutcome{}, true, err
				}
				record[p.Decl.Name] = map[string]any{"crash_states": uint64(n)}
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"tal-check": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			pcc := v.Attributed("pcc")
			if len(pcc) == 0 {
				return domainOutcome{}, false, nil
			}
			code, itfs, err := talCode(v)
			if err != nil {
				return domainOutcome{}, true, domains.Diagnostic(tal.DiagCode, pcc[0].Span, "%v", err)
			}
			record := map[string]any{"functions": uint64(len(itfs)), "code": uint64(len(code.Text))}
			for _, itf := range itfs {
				record[itf.Name] = map[string]any{"frame": uint64(itf.Frame), "saves": itf.Saves, "calls": itf.Calls}
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"pcc-emit": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			if len(v.Attributed("pcc")) == 0 {
				return domainOutcome{}, false, nil
			}
			obj, e, err := pccObject(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: map[string]any{"object_bytes": uint64(len(obj)), "chain": e.Chain, "code": e.Code,
				"functions": uint64(len(e.Interfaces)), "certificates": uint64(len(e.Certs))}}, true, nil
		}},
		"row-subtyping": {class: Check, run: func(v *domains.View) (domainOutcome, bool, error) {
			ss, err := types.CheckSubtypes(v)
			if err != nil || len(ss) == 0 {
				return domainOutcome{}, err != nil, err
			}
			record := map[string]any{}
			for _, s := range ss {
				record[s.Sub] = map[string]any{"super": s.Super, "kind": s.Kind}
			}
			return domainOutcome{artifact: record}, true, nil
		}},
		"lens-law-check":   {class: Check, run: typesCheck(types.CheckLenses)},
		"reversible-check": {class: Check, run: typesCheck(types.CheckReversible)},
		"cubical-check":    {class: Check, run: typesCheck(types.CheckQuotients)},
		"aara-infer": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			eqs := types.Equations(v)
			if len(eqs) == 0 {
				return domainOutcome{}, false, nil
			}
			bounds, unbounded, err := types.Infer(eqs)
			if err != nil {
				return domainOutcome{}, true, err
			}
			fields := map[string]any{}
			for f, cs := range bounds {
				fields[f] = cs
			}
			for f, why := range unbounded {
				fields[f] = "no bound: " + why
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"nbe-normalize": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			nfs, err := sem.Normalize(v.Data)
			if err != nil || len(nfs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			fields := map[string]any{}
			for f, n := range nfs {
				fields[f] = map[string]any{"norm_cost": uint64(n.Cost), "normal_form": n.Form}
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"absint-precheck": {class: Report, run: func(v *domains.View) (domainOutcome, bool, error) {
			bs, err := sem.Precheck(v.Data)
			if err != nil || len(bs) == 0 {
				return domainOutcome{}, err != nil, err
			}
			fields := map[string]any{}
			for f, b := range bs {
				fields[f] = map[string]any{"params": b.Params, "result": b.Result, "obligations": uint64(b.Obligations), "pruned": uint64(b.Pruned)}
			}
			return domainOutcome{artifact: fields, fields: fields}, true, nil
		}},
		"symexec": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			seeds, err := symexecSeeds(v)
			if err != nil || seeds == nil {
				return domainOutcome{}, err != nil, err
			}
			return domainOutcome{artifact: seeds}, true, nil
		}},
		"k-sem-gen": {class: Artifact, run: func(v *domains.View) (domainOutcome, bool, error) {
			if len(v.Attributed("oracle")) == 0 {
				return domainOutcome{}, false, nil
			}
			rules, val, err := kSemantics(v)
			if err != nil {
				return domainOutcome{}, true, err
			}
			return domainOutcome{artifact: map[string]any{"rules": uint64(len(rules)), "oracle_entry": val.Entry, "oracle_runs": uint64(len(val.Inputs))}}, true, nil
		}},
	},
	emitters: map[string]domainEmitter{
		"pcc": func(v *domains.View) ([]byte, error) {
			obj, _, err := pccObject(v)
			return obj, err
		},
		"symexec": func(v *domains.View) ([]byte, error) {
			seeds, err := symexecSeeds(v)
			if err != nil {
				return nil, err
			}
			if seeds == nil {
				return nil, fmt.Errorf("--emit symexec needs a @[fuzz] function")
			}
			return json.MarshalIndent(seeds, "", "  ")
		},
		"k-semantics": func(v *domains.View) ([]byte, error) {
			rules, _, err := kSemantics(v)
			if err != nil {
				return nil, err
			}
			return []byte(strings.Join(rules, "\n") + "\n"), nil
		},
	},
}

func typesCheck(fn func(*domains.View) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		r, err := fn(v)
		if err != nil || len(r) == 0 {
			return domainOutcome{}, err != nil, err
		}
		return domainOutcome{artifact: r}, true, nil
	}
}

// talCode compiles the module for x86-64 and type-checks its machine code.
func talCode(v *domains.View) (tal.Code, []tal.Interface, error) {
	code, err := tal.Compile(v.Data, 2)
	if err != nil {
		return code, nil, err
	}
	v.NoteRefused(code.Refused)
	itfs, err := tal.Check(code)
	return code, itfs, err
}

// pccObject checks the module's machine code and packages the evidence
// into an object, validated by reading it back and re-checking the code.
func pccObject(v *domains.View) ([]byte, tal.Evidence, error) {
	code, itfs, err := talCode(v)
	if err != nil {
		return nil, tal.Evidence{}, err
	}
	e := tal.NewEvidence(v.Data, code, itfs)
	obj, err := tal.Object(e)
	if err != nil {
		return nil, e, err
	}
	back, err := tal.ReadObject(obj)
	if err != nil {
		return nil, e, err
	}
	if err := tal.Validate(back, v.Data, code); err != nil {
		return nil, e, err
	}
	return obj, e, nil
}

// symexecSeeds runs symbolic execution on every @[fuzz] function; nil
// when the module has none.
func symexecSeeds(v *domains.View) (map[string]any, error) {
	fs := v.Attributed("fuzz")
	if len(fs) == 0 {
		return nil, nil
	}
	out := map[string]any{}
	for _, d := range fs {
		paths, pruned, err := sem.SymExec(v, d)
		if err != nil {
			return nil, err
		}
		items := make([]any, len(paths))
		for i, p := range paths {
			dec := map[string]any{}
			for k, x := range p.Decisions {
				dec[strconv.Itoa(k)] = x
			}
			items[i] = map[string]any{"decisions": dec, "witness": p.Witness, "result": p.Result}
		}
		out[d.Name] = map[string]any{"paths": items, "pruned": uint64(pruned)}
	}
	return out, nil
}

// kSemantics derives the rewrite rules and runs them as the oracle.
func kSemantics(v *domains.View) ([]string, sem.Validation, error) {
	val, err := sem.Oracle(v.Data, v)
	if err != nil {
		return nil, val, err
	}
	return sem.Rules(v.Data), val, nil
}
