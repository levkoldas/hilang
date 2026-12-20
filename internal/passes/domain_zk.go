package passes

import (
	"encoding/json"
	"strconv"

	"hilang/internal/domains"
	"hilang/internal/domains/fhe"
	"hilang/internal/domains/mpc"
	"hilang/internal/domains/zk"
)

var zkDomain = domainTable{
	location: "internal/domains/zk",
	subject:  "@[zk], @[ivc], @[fhe] or @[mpc] function",
	passes: map[string]domainPass{
		"zk-circuit-lower": {class: Artifact, run: zkCircuitLower},
		"ivc-lower":        {class: Artifact, run: ivcLower},
		"fhe-lower":        {class: Artifact, run: fheLower},
		"mpc-lower":        {class: Artifact, run: mpcLower},
	},
	emitters: map[string]domainEmitter{"r1cs": emitR1CS, "plonk": emitPlonk, "ivc": emitIVC, "fhe": emitFHE, "mpc": emitMPC},
}

// zkCircuitLower compiles every `@[zk]` function to R1CS and checks it
// (zk.Lower): the record is each circuit's constraint and variable
// counts, public variables and digest; --emit r1cs and plonk write the
// artifacts.
func zkCircuitLower(v *domains.View) (domainOutcome, bool, error) {
	cs, err := zk.Functions(v)
	if err != nil || len(cs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, 0, len(cs))
	for _, c := range cs {
		md, err := c.Lower()
		if err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": c.Name, "result": md})
	}
	return domainOutcome{artifact: record}, true, nil
}

// zkSingle compiles the module's single circuit and checks its witness.
func zkSingle(emit string, v *domains.View) (*zk.R1CS, []uint64, error) {
	cs, err := zk.Functions(v)
	if err != nil {
		return nil, nil, err
	}
	if err := single(emit, "@[zk] function", len(cs)); err != nil {
		return nil, nil, err
	}
	return cs[0].CompileChecked()
}

func emitR1CS(v *domains.View) ([]byte, error) {
	r, _, err := zkSingle("r1cs", v)
	if err != nil {
		return nil, err
	}
	return r.R1CSJSON()
}

// emitPlonk writes the PLONKish arithmetization, checked on the witness.
func emitPlonk(v *domains.View) ([]byte, error) {
	r, z, err := zkSingle("plonk", v)
	if err != nil {
		return nil, err
	}
	plonk := r.Plonk()
	if err := plonk.Satisfied(plonk.Assignment(z)); err != nil {
		return nil, err
	}
	return plonk.JSON()
}

// ivcRun folds every `@[ivc]` recurrence (zk.Circuit.IVC).
func ivcRun(v *domains.View) ([]*zk.Circuit, []zk.IVCResult, error) {
	cs, err := zk.IVCs(v)
	if err != nil {
		return nil, nil, err
	}
	out := make([]zk.IVCResult, len(cs))
	for i, c := range cs {
		if out[i], err = c.IVC(); err != nil {
			return nil, nil, err
		}
	}
	return cs, out, nil
}

func fieldStrings(xs []uint64) []string {
	out := make([]string, len(xs))
	for i, x := range xs {
		out[i] = strconv.FormatUint(x, 10)
	}
	return out
}

// ivcLower builds each recurrence's folded proof chain: the record is the
// step circuit's size, the steps, the final state and the commitments to
// the folded witness and error vectors; --emit ivc writes the chain.
func ivcLower(v *domains.View) (domainOutcome, bool, error) {
	cs, rs, err := ivcRun(v)
	if err != nil || len(cs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, len(cs))
	for i, c := range cs {
		record[i] = map[string]any{"decl": c.Name, "result": map[string]any{
			"constraints": len(rs[i].R1CS.Cons), "steps": c.Steps, "final": fieldStrings(rs[i].Final),
			"witness_commitment": rs[i].Witness.String(), "error_commitment": rs[i].Error.String(),
		}}
	}
	return domainOutcome{artifact: record}, true, nil
}

// emitIVC writes the module's single recurrence: its step circuit, the
// initial and final states and the folded relaxed instance (u, E, z),
// whose satisfaction was checked.
func emitIVC(v *domains.View) ([]byte, error) {
	cs, rs, err := ivcRun(v)
	if err != nil {
		return nil, err
	}
	if err := single("ivc", "@[ivc] function", len(cs)); err != nil {
		return nil, err
	}
	step, err := rs[0].R1CS.R1CSJSON()
	if err != nil {
		return nil, err
	}
	init := make([]string, len(cs[0].Init))
	for i, x := range cs[0].Init {
		init[i] = strconv.FormatInt(x, 10)
	}
	f := rs[0].Folded
	return json.MarshalIndent(map[string]any{
		"step": json.RawMessage(step), "state_in": cs[0].StepIn, "state_out": cs[0].StepOut, "steps": cs[0].Steps,
		"initial": init, "final": fieldStrings(rs[0].Final),
		"folded": map[string]any{"u": strconv.FormatUint(f.U, 10), "E": fieldStrings(f.E), "z": fieldStrings(f.Z),
			"z_commitment": rs[0].Witness.String(), "E_commitment": rs[0].Error.String()},
	}, "", " ")
}

// fheCircuits lowers every `@[fhe]` function and validates the encrypted
// circuit against the function on its inputs.
func fheCircuits(v *domains.View) ([]*fhe.Circuit, []int, error) {
	cs, err := fhe.Extract(v)
	if err != nil {
		return nil, nil, err
	}
	checked := make([]int, len(cs))
	for i, c := range cs {
		if checked[i], err = c.Validate(); err != nil {
			return nil, nil, err
		}
	}
	return cs, checked, nil
}

// fheLower lowers every `@[fhe]` function to homomorphic gates with noise
// bounds; --emit fhe writes the lowered circuit.
func fheLower(v *domains.View) (domainOutcome, bool, error) {
	cs, checked, err := fheCircuits(v)
	if err != nil || len(cs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, len(cs))
	for i, c := range cs {
		_, budget, err := c.Plan()
		if err != nil {
			return domainOutcome{}, true, err
		}
		record[i] = map[string]any{"decl": c.Decl, "result": map[string]any{
			"gates": c.Count(), "depth": c.Depth(), "noise_budget_bits": budget, "validated_inputs": checked[i]}}
	}
	return domainOutcome{artifact: record}, true, nil
}

// emitFHE writes the module's single FHE circuit: the scheme parameters,
// the gates with their static noise bounds and the output wire.
func emitFHE(v *domains.View) ([]byte, error) {
	cs, _, err := fheCircuits(v)
	if err != nil {
		return nil, err
	}
	if err := single("fhe", "@[fhe] function", len(cs)); err != nil {
		return nil, err
	}
	c := cs[0]
	bounds, budget, err := c.Plan()
	if err != nil {
		return nil, err
	}
	gates := make([]any, len(c.Gates))
	for i, g := range c.Gates {
		gate := map[string]any{"out": g.Out, "op": g.Op.String(), "noise_bits": bounds[i].Bits}
		if g.Op == fhe.Const {
			gate["bit"] = g.Bit
		} else {
			gate["in"] = g.Ins
		}
		gates[i] = gate
	}
	return json.MarshalIndent(map[string]any{
		"scheme": "DGHV", "function": c.Decl, "eta": c.Eta, "rho": c.Rho, "inputs": c.Inputs,
		"gates": gates, "output": c.Output, "noise_budget_bits": budget,
	}, "", " ")
}

// mpcPrograms lowers every `@[mpc]` function and validates the simulated
// protocol against the function.
func mpcPrograms(v *domains.View) ([]*mpc.Program, []mpc.Result, error) {
	ps, err := mpc.Extract(v)
	if err != nil {
		return nil, nil, err
	}
	rs := make([]mpc.Result, len(ps))
	for i, p := range ps {
		if rs[i], err = p.Validate(); err != nil {
			return nil, nil, err
		}
	}
	return ps, rs, nil
}

// mpcLower lowers every `@[mpc]` function to its share-and-message
// protocol; --emit mpc writes it.
func mpcLower(v *domains.View) (domainOutcome, bool, error) {
	ps, rs, err := mpcPrograms(v)
	if err != nil || len(ps) == 0 {
		return domainOutcome{}, err != nil, err
	}
	record := make([]any, len(ps))
	for i, p := range ps {
		record[i] = map[string]any{"decl": p.Decl, "result": map[string]any{
			"parties": p.Parties, "operations": len(p.Ops), "messages": len(rs[i].Messages),
			"triples": rs[i].Triples, "rounds": rs[i].Rounds}}
	}
	return domainOutcome{artifact: record}, true, nil
}

// emitMPC writes the module's single protocol: the parties' inputs, the
// operations with the round of each multiplication, and the message
// schedule.
func emitMPC(v *domains.View) ([]byte, error) {
	ps, rs, err := mpcPrograms(v)
	if err != nil {
		return nil, err
	}
	if err := single("mpc", "@[mpc] function", len(ps)); err != nil {
		return nil, err
	}
	p, r := ps[0], rs[0]
	ops := make([]any, len(p.Ops))
	for i, o := range p.Ops {
		op := map[string]any{"out": o.Out, "kind": o.Kind.String(), "in": o.Ins}
		if o.Kind == mpc.Scale || o.Kind == mpc.Const {
			op["k"] = strconv.FormatUint(o.K, 10)
		}
		if round, ok := r.Round[o.Out]; ok {
			op["round"] = round
		}
		ops[i] = op
	}
	return json.MarshalIndent(map[string]any{
		"function": p.Decl, "parties": p.Parties, "inputs": p.Inputs, "ops": ops, "output": p.Output,
		"rounds": r.Rounds, "triples": r.Triples, "messages": r.Messages,
	}, "", " ")
}
