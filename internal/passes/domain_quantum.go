package passes

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/quantum"
)

// The quantum passes read the qubit dataflow of functions over
// std::quantum (quantum.Extract): §15.9 no-cloning, §43.3 distributed
// quantum computing, §32.3 fault-tolerant compilation.
var quantumDomain = domainTable{
	location: "internal/domains/quantum",
	effects:  []string{"Net", "QEC", "Quantum"},
	passes: map[string]domainPass{
		"quantum-linear-check":    {class: Check, run: eachCircuit(linearCheck)},
		"dqc-partition":           {class: Report, run: dqcReport(partitionReport)},
		"epr-schedule":            {class: Report, run: dqcReport(eprReport)},
		"topology-map":            {class: Report, run: dqcReport(topologyReport)},
		"telegate-lower":          {class: Transform, run: rewriteCircuits(telegateLower)},
		"qubit-lifetime-milp":     {class: Transform, run: rewriteCircuits(lifetimeLower)},
		"pauli-frame-lower":       {class: Transform, run: rewriteCircuits(pauliFrameLower)},
		"network-program-lower":   {class: Artifact, run: artifactOf(nodePrograms)},
		"dqc-verify":              {class: Check, run: eachCircuit(dqcVerify)},
		"bell-protocol-check":     {class: Check, run: eachCircuit(bellCheck)},
		"qec-code-typecheck":      {class: Check, run: eachCode(codeTypecheck)},
		"distance-proof-check":    {class: Check, run: eachCode(distanceCheck)},
		"syndrome-extract-verify": {class: Check, run: eachCode(syndromeCheck)},
		"decoder-interface-check": {class: Check, run: decoderCheck},
		"magic-state-plan":        {class: Artifact, run: artifactOf(magicPlans)},
		"surface-map":             {class: Artifact, run: artifactOf(surfaceMaps)},
		"qft-resource-grade":      {class: Report, run: qftResourceGrade},
	},
	emitters: map[string]domainEmitter{
		"qasm":    emitQASM,
		"qnode":   emitJSON(nodePrograms),
		"magic":   emitJSON(magicPlans),
		"surface": emitJSON(surfaceMaps),
	},
}

// eachCircuit runs a check on every circuit; its record is the check's
// result per declaration.
func eachCircuit(fn func(*domains.View, quantum.Circuit) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		cs, err := quantum.Extract(v)
		if err != nil || len(cs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(cs))
		for _, c := range cs {
			r, err := fn(v, c)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": c.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// eachCode runs a check on every declared stabilizer code.
func eachCode(fn func(quantum.Code) (any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		cs, err := quantum.ExtractCodes(v)
		if err != nil || len(cs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(cs))
		for _, c := range cs {
			r, err := fn(c)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": c.Decl, "result": r})
		}
		return domainOutcome{artifact: record}, true, nil
	}
}

// linearCheck enforces multiplicity exactly 1 on qubits (§15.9): the QTT
// kernel already rejects a qubit used twice; the circuit extraction
// rejects one used after a measurement consumed it, and here a qubit the
// function drops without measuring or returning it is rejected at its
// origin — a discarded qubit leaves its entanglement behind.
func linearCheck(_ *domains.View, c quantum.Circuit) (any, error) {
	if len(c.Dropped) > 0 {
		w := c.Dropped[0]
		return nil, domains.Diagnostic(quantum.DiagCode, c.Origins[w], "%s: qubit wire %d is dropped: a qubit is measured or returned exactly once", c.Decl, w)
	}
	return map[string]any{"qubits": c.N, "bits": c.Bits}, nil
}

// distribution is a circuit placed on the program's network.
type distribution struct {
	net  quantum.Network
	part []int
	cut  int
}

func distribute(v *domains.View, c quantum.Circuit) (distribution, error) {
	net, err := quantum.ExtractNetwork(v)
	if err != nil {
		return distribution{}, err
	}
	units := net.Units
	for _, u := range c.Units {
		units = max(units, u+1)
	}
	part, cut := quantum.Partition(c, units)
	return distribution{net: net, part: part, cut: cut}, nil
}

// dqcReport writes a distributed-compilation plan per circuit into the
// manifest: the plans place the circuit, the program text is unchanged
// (telegate-lower rewrites it).
func dqcReport(fn func(quantum.Circuit, distribution) (map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		cs, err := quantum.Extract(v)
		if err != nil || len(cs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		record := make([]any, 0, len(cs))
		fields := make(map[string]any, len(cs))
		for _, c := range cs {
			d, err := distribute(v, c)
			if err != nil {
				return domainOutcome{}, true, err
			}
			r, err := fn(c, d)
			if err != nil {
				return domainOutcome{}, true, err
			}
			record = append(record, map[string]any{"decl": c.Decl, "result": r})
			fields[c.Decl] = r
		}
		return domainOutcome{artifact: record, fields: fields}, true, nil
	}
}

func uints(xs []int) []any {
	out := make([]any, len(xs))
	for i, x := range xs {
		out[i] = uint64(x)
	}
	return out
}

func partitionReport(c quantum.Circuit, d distribution) (map[string]any, error) {
	load := make([]int, d.net.Units)
	for _, u := range d.part {
		if u >= len(load) {
			load = append(load, make([]int, u+1-len(load))...)
		}
		load[u]++
	}
	return map[string]any{"assignment": uints(d.part), "remote_gates": uint64(d.cut), "load": uints(load)}, nil
}

func eprReport(c quantum.Circuit, d distribution) (map[string]any, error) {
	plan, cost, err := quantum.ScheduleEPR(c, d.part, d.net)
	if err != nil {
		return nil, err
	}
	steps := make([]any, len(plan))
	for i, e := range plan {
		steps[i] = uints([]int{e.Gate, e.Link[0], e.Link[1], e.Step})
	}
	return map[string]any{"pairs": steps, "epr_cost": uint64(cost)}, nil
}

func topologyReport(c quantum.Circuit, d distribution) (map[string]any, error) {
	phi, cost := quantum.MapTopology(c, d.part, d.net)
	return map[string]any{"placement": uints(phi), "communication_cost": uint64(cost)}, nil
}

// rewriteCircuits replaces each circuit's function by the CORE of its
// rewritten circuit (quantum.Function); the kernel re-admits the module.
// fn returns the rewritten circuit, the map of the original bits to its
// bits (nil: the same) and the bits whose recorded value is negated, after
// proving the rewrite correct.
func rewriteCircuits(fn func(*domains.View, quantum.Circuit) (quantum.Circuit, []int, map[int]bool, map[string]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		cs, err := quantum.Extract(v)
		if err != nil || len(cs) == 0 {
			return domainOutcome{}, err != nil, err
		}
		out := *v.Data
		out.Decls = slices.Clone(v.Data.Decls)
		record := make([]any, 0, len(cs))
		for _, c := range cs {
			rc, bitOf, flip, r, err := fn(v, c)
			if err != nil {
				return domainOutcome{}, true, err
			}
			d, err := quantum.Function(rc, bitOf, flip)
			if err != nil {
				return domainOutcome{}, true, err
			}
			i := slices.IndexFunc(out.Decls, func(d core.Decl) bool { return d.Name == c.Decl })
			out.Decls[i] = d
			record = append(record, map[string]any{"decl": c.Decl, "result": r})
		}
		return domainOutcome{artifact: record, module: &out}, true, nil
	}
}

// telegateLower replaces every gate between qubits on different units by
// the TeleGate protocol, proved by quantum.VerifyLowering.
func telegateLower(v *domains.View, c quantum.Circuit) (quantum.Circuit, []int, map[int]bool, map[string]any, error) {
	d, err := distribute(v, c)
	if err != nil {
		return c, nil, nil, nil, err
	}
	l, err := quantum.LowerTeleGates(c, d.part)
	if err != nil {
		return c, nil, nil, nil, err
	}
	if err := quantum.VerifyLowering(c, d.part, l); err != nil {
		return c, nil, nil, nil, err
	}
	return l.Circuit, nil, nil, map[string]any{"telegates": uint64(len(l.Instances)), "operations": uint64(len(l.Circuit.Gates))}, nil
}

// lifetimeLower reorders the circuit to its lifetime-minimal schedule
// (quantum.Reschedule, proved by quantum.SameOrder).
func lifetimeLower(_ *domains.View, c quantum.Circuit) (quantum.Circuit, []int, map[int]bool, map[string]any, error) {
	out, times, total, err := quantum.Reschedule(c)
	if err != nil {
		return c, nil, nil, nil, err
	}
	return out, nil, nil, map[string]any{"times": uints(times), "total_lifetime": uint64(total)}, nil
}

// pauliFrameLower moves Pauli gates into the frame (quantum.PauliFrame).
// Every rewrite is proved by the gate-local frame certificate
// (quantum.VerifyPauliFrame) and, up to quantum.MaxVerifyQubits, also by
// simulating both channels (quantum.Equivalent); a rewrite neither proves
// is refused.
func pauliFrameLower(_ *domains.View, c quantum.Circuit) (quantum.Circuit, []int, map[int]bool, map[string]any, error) {
	out, flip, err := quantum.PauliFrame(c)
	if err != nil {
		return c, nil, nil, nil, err
	}
	if err := quantum.VerifyPauliFrame(c, out, flip); err != nil {
		return c, nil, nil, nil, err
	}
	simulated := true
	if err := quantum.Equivalent(c, out, nil, flip); err != nil {
		if !errors.Is(err, quantum.ErrTooLarge) {
			return c, nil, nil, nil, err
		}
		simulated = false
	}
	flipped := make([]int, 0, len(flip))
	for b := range c.Bits {
		if flip[b] {
			flipped = append(flipped, b)
		}
	}
	return out, nil, flip, map[string]any{"gates": uint64(len(out.Gates)), "flipped_bits": uints(flipped), "certified": true, "simulated": simulated}, nil
}

// dqcVerify proves the distributed program the units run (quantum.
// VerifyNodePrograms: the parallel composition of the node programs is
// deadlock-free, every step meets its Hoare condition and the network
// computes the lowered circuit), with the lowered circuit proved to
// implement the original (quantum.VerifyLowering).
func dqcVerify(v *domains.View, c quantum.Circuit) (any, error) {
	d, err := distribute(v, c)
	if err != nil {
		return nil, err
	}
	l, err := quantum.LowerTeleGates(c, d.part)
	if err != nil {
		return nil, err
	}
	if err := quantum.VerifyLowering(c, d.part, l); err != nil {
		return nil, err
	}
	steps, err := quantum.VerifyNodePrograms(c, l)
	return map[string]any{"telegates": uint64(len(l.Instances)), "network_steps": uint64(steps)}, err
}

func bellCheck(v *domains.View, c quantum.Circuit) (any, error) {
	net, err := quantum.ExtractNetwork(v)
	if err != nil {
		return nil, err
	}
	if err := quantum.CheckBellProtocol(c, net); err != nil {
		return nil, err
	}
	return map[string]any{"pairs": uint64(len(c.Pairs))}, nil
}

func codeTypecheck(c quantum.Code) (any, error) {
	if err := c.Typecheck(); err != nil {
		return nil, err
	}
	return map[string]any{"n": uint64(c.N), "k": uint64(c.K())}, nil
}

// distanceCheck proves the code's distance and requires the declared one.
func distanceCheck(c quantum.Code) (any, error) {
	d, err := c.Distance()
	if err != nil {
		return nil, domains.Diagnostic(quantum.DiagCode, c.Span, "%v", err)
	}
	if c.Claimed != d {
		return nil, domains.Diagnostic(quantum.DiagCode, c.DistSpan, "%s: declared distance %d, proved %d", c.Decl, c.Claimed, d)
	}
	return map[string]any{"distance": uint64(d)}, nil
}

// syndromeCheck proves the extraction circuits measure the generators and
// distinguish the errors the declared distance promises to correct.
func syndromeCheck(c quantum.Code) (any, error) {
	if err := c.VerifySyndromeExtraction(c.Claimed); err != nil {
		return nil, domains.Diagnostic(quantum.DiagCode, c.DistSpan, "%v", err)
	}
	return map[string]any{"generators": uint64(len(c.Stabilizer)), "distance": uint64(c.Claimed)}, nil
}

func decoderCheck(v *domains.View) (domainOutcome, bool, error) {
	cs, err := quantum.Extract(v)
	if err != nil {
		return domainOutcome{}, true, err
	}
	codes, err := quantum.ExtractCodes(v)
	if err != nil {
		return domainOutcome{}, true, err
	}
	var record []any
	for _, c := range cs {
		if len(c.Decoders) == 0 {
			continue
		}
		if err := quantum.CheckDecoderInterface(c, codes); err != nil {
			return domainOutcome{}, true, err
		}
		record = append(record, map[string]any{"decl": c.Decl, "result": map[string]any{"decoders": uint64(len(c.Decoders))}})
	}
	return domainOutcome{artifact: record}, record != nil, nil
}

// artifactOf runs an artifact builder as a pass: its record is the
// validated artifact --emit writes, as maps.
func artifactOf(build func(*domains.View) ([]any, error)) domainRun {
	return func(v *domains.View) (domainOutcome, bool, error) {
		r, err := build(v)
		if err != nil || len(r) == 0 {
			return domainOutcome{}, err != nil, err
		}
		rec, err := jsonRecord(r)
		if err != nil {
			return domainOutcome{}, true, err
		}
		return domainOutcome{artifact: rec}, true, nil
	}
}

// jsonRecord is the CBOR record of a JSON artifact: its objects as maps,
// its numbers (all integral) as integers.
func jsonRecord(v any) (any, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var out any
	if err := dec.Decode(&out); err != nil {
		return nil, err
	}
	var conv func(any) (any, error)
	conv = func(x any) (any, error) {
		switch x := x.(type) {
		case json.Number:
			return x.Int64()
		case []any:
			for i := range x {
				var err error
				if x[i], err = conv(x[i]); err != nil {
					return nil, err
				}
			}
		case map[string]any:
			for k := range x {
				var err error
				if x[k], err = conv(x[k]); err != nil {
					return nil, err
				}
			}
		}
		return x, nil
	}
	return conv(out)
}

// emitJSON writes an artifact builder's records as JSON for --emit.
func emitJSON(build func(*domains.View) ([]any, error)) domainEmitter {
	return func(v *domains.View) ([]byte, error) {
		r, err := build(v)
		if err != nil {
			return nil, err
		}
		if len(r) == 0 {
			return nil, fmt.Errorf("the module has nothing for this artifact")
		}
		var b bytes.Buffer
		enc := json.NewEncoder(&b)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		if err := enc.Encode(r); err != nil {
			return nil, err
		}
		return b.Bytes(), nil
	}
}

// nodePrograms lowers every circuit to QNodeOS-style per-unit programs,
// checked by quantum.VerifyLowering and by every received bit being sent.
func nodePrograms(v *domains.View) ([]any, error) {
	cs, err := quantum.Extract(v)
	if err != nil {
		return nil, err
	}
	var out []any
	for _, c := range cs {
		d, err := distribute(v, c)
		if err != nil {
			return nil, err
		}
		l, err := quantum.LowerTeleGates(c, d.part)
		if err != nil {
			return nil, err
		}
		if err := quantum.VerifyLowering(c, d.part, l); err != nil {
			return nil, err
		}
		units := len(d.part)
		for _, u := range d.part {
			units = max(units, u+1)
		}
		programs := quantum.NodePrograms(l, units)
		list := make([]any, len(programs))
		for i, p := range programs {
			list[i] = p
		}
		out = append(out, map[string]any{"decl": c.Decl, "units": list})
	}
	return out, nil
}

// magicPlans sizes the magic-state factories of every circuit; the plan
// is checked against the circuit's own T layers.
func magicPlans(v *domains.View) ([]any, error) {
	cs, err := quantum.Extract(v)
	if err != nil {
		return nil, err
	}
	d, err := codeDistance(v)
	if err != nil {
		return nil, err
	}
	var out []any
	for _, c := range cs {
		p := quantum.PlanMagicStates(c, d)
		if err := p.Check(c, d); err != nil {
			return nil, err
		}
		out = append(out, map[string]any{"decl": c.Decl, "t_count": p.TCount, "t_depth": p.TDepth, "max_per_step": p.MaxPerStep,
			"factories": p.Factories, "qubits": p.Qubits, "cycles": p.Cycles, "distance": d})
	}
	return out, nil
}

// surfaceMaps places every circuit's qubits as surface-code patches; the
// layout is checked to be a placement whose routing cost is the one
// claimed.
func surfaceMaps(v *domains.View) ([]any, error) {
	cs, err := quantum.Extract(v)
	if err != nil {
		return nil, err
	}
	var out []any
	for _, c := range cs {
		l := quantum.MapSurface(c)
		if err := l.Check(c); err != nil {
			return nil, err
		}
		out = append(out, map[string]any{"decl": c.Decl, "side": l.Side, "position": l.Position, "routing": l.Routing})
	}
	return out, nil
}

// codeDistance is the proved distance of the program's first code, or 3
// without one.
func codeDistance(v *domains.View) (int, error) {
	cs, err := quantum.ExtractCodes(v)
	if err != nil || len(cs) == 0 {
		return 3, err
	}
	return cs[0].Distance()
}

// qftResourceGrade grades every circuit's fault-tolerant resources under
// the program's code distance and reports them in the manifest, per
// declaration.
func qftResourceGrade(v *domains.View) (domainOutcome, bool, error) {
	cs, err := quantum.Extract(v)
	if err != nil || len(cs) == 0 {
		return domainOutcome{}, err != nil, err
	}
	d, err := codeDistance(v)
	if err != nil {
		return domainOutcome{}, true, err
	}
	record := make([]any, 0, len(cs))
	fields := make(map[string]any, len(cs))
	for _, c := range cs {
		r := quantum.Grade(c, d)
		grade := map[string]any{
			"logical_qubits": uint64(r.Logical), "ancilla_qubits": uint64(r.Ancilla), "physical_qubits": uint64(r.Physical),
			"t_count": uint64(r.TCount), "clifford_count": uint64(r.Clifford), "depth": uint64(r.Depth),
			"distance": uint64(r.Distance), "latency_cycles": uint64(r.Latency), "bandwidth": uint64(r.Bandwidth),
		}
		record = append(record, map[string]any{"decl": c.Decl, "result": grade})
		fields[c.Decl] = grade
	}
	return domainOutcome{artifact: record, fields: fields}, true, nil
}

// emitQASM writes the module's single circuit as OpenQASM 3. The text is
// read back (quantum.ParseQASM) and must be exactly the circuit's
// operations, Bell pairs spelled out.
func emitQASM(v *domains.View) ([]byte, error) {
	circuits, err := quantum.Extract(v)
	if err != nil {
		return nil, err
	}
	if err := single("qasm", "quantum circuit", len(circuits)); err != nil {
		return nil, err
	}
	c := circuits[0]
	text, err := quantum.QASM(c)
	if err != nil {
		return nil, err
	}
	back, err := quantum.ParseQASM(text)
	if err != nil {
		return nil, err
	}
	want := c.Expand()
	if back.N != want.N || back.Bits != want.Bits || len(back.Gates) != len(want.Gates) {
		return nil, fmt.Errorf("qasm: the program read back has %d qubits, %d bits and %d operations, the circuit %d, %d and %d",
			back.N, back.Bits, len(back.Gates), want.N, want.Bits, len(want.Gates))
	}
	for i := range want.Gates {
		a, b := want.Gates[i], back.Gates[i]
		if a.Name != b.Name || !slices.Equal(a.Qubits, b.Qubits) || a.Name == "measure" && a.Bit != b.Bit ||
			(a.Cond == nil) != (b.Cond == nil) || a.Cond != nil && *a.Cond != *b.Cond {
			return nil, fmt.Errorf("qasm: operation %d reads back as %s %v, the circuit has %s %v", i, b.Name, b.Qubits, a.Name, a.Qubits)
		}
	}
	return []byte(text), nil
}
