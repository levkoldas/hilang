package backend

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"
	"strconv"
	"strings"
	"sync"

	"hilang/internal/bv"
	"hilang/internal/cert"
	"hilang/internal/hash"
	"hilang/internal/vg"
)

// Stage ids of the validation records: the optimization and lowering
// passes, then the checks.
const (
	stageBuild    = "build"
	stageAegraph  = "aegraph"
	stageVector   = "vectorize"
	stageCFG      = "cfg"
	stageSCCP     = "sccp"
	stageRanges   = "ranges"
	stageMemory   = "memory"
	stageIndvars  = "indvars"
	stageUnroll   = "unroll"
	stageDCE      = "dce"
	stageCalls    = "calls"
	stageInline   = "inline"
	stageSuperopt = "superopt"
	stageAndNot   = "andnot"
	// stageTestBranch fuses an and into the branch testing it (testbranch.go).
	stageTestBranch = "test-branch"
	stageOverflow   = "overflow"
	// stageTailCalls gives every call in tail position a return of its
	// own, at every optimization level (tailcalls.go).
	stageTailCalls = "tail-calls"
	// stageBPFStack places an eBPF module's allocations in stack frames
	// (bpf_stack.go).
	stageBPFStack = "bpf-stack"
	// stageCallSummary checks every function against the call summary
	// the provers model its calls by (callsummary.go).
	stageCallSummary = "call-summary"
	stageRegions     = "regions"
	stageLower       = "lower"
	stageRegalloc    = "regalloc"
	stageSchedule    = "schedule"
	// stageEncode validates the machine code of each function against
	// its allocated MIR (mcvalidate.go, mclift.go).
	stageEncode = "encode"
	stageLayout = "layout"
	// stagePipeline validates one optimizeFunction call as a whole; its
	// passes record only their hashes and rule claims.
	stagePipeline = "pipeline"

	stageCT        = "ct"
	stageCFProtect = "cf-protect"
	stageFlow      = "flow"
	stageNoAlloc   = "noalloc"
	stageSize      = "size"
	stageTypes     = "types"
	stageSSA       = "ssa"
	stageLIR       = "lir"
)

// Claim relations of validation records beyond the rule relations.
const (
	relChecked     = "checked"
	relTensorEqual = "tensor-equal"
	// relValueGraph: a value-graph translation validation proof; the
	// payload is the encoded shared graph and the two outcome roots.
	relValueGraph = "value-graph"
	// relMachineValueGraph: relValueGraph between a function's allocated
	// MIR and its lifted machine code (same payload format).
	relMachineValueGraph = "machine-value-graph"
	// relReference: a build-stage function is its reference lowering
	// (reference.go), proved by the claim's checker from the payload's
	// CORE module and function texts (encodeBuildPayload).
	relReference = "reference-lowering"
	// relBlockOrder: the after function is the before function with its
	// blocks permuted, the entry block first in both; the payload is the
	// two texts separated by a NUL byte.
	relBlockOrder = "block-order"
	// relCallSummary: a function does no more than its call summary, its
	// callees doing what theirs say; the payload is the summaries and the
	// function's text (callSummaryPayload).
	relCallSummary = "call-summary"
)

// blockOrderProof proves a reordering of before's blocks equivalent: MIR
// control flow names its targets and has no fallthrough, so only the entry
// block's position carries meaning.
func blockOrderProof(before, after *Function) (ruleClaim, bool) {
	payload := before.appendText(nil)
	payload = after.appendText(append(payload, 0))
	if checkBlockOrder(before, after) != nil {
		return ruleClaim{}, false
	}
	return ruleClaim{relation: relBlockOrder, lhs: payload}, true
}

// checkBlockOrderPayload re-checks a block-order claim and verifies digest binding.
func checkBlockOrderPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	b, a, ok := strings.Cut(string(payload), "\x00")
	if !ok {
		return fmt.Errorf("backend: block-order claim: want two texts")
	}
	before, err := ParseFunction(b)
	if err != nil {
		return err
	}
	after, err := ParseFunction(a)
	if err != nil {
		return err
	}
	if beforeHash != (hash.Hash{}) && before.Hash() != beforeHash {
		return fmt.Errorf("backend: block-order claim: before function does not match claim digest")
	}
	if afterHash != (hash.Hash{}) && after.Hash() != afterHash {
		return fmt.Errorf("backend: block-order claim: after function does not match claim digest")
	}
	return checkBlockOrder(before, after)
}

// checkBlockOrder checks that after has before's header and exactly
// before's blocks, by label and text, with the same entry block.
func checkBlockOrder(before, after *Function) error {
	if string(before.appendHeader(nil)) != string(after.appendHeader(nil)) {
		return fmt.Errorf("backend: block-order claim: the headers differ")
	}
	if len(before.Blocks) != len(after.Blocks) || len(before.Blocks) == 0 || before.Blocks[0].Label != after.Blocks[0].Label {
		return fmt.Errorf("backend: block-order claim: not a permutation keeping the entry block")
	}
	text := func(b *Block) string {
		one := Function{Blocks: []Block{*b}}
		return string(one.appendBody(nil))
	}
	blocks := make(map[string]string, len(before.Blocks))
	for i := range before.Blocks {
		blocks[before.Blocks[i].Label] = text(&before.Blocks[i])
	}
	if len(blocks) != len(before.Blocks) {
		return fmt.Errorf("backend: block-order claim: duplicate labels")
	}
	for i := range after.Blocks {
		b := &after.Blocks[i]
		want, ok := blocks[b.Label]
		if !ok || want != text(b) {
			return fmt.Errorf("backend: block-order claim: block %q differs", b.Label)
		}
		delete(blocks, b.Label)
	}
	return nil
}

// valueGraphProof proves after equivalent to before by value-graph
// translation validation (internal/vg), calls modelled by calls, and
// returns the claim.
func valueGraphProof(before, after *Function, calls callSummaries) (ruleClaim, bool) {
	if !before.Signature().Equal(after.Signature()) {
		return ruleClaim{}, false
	}
	g := &vg.Graph{}
	ra, ok := valueGraph(g, before, calls)
	if !ok {
		return ruleClaim{}, false
	}
	rb, ok := valueGraph(g, after, calls)
	if !ok || !vg.Prove(g, ra, rb, vgBudget) {
		return ruleClaim{}, false
	}
	payload := binary.AppendUvarint(g.Encode(), uint64(ra))
	return ruleClaim{relation: relValueGraph, lhs: binary.AppendUvarint(payload, uint64(rb))}, true
}

// instCount is the number of instructions of fn.
func instCount(fn *Function) int {
	n := 0
	for i := range fn.Blocks {
		n += len(fn.Blocks[i].Insts)
	}
	return n
}

// PassValidation records one stage's effect on one function: the
// canonical text hashes before and after, and the claims that justify the
// change. Proofs holds the payload of each claim (nil when the claim has
// none); Claims[i].Proof is its content address. The payloads are not part
// of the report's encoding: a manifest embeds each distinct payload once
// (Validation.Payloads) and the records address them through their claims,
// so a payload shared by many records is not repeated in every one.
// Unverified is set, with the reason, on the record of a lowering stage no
// prover proves: such a stage cannot be undone, its claims (if any) prove
// parts of it only, and no certificate covers it — the compiler reports
// the pass unverified.
type PassValidation struct {
	Pass       string
	Function   string
	Before     hash.Hash
	After      hash.Hash
	Claims     []cert.Claim
	Proofs     [][]byte `cbor:"-"`
	Unverified string
}

// claimOf rebuilds a claim from its relation and hashes (before, after,
// solver, proof).
func claimOf(relation string, hs [4]hash.Hash) cert.Claim {
	return cert.Claim{Relation: relation, Before: hs[0], After: hs[1], Solver: hs[2], Proof: hs[3]}
}

func (v *PassValidation) claim(relation string, payload []byte) {
	var digest hash.Hash
	if payload != nil {
		digest = hash.Bytes(payload)
	}
	v.claimDigest(relation, payload, digest)
}

// claimDigest is claim of a payload whose digest the caller computed
// (hash.Bytes(payload), or zero for none): a payload many records share
// is hashed once.
func (v *PassValidation) claimDigest(relation string, payload []byte, digest hash.Hash) {
	v.Claims = append(v.Claims, cert.Claim{Relation: relation, Before: v.Before, After: v.After, Proof: digest})
	v.Proofs = append(v.Proofs, payload)
}

// mirSnapshot packs a body into reusable storage. Every block, operand
// list, and phi list has its own capacity-bounded slice.
type mirSnapshot struct {
	blocks []Block
	insts  []Inst
	args   []Value
	phis   []PhiArg
}

func resizeSnapshot[T any](buf []T, n int) []T {
	if cap(buf) < n {
		return make([]T, n)
	}
	return buf[:n]
}

// capture copies the body; the next capture invalidates the result.
// For hashing, keepEmptyPhi preserves an explicit [] in the MIR text.
func (s *mirSnapshot) capture(fn *Function, keepEmptyPhi bool) Function {
	blocks := fn.Blocks
	nInst, nArg, nPhi := 0, 0, 0
	for i := range blocks {
		nInst += len(blocks[i].Insts)
		for j := range blocks[i].Insts {
			in := &blocks[i].Insts[j]
			nArg += len(in.Args)
			nPhi += len(in.Phi)
		}
	}
	s.blocks = resizeSnapshot(s.blocks, len(blocks))
	s.insts = resizeSnapshot(s.insts, nInst)
	s.args = resizeSnapshot(s.args, nArg)
	s.phis = resizeSnapshot(s.phis, nPhi)
	ip, ap, pp := 0, 0, 0
	for i := range blocks {
		dst := &s.blocks[i]
		*dst = blocks[i]
		if end := ip + len(dst.Insts); end != ip {
			insts := s.insts[ip:end:end]
			copy(insts, dst.Insts)
			dst.Insts, ip = insts, end
		} else {
			dst.Insts = []Inst{}
		}
		for j := range dst.Insts {
			in := &dst.Insts[j]
			if end := ap + len(in.Args); end != ap {
				args := s.args[ap:end:end]
				copy(args, in.Args)
				in.Args, ap = args, end
			} else if in.Args != nil {
				in.Args = []Value{}
			}
			if end := pp + len(in.Phi); end != pp {
				phi := s.phis[pp:end:end]
				copy(phi, in.Phi)
				in.Phi, pp = phi, end
			} else if !keepEmptyPhi {
				in.Phi = nil
			} else if in.Phi != nil {
				in.Phi = []PhiArg{}
			}
		}
	}
	out := *fn
	out.Blocks = s.blocks
	if out.Blocks == nil {
		out.Blocks = []Block{}
	}
	return out
}

// cloneFunction owns an independent snapshot of fn's body.
func cloneFunction(fn *Function) *Function {
	var scratch mirSnapshot
	out := scratch.capture(fn, false)
	return &out
}

// symbolicProof proves two symbolic outcomes equal, the kind and the value
// separately, returning one claim per pair with its prover's relation and
// payload (the canonical encodings of both sides).
func symbolicProof(before, after symbolicPair) ([]ruleClaim, bool) {
	if !before.ok || !after.ok {
		return nil, false
	}
	var claims []ruleClaim
	for _, pair := range [...][2]*bv.Expr{{before.kind, after.kind}, {before.value, after.value}} {
		b, a, _ := bv.Canonical(pair[0], pair[1])
		relation, ok := bv.Equivalent(b, a, bv.ClaimLimit)
		if !ok {
			return nil, false
		}
		claims = append(claims, ruleClaim{relation: relation, lhs: b.Encode(), rhs: a.Encode()})
	}
	return claims, true
}

// symbolicDisproof evaluates two symbolic outcomes on 64 splitmix64
// parameter vectors seeded by seed and returns a vector on which they
// differ.
func symbolicDisproof(before, after symbolicPair, params int, seed hash.Hash) ([]uint64, bool) {
	x := binary.LittleEndian.Uint64(seed[:8])
	for range 64 {
		v := make([]uint64, params)
		for i := range v {
			x += 0x9E3779B97F4A7C15
			z := x
			z = (z ^ z>>30) * 0xBF58476D1CE4E5B9
			z = (z ^ z>>27) * 0x94D049BB133111EB
			v[i] = z ^ z>>31
		}
		if bv.Eval(before.kind, v) != bv.Eval(after.kind, v) || bv.Eval(before.value, v) != bv.Eval(after.value, v) {
			return v, true
		}
	}
	return nil, false
}

// disproofRuns and disproofFuel bound interpretedDisproof: argument
// vectors tried, and instructions per run; refutationFuel bounds each
// run of refuted.
const (
	disproofRuns   = 16
	disproofFuel   = 200_000
	refutationFuel = 20_000
)

// disproofArgs fills args for run: every argument 0, 1, 5 and −1 in the
// first four runs, splitmix64 values continuing from *x after them.
func disproofArgs(args []uint64, run int, x *uint64) {
	for i := range args {
		if run < 4 {
			args[i] = [4]uint64{0, 1, 5, ^uint64(0)}[run]
			continue
		}
		*x += 0x9E3779B97F4A7C15
		z := *x
		z = (z ^ z>>30) * 0xBF58476D1CE4E5B9
		z = (z ^ z>>27) * 0x94D049BB133111EB
		args[i] = z ^ z>>31
	}
}

// disproofRunsFor is the number of argument vectors a disproof tries for
// a function of params parameters: every vector of a function without
// parameters is the empty one.
func disproofRunsFor(params int) int {
	if params == 0 {
		return 1
	}
	return disproofRuns
}

// interpretedDisproof searches for a counterexample to a change no prover
// proved: it runs before and after in m (each calling itself
// recursively, the other functions as they are) on small and splitmix64
// argument vectors seeded by seed, which are also the command-line
// arguments, and — when they read the command line (the entry wrapper)
// — with no arguments on each of m's argvProbes; it returns the input on
// which their outcomes (how they ended, the value, the system calls)
// differ. Runs out of fuel decide nothing. A search only refutes: finding
// nothing proves nothing.
func interpretedDisproof(m *Module, before, after *Function, seed hash.Hash) (string, bool) {
	if m == nil {
		return "", false
	}
	outcomeOf := func(fn *Function, args []uint64, argv []string) (outcome, bool) {
		in := newInterpreter(m, nil)
		in.argv, in.replacement = argv, fn
		in.indexFunctions()
		in.resetRun(disproofFuel)
		o, err := in.callOutcome(fn, args)
		return o, err == nil && o.kind != outFuel
	}
	differ := func(args []uint64, argv []string) bool {
		ob, okb := outcomeOf(before, args, argv)
		if !okb {
			return false // this input decides nothing: after need not run
		}
		oa, oka := outcomeOf(after, args, argv)
		return oka && !ob.equal(oa)
	}
	x := binary.LittleEndian.Uint64(seed[:8])
	for run := range disproofRunsFor(len(before.Params)) {
		args := make([]uint64, len(before.Params))
		disproofArgs(args, run, &x)
		if differ(args, decimalArgv(args)) {
			return fmt.Sprint(args), true
		}
	}
	if usesOp(before, OpArgv) || usesOp(after, OpArgv) {
		args := make([]uint64, len(before.Params))
		for _, argv := range m.argvProbes {
			if differ(args, argv) {
				return fmt.Sprintf("the command line %q", argv), true
			}
		}
	}
	return "", false
}

// refuted searches for a counterexample to a change before any prover
// runs: before and after each run alone on the argument vectors of
// interpretedDisproof (seeded by seed). A self call runs the same
// version; a call to another function or a constant's address (which
// need the module), a fault of an unchecked operation (which the
// provers treat as total) and running out of refutationFuel decide
// nothing. Runs that both return or exit, with another value or other
// system calls, refute the change: the provers are sound for this
// semantics (loads read any address, calls are uninterpreted), so none
// of them would prove it. settled reports that every run of both
// returned or exited, alike, and that neither reads the command line
// (whose probes are the module's): then interpretedDisproof over a
// module without constants finds nothing either (agreed).
func refuted(before, after *Function, seed hash.Hash) (refutes, settled bool) {
	if !runsAlone(before) || !runsAlone(after) {
		return false, false
	}
	// One interpreter per side: an outcome's trace is its interpreter's.
	ib, ia := newInterpreter(&Module{}, nil), newInterpreter(&Module{}, nil)
	ib.replacement, ia.replacement = before, after
	ib.indexFunctions()
	ia.indexFunctions()
	outcomeOf := func(in *irInterpreter, fn *Function, args []uint64) (outcome, bool) {
		in.argv = decimalArgv(args)
		in.resetRun(refutationFuel)
		o, err := in.callOutcome(fn, args)
		return o, err == nil && (o.kind == outReturned || o.kind == outExited)
	}
	x := binary.LittleEndian.Uint64(seed[:8])
	args := make([]uint64, len(before.Params))
	settled = !usesOp(before, OpArgv) && !usesOp(after, OpArgv)
	for run := range disproofRunsFor(len(before.Params)) {
		disproofArgs(args, run, &x)
		ob, okb := outcomeOf(ib, before, args)
		if !okb {
			settled = false
			continue
		}
		oa, oka := outcomeOf(ia, after, args)
		if oka && !ob.equal(oa) {
			return true, false
		}
		settled = settled && oka
	}
	return false, settled
}

// agreed holds the changes (keyed by their texts' hashes) whose refuted
// runs settled: interpretedDisproof would run the same functions alone
// on the same arguments, with more fuel, to the same outcomes.
var agreed sync.Map

// runsAlone reports whether fn needs nothing of its module to run: it
// calls only itself and takes no constant's address.
func runsAlone(fn *Function) bool {
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			if inst.Op == OpDataAddr || inst.Op == OpCall && inst.Target != fn.Name {
				return false
			}
		}
	}
	return true
}

// validateChange appends the validation record of a stage that turned
// before into fn: a change is proved or refused. Unallocated code in the
// pure integer subset is proved equivalent symbolically (symbolicOutcome),
// other code by value-graph translation validation; a symbolic
// counterexample is an error. An optimization the provers do not prove
// (inline, superopt) is refused: fn is restored to before. The pipeline
// record is left out when not proved as a whole but the proved records
// of its passes (stageRecorder.record) chain from before to fn (chained);
// otherwise the pipeline is refused too. A lowering stage cannot be
// undone: unproved, its record is Unverified. Unchanged text records
// nothing.
func validateChange(stage string, m *Module, before, fn *Function, beforeHash hash.Hash, rfBefore, rfAfter *regFile, rep *Report) error {
	claims := rep.ruleClaims
	rep.ruleClaims = nil
	log := fn.takeWitness()
	after := fn.Hash()
	if after == beforeHash {
		return nil
	}
	v := PassValidation{Pass: stage, Function: fn.Name, Before: beforeHash, After: after}
	var proved []ruleClaim
	// The pass's witness (for inlining, the calls it expanded), checked
	// locally; the provers remain for a change it does not prove. Loop-free
	// integer code goes to the symbolic provers first, which decide it.
	witness := func() []ruleClaim {
		if log == nil || !witnessStages[stage] || rfBefore != nil || rfAfter != nil {
			return nil
		}
		if bt := before.appendText(nil); hash.Bytes(bt) == beforeHash {
			if c, ok := witnessProof(before, fn, bt, fn.appendText(nil), log, rep.calls, m); ok && !witnessRefuted(before, fn, beforeHash) {
				return []ruleClaim{c}
			}
		}
		return nil
	}
	if stage == stageLayout {
		if c, ok := blockOrderProof(before, fn); ok {
			proved = []ruleClaim{c}
		}
	}
	if stage == stageOverflow && m != nil {
		flush := m.flushesOutput() && !isRuntimeFunction(fn.Name)
		if c, ok := overflowProof(before, fn, targetHasMulHi(m.Target), flush); ok {
			proved = []ruleClaim{c}
		}
	}
	if stage == stageBPFStack {
		if c, ok := bpfStackProof(m, before, fn); ok {
			proved = []ruleClaim{c}
		}
	}
	switch {
	case proved != nil || rfBefore != nil || rfAfter != nil:
	case stage == stageInline:
		if before.Signature().Equal(fn.Signature()) {
			// The calls' meaning is the callees' current bodies.
			sb, sa := symbolicInlined(before, m), symbolicInlined(fn, m)
			var ok bool
			if proved, ok = symbolicProof(sb, sa); !ok && sb.ok && sa.ok {
				if args, bad := symbolicDisproof(sb, sa, len(before.Params), beforeHash); bad {
					return fmt.Errorf("backend: %s: pass %s changed behaviour of %s on %v", before.Name, stage, before.Name, args)
				}
			}
		}
		if proved == nil {
			proved = witness()
		}
		if proved == nil {
			// The calls' meaning is the callees' current bodies,
			// expanded on both sides alike.
			xb, okb := expandCalls(before, m)
			xa, oka := expandCalls(fn, m)
			if okb && oka {
				// Memoized (and persisted) by the expanded texts.
				r := proveChange(xb, xa, xb.Hash(), xa.Hash(), rep)
				if r.counter != nil {
					return fmt.Errorf("backend: %s: pass %s changed behaviour of %s on %v", before.Name, stage, before.Name, r.counter)
				}
				proved = r.claims
			}
		}
	default:
		if !rep.symbolicOf(before, beforeHash).ok || !rep.symbolicOf(fn, after).ok {
			proved = witness()
		}
		if proved == nil {
			r := proveChange(before, fn, beforeHash, after, rep)
			if r.counter != nil {
				return fmt.Errorf("backend: %s: pass %s changed behaviour of %s on %v", before.Name, stage, before.Name, r.counter)
			}
			proved = r.claims
		}
	}
	_, settled := agreed.Load([2]hash.Hash{beforeHash, after})
	settled = settled && (m == nil || m.rodata == nil || len(m.rodata.bytes) == 0)
	if proved == nil && len(claims) == 0 && rfBefore == nil && rfAfter == nil && !settled {
		if args, bad := interpretedDisproof(m, before, fn, beforeHash); bad {
			return fmt.Errorf("backend: %s: pass %s changed behaviour of %s on %v", before.Name, stage, before.Name, args)
		}
	}
	if proved == nil && len(claims) == 0 {
		if stage == stagePipeline && rep.chained(fn.Name, beforeHash, after) {
			return nil
		}
		switch stage {
		case stagePipeline, stageInline, stageSuperopt, stageSchedule:
			*fn = *before
			rep.ChangesRefused++
			return nil
		}
		v.Unverified = "lowers without a translation-validation proof"
	}
	for _, c := range append(proved, claims...) {
		v.claim(c.relation, c.payload())
	}
	rep.Validation = append(rep.Validation, v)
	return nil
}

// changeProof is what the provers established about a change: the claims
// proving it, or none, with a symbolic counterexample when one was found.
type changeProof struct {
	claims  []ruleClaim
	counter []uint64
}

// proofMemo memoizes proveChange for the whole process, keyed by the
// canonical text hashes of the two functions: every prover is a
// deterministic function of the two texts, so a hit is exactly what a
// recomputation would give. A pipeline that meets the same change again —
// another optimization level, another module with the same function, the
// same rewrite in a later round — reuses the proof, and a later compilation
// by the same build reuses it from the per-user store (proofmemo.go). The
// memo is cleared once its payloads exceed proofMemoBytes.
var proofMemo struct {
	sync.Mutex
	proofs map[[2]hash.Hash]changeProof
	bytes  int
}

const proofMemoBytes = 256 << 20

// proveChange proves after equivalent to before (whose texts hash to
// beforeHash and afterHash): symbolically for the pure loop-free integer
// subset, otherwise by value graphs, calls modelled by rep.calls. When
// both symbolic outcomes exist and differ on a sampled input, counter is
// that input. The memo key names the summaries of the callees too.
func proveChange(before, after *Function, beforeHash, afterHash hash.Hash, rep *Report) changeProof {
	key := beforeHash
	if rep.calls != nil {
		d := rep.calls.digest(before, after)
		key = hash.BytesParts(beforeHash[:], d[:])
	}
	return memoProof([2]hash.Hash{key, afterHash}, func() changeProof {
		return proveOnce(before, after, beforeHash, afterHash, rep)
	})
}

// memoProof returns the proof outcome memoized under key (in proofMemo,
// then the per-user store), computing it with prove when absent.
func memoProof(key [2]hash.Hash, prove func() changeProof) changeProof {
	proofMemo.Lock()
	r, ok := proofMemo.proofs[key]
	proofMemo.Unlock()
	if ok {
		return r
	}
	r, ok = loadProof(key)
	if !ok {
		r = prove()
		noteProof(key, r)
	}
	size := 64
	for _, c := range r.claims {
		size += len(c.lhs) + len(c.rhs)
	}
	proofMemo.Lock()
	if proofMemo.proofs == nil || proofMemo.bytes+size > proofMemoBytes {
		proofMemo.proofs = make(map[[2]hash.Hash]changeProof)
		proofMemo.bytes = 0
	}
	if _, ok := proofMemo.proofs[key]; !ok {
		proofMemo.proofs[key] = r
		proofMemo.bytes += size
	}
	proofMemo.Unlock()
	return r
}

// proveOnce runs the provers on a change proveChange has not seen.
func proveOnce(before, after *Function, beforeHash, afterHash hash.Hash, rep *Report) changeProof {
	var r changeProof
	if before.Signature().Equal(after.Signature()) {
		sb, sa := rep.symbolicOf(before, beforeHash), rep.symbolicOf(after, afterHash)
		var proved bool
		if r.claims, proved = symbolicProof(sb, sa); !proved && sb.ok && sa.ok {
			r.counter, _ = symbolicDisproof(sb, sa, len(before.Params), beforeHash)
		}
		if r.claims == nil && r.counter == nil {
			refutes, settled := refuted(before, after, beforeHash)
			if settled {
				agreed.Store([2]hash.Hash{beforeHash, afterHash}, true)
			}
			if !refutes {
				if c, proved := valueGraphProof(before, after, rep.calls); proved {
					r.claims = []ruleClaim{c}
				}
			}
		}
	}
	return r
}

// chained reports whether the proved records of function name in rep
// link text from to text to: a sequence of changes, each proved (with a
// claim, not Unverified), from the one to the other.
func (rep *Report) chained(name string, from, to hash.Hash) bool {
	next := map[hash.Hash][]hash.Hash{}
	for i := range rep.Validation {
		v := &rep.Validation[i]
		if v.Function == name && v.Unverified == "" && len(v.Claims) > 0 && v.Before != v.After {
			next[v.Before] = append(next[v.Before], v.After)
		}
	}
	reached := map[hash.Hash]bool{from: true}
	queue := []hash.Hash{from}
	for len(queue) > 0 {
		h := queue[0]
		queue = queue[1:]
		if h == to {
			return true
		}
		for _, a := range next[h] {
			if !reached[a] {
				reached[a] = true
				queue = append(queue, a)
			}
		}
	}
	return false
}

type stageRecorder struct {
	body   mirSnapshot
	before Function
	text   *[]byte
}

func borrowStageRecorder() stageRecorder {
	return stageRecorder{text: mirTextScratch.Get().(*[]byte)}
}

func (s *stageRecorder) release() { releaseMIRText(s.text) }

// record saves the pre-pass state but only serializes the body and runs
// the provers when the pass reports a change. A change neither the
// provers nor the pass's own claims (rule proofs, ranges) prove is
// refused: the body and the report's statistics are restored and the
// pass reports no change.
func (s *stageRecorder) record(stage string, fn *Function, rep *Report, pass func() bool) bool {
	// Facts can contain references. Capture their canonical text before
	// the pass; the saved body can be serialized afterwards.
	*s.text = fn.appendHeader((*s.text)[:0])
	s.before = s.body.capture(fn, true)
	rep.ruleClaims = nil
	counts := *rep
	fn.startWitness()
	changed := pass()
	log := fn.takeWitness()
	claims := rep.ruleClaims
	rep.ruleClaims = nil
	if !changed {
		return false
	}
	*s.text = s.before.appendBody(*s.text)
	beforeHash := hash.Bytes(*s.text)
	beforeText := slices.Clone(*s.text)
	*s.text = fn.appendText((*s.text)[:0])
	after := hash.Bytes(*s.text)
	if after == beforeHash {
		return true
	}
	v := PassValidation{Pass: stage, Function: fn.Name, Before: beforeHash, After: after}
	// The pass's witness, checked locally, proves the change without the
	// provers' search; they remain for a change it does not prove.
	// Loop-free integer code goes to the symbolic provers, which decide it.
	var r changeProof
	if witnessStages[stage] && (!rep.symbolicOf(&s.before, beforeHash).ok || !rep.symbolicOf(fn, after).ok) {
		if c, ok := witnessProof(&s.before, fn, beforeText, *s.text, log, rep.calls, nil); ok && !witnessRefuted(&s.before, fn, beforeHash) {
			r.claims = []ruleClaim{c}
		}
	}
	if r.claims == nil {
		r = proveChange(&s.before, fn, beforeHash, after, rep)
	}
	if r.counter != nil {
		fn.Blocks = cloneFunction(&s.before).Blocks
		counts.ChangesRefused = rep.ChangesRefused + 1
		*rep = counts
		return false
	}
	proved := r.claims
	if proved == nil && len(claims) == 0 && stage == stageVector {
		proved = vectorProofOf(&s.before, fn, beforeHash, after)
	}
	if proved == nil && len(claims) == 0 {
		fn.Blocks = cloneFunction(&s.before).Blocks
		// The statistics count what the function keeps.
		counts.ChangesRefused = rep.ChangesRefused + 1
		*rep = counts
		return false
	}
	claims = append(proved, claims...)
	for _, c := range claims {
		v.claim(c.relation, c.payload())
	}
	rep.Validation = append(rep.Validation, v)
	return true
}

// runStage runs one function pass under translation validation.
func runStage(stage string, fn *Function, m *Module, rep *Report, pass func() bool) (bool, error) {
	before := cloneFunction(fn)
	beforeHash := fn.Hash()
	rep.ruleClaims = nil
	// The witness the pass records stays on fn for validateChange.
	fn.startWitness()
	changed := pass()
	if !changed {
		fn.takeWitness()
		rep.ruleClaims = nil
		return false, nil
	}
	pruneBindings(fn)
	return true, validateChange(stage, m, before, fn, beforeHash, nil, nil, rep)
}

// runModuleStage runs a module-wide pass under translation validation, per
// function. rfAfter is the register file of allocated code afterwards.
func runModuleStage(stage string, m *Module, rep *Report, rfAfter *regFile, pass func() error) error {
	before := make([]*Function, len(m.Functions))
	hashes := make([]hash.Hash, len(m.Functions))
	for i := range m.Functions {
		before[i] = cloneFunction(&m.Functions[i])
		hashes[i] = m.Functions[i].Hash()
	}
	if err := pass(); err != nil {
		return err
	}
	// A stage may append clones of functions, each validated against the
	// function it was made from (clonedFrom).
	if len(m.Functions) != len(before)+len(m.clonedFrom) {
		return fmt.Errorf("backend: %s changed the function list", stage)
	}
	origin := func(i int) int {
		if i < len(before) {
			return i
		}
		return m.clonedFrom[i-len(before)]
	}
	for i := range m.Functions {
		pruneBindings(&m.Functions[i])
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		// Register allocation is validated by its equations (checkAllocation)
		// plus register-location validity; if that fails, attempt allocated
		// value-graph validation before falling back to validateChange.
		if stage == stageRegalloc && rfAfter != nil {
			if validateAllocatedLocations(fn, rfAfter) == nil && checkAllocation(before[i], fn, rfAfter, fn.regallocDeleted) == nil {
				if after := fn.Hash(); after != hashes[i] {
					v := PassValidation{Pass: stage, Function: fn.Name, Before: hashes[i], After: after}
					proof := before[i].appendText(append([]byte(regFileKey(m)), 0))
					proof = fn.appendText(append(proof, 0))
					proof = append(append(proof, 0), encodeWitness(fn.regallocDeleted)...)
					v.claim(relEquations, proof)
					rep.Validation = append(rep.Validation, v)
				}
				continue
			}
			if after := fn.Hash(); after != hashes[i] {
				g := &vg.Graph{}
				ra, oka := valueGraph(g, before[i], nil)
				rb, okb := valueGraphAllocated(g, fn, rfAfter, m.Target)
				if oka && okb && vg.Prove(g, ra, rb, vgBudget) {
					v := PassValidation{Pass: stage, Function: fn.Name, Before: hashes[i], After: after}
					payload := binary.AppendUvarint(g.Encode(), uint64(ra))
					v.claim(relValueGraph, binary.AppendUvarint(payload, uint64(rb)))
					rep.Validation = append(rep.Validation, v)
					continue
				}
			}
		}
		if err := validateChange(stage, m, before[origin(i)], fn, hashes[origin(i)], nil, rfAfter, rep); err != nil {
			return err
		}
	}
	return nil
}

// recordChecks appends a checked record per function for a check stage.
func recordChecks(stage string, m *Module, rep *Report) {
	for i := range m.Functions {
		h := m.Functions[i].Hash()
		v := PassValidation{Pass: stage, Function: m.Functions[i].Name, Before: h, After: h}
		v.claim(relChecked, nil)
		rep.Validation = append(rep.Validation, v)
	}
}

// recordBuild appends the lowering record of every function of m, built
// from in, whose CORE module hashes to core. A function proved equal to
// its reference lowering (proveBuild) claims it; the claims share one
// payload, the build inputs and the proved functions' texts. Any other
// function's record is Unverified, except an entry wrapper that behaves
// otherwise than its reference on a command line (entryWrapperDisproof):
// that is an error. A tensor rule the builder applied is claimed (and
// checked) on its own.
func recordBuild(m *Module, in buildInputs, core hash.Hash, rep *Report) error {
	proved, unproved := proveBuild(m, in)
	if _, ok := unproved[m.Entry]; ok && m.argvProbes != nil {
		if err := entryWrapperDisproof(m, in); err != nil {
			return err
		}
	}
	var payload []byte
	var digest hash.Hash
	if len(proved) > 0 {
		payload = encodeBuildPayload(in, proved)
		digest = hash.Bytes(payload)
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		v := PassValidation{Pass: stageBuild, Function: fn.Name, Before: core, After: fn.Hash()}
		if reason, ok := unproved[fn.Name]; ok {
			v.Unverified = "lowers " + reason
		} else {
			v.claimDigest(relReference, payload, digest)
		}
		for _, payload := range fn.tensorClaims {
			v.claim(relTensorEqual, []byte(payload))
		}
		rep.Validation = append(rep.Validation, v)
	}
	return nil
}

// entryWrapperDisproof searches for a command line on which the entry
// wrapper of m, built from in and not proved equal to its reference
// lowering, behaves otherwise than the reference wrapper: both run in the
// reference module, calling its functions, on each of m's argvProbes, and
// their outcomes (how they ended, the value, the bytes written to
// standard output) are compared. Runs out of fuel, and a module the
// reference lowering does not build, decide nothing.
func entryWrapperDisproof(m *Module, in buildInputs) error {
	ref, _, err := referenceModule(in)
	if err != nil {
		return nil // proveBuild records the wrapper Unverified for it
	}
	entryOf := func(md *Module) *Function {
		for i := range md.Functions {
			if md.Functions[i].Name == m.Entry {
				return &md.Functions[i]
			}
		}
		return nil
	}
	fn, refFn := entryOf(m), entryOf(ref)
	if fn == nil || refFn == nil {
		return nil
	}
	type observed struct {
		kind   uint8
		value  uint64
		stdout []byte
	}
	run := func(f *Function, argv []string) (observed, bool) {
		it := newInterpreter(ref, nil)
		var o observed
		it.argv, it.replacement, it.stdout = argv, f, &o.stdout
		it.indexFunctions()
		it.resetRun(disproofFuel)
		out, err := it.callOutcome(f, nil)
		o.kind, o.value = out.kind, out.value
		return o, err == nil && out.kind != outFuel
	}
	for _, argv := range m.argvProbes {
		want, ok := run(refFn, argv)
		if !ok {
			continue
		}
		if got, ok := run(fn, argv); ok && (got.kind != want.kind || got.value != want.value || !bytes.Equal(got.stdout, want.stdout)) {
			return fmt.Errorf("backend: the entry wrapper of %s behaves otherwise than its reference lowering on the command line %q", m.Entry, argv)
		}
	}
	return nil
}

// checkLIRTypes types the registers of allocated code: a forward dataflow
// over a per-block register file of valTypes, the preconditions of
// typed assembly language (Morrisett, Walker, Crary and Glew, "From System
// F to Typed Assembly Language", TOPLAS 1999). The register file at a
// block's entry is the pointwise join over its predecessors; instructions
// transfer types by the MIR rules (resultType), clobbered registers lose
// theirs, and stack slots read as tyWord. Acyclic functions type-check in
// one topological sweep; cyclic functions compute the same RPO fixpoint
// before checking for conflicts. Entry types are emitted as evidence.
func checkLIRTypes(fn *Function, rf *regFile, c *cfgInfo, acyclic bool) ([]byte, error) {
	type regTypes [64]valType
	n := len(fn.Blocks)
	rows := n
	if !acyclic {
		rows += n
	}
	state := make([]regTypes, rows)
	out := state[:n:n]
	transfer := func(bi int, regs regTypes, check bool) (regTypes, error) {
		b := &fn.Blocks[bi]
		typeOf := func(v Value) valType {
			switch v.Kind {
			case VReg:
				return regs[v.ID]
			case Immediate:
				return tyInt
			}
			return tyWord
		}
		name := func(v Value) string {
			if v.Kind == VReg {
				return fmt.Sprintf("r%d", v.ID)
			}
			return v.String()
		}
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			if check {
				if err := typeError(inst, typeOf, name); err != nil {
					return regs, fmt.Errorf("backend: lir types: %s/%s: %v", fn.Name, b.Label, err)
				}
			}
			t := resultType(inst, typeOf)
			for mask := clobberMask(rf, inst); mask != 0; mask &= mask - 1 {
				regs[bits.TrailingZeros64(mask)] = tyNone
			}
			if inst.Dst.Kind == VReg {
				regs[inst.Dst.ID] = t
			}
		}
		return regs, nil
	}
	entry := func(bi int) regTypes {
		pred := c.pred[bi]
		if len(pred) == 0 {
			return regTypes{}
		}
		regs := out[pred[0]]
		for _, p := range pred[1:] {
			for k, t := range &out[p] {
				regs[k] = joinType(regs[k], t)
			}
		}
		return regs
	}
	if !acyclic {
		inputs := state[n:]
		first := true
		for changed := true; changed; {
			changed = false
			for _, bi := range c.rpo {
				regs := entry(bi)
				if !first && inputs[bi] == regs {
					continue
				}
				inputs[bi] = regs
				o, _ := transfer(bi, regs, false)
				if o != out[bi] {
					out[bi], changed = o, true
				}
			}
			first = false
		}
	}
	proof := make([]byte, 0, 32*len(c.rpo))
	for _, bi := range c.rpo {
		regs := entry(bi)
		o, err := transfer(bi, regs, true)
		if err != nil {
			return nil, err
		}
		if acyclic {
			out[bi] = o
		}
		proof = append(proof, fn.Blocks[bi].Label...)
		proof = append(proof, ':')
		for k, t := range regs {
			if t != tyNone {
				proof = append(proof, " r"...)
				proof = strconv.AppendInt(proof, int64(k), 10)
				proof = append(proof, ':')
				proof = append(proof, t.String()...)
			}
		}
		proof = append(proof, '\n')
	}
	return proof, nil
}
