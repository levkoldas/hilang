package backend

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"maps"
	"math/bits"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/cert"
	"hilang/internal/hash"
	"hilang/internal/query"
)

// The backend's query spine: per-function e-graph construction,
// saturation and extraction, the CFG rewrites and the whole per-function
// optimization pipeline are content-addressed queries of a query.Engine,
// so a persistent store carries their results across compilations. Every
// key input is the content address of a blob in the engine's store (the
// canonical function text, the law set, the target, the mergeable callees...),
// so a value is determined by its key.
const (
	qEGraph   = "backend.EGraph"
	qSaturate = "backend.Saturate"
	qExtract  = "backend.Extract"
	qCFG      = "backend.CFGEquality"
	qOptimize = "backend.Optimize"

	egBuildVersion   = 2
	egRuleVersion    = 5 // bumped whenever a rewrite rule or its proof changes
	egExtractVersion = 3
	cfgVersion       = 6
	optimizeVersion  = 7
)

// RegisterQueries registers the backend's queries on e; Emit requires them.
func RegisterQueries(e *query.Engine) {
	e.Register(query.QueryFunc{NameFn: qEGraph, Fn: computeEGraph})
	e.Register(query.QueryFunc{NameFn: qSaturate, Fn: computeSaturate})
	e.Register(query.QueryFunc{NameFn: qExtract, Fn: computeExtract})
	e.Register(query.QueryFunc{NameFn: qCFG, Fn: computeCFG})
	e.Register(query.QueryFunc{NameFn: qOptimize, Fn: computeOptimize})
}

func put(s *query.Store, b []byte) (hash.Hash, error) {
	h, err := s.Put(b)
	if err != nil {
		return h, fmt.Errorf("backend: query store: %w", err)
	}
	return h, nil
}

func putFunction(s *query.Store, fn *Function) (hash.Hash, error) {
	buf := fn.borrowText()
	h, err := put(s, *buf) // Store.Put copies bytes before returning
	releaseMIRText(buf)
	return h, err
}

// targetBlob identifies the target and CPU.
func targetBlob(t Target, cpu Features) []byte { return []byte(string(t) + "\n" + cpu.String()) }

// mergeableBlob lists, sorted, the callees of fn whose calls the elaborator
// may merge by target and arguments: removable ones whose call summary is a
// value of the arguments alone. A call that allocates returns a fresh block
// each time, and one that reads memory may read it changed in between, so
// neither is a function of its arguments.
func mergeableBlob(fn *Function, pure map[string]bool, calls callSummaries) []byte {
	names := map[string]bool{}
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			if s := calls[inst.Target]; inst.Op == OpCall && pure[inst.Target] && s.value && !s.reads {
				names[inst.Target] = true
			}
		}
	}
	return []byte(strings.Join(slices.Sorted(maps.Keys(names)), "\n"))
}

// opCostTable is the extraction cost of every opcode.
func opCostTable() []byte {
	var b []byte
	for op := range Opcode(len(opShapes)) {
		b = binary.AppendUvarint(b, uint64(opCost(op)))
	}
	return b
}

func readInput(c *query.Context, k query.Key, i int) ([]byte, error) {
	if i >= len(k.Inputs) {
		return nil, fmt.Errorf("backend: query %s: missing input %d", k.Kind, i)
	}
	b, err := c.Read(k.Inputs[i])
	if err != nil {
		return nil, fmt.Errorf("backend: query %s: input %d: %w", k.Kind, i, err)
	}
	return b, nil
}

// computeEGraph builds the e-graph of a function: inputs are the function
// text, the law set, the target and the mergeable callees.
func computeEGraph(c *query.Context, k query.Key) (query.Result, error) {
	var in [4][]byte
	for i := range in {
		b, err := readInput(c, k, i)
		if err != nil {
			return query.Result{}, err
		}
		in[i] = b
	}
	fn, err := ParseFunction(string(in[0]))
	if err != nil {
		return query.Result{}, err
	}
	r := &blobReader{b: in[1]}
	laws := r.laws()
	if r.err != nil {
		return query.Result{}, r.err
	}
	target, _, _ := strings.Cut(string(in[2]), "\n")
	pure := map[string]bool{}
	if len(in[3]) > 0 {
		for _, name := range strings.Split(string(in[3]), "\n") {
			pure[name] = true
		}
	}
	e := &elaborator{fn: fn, cfg: analyzeCFG(fn), g: newEgraph(Target(target), laws), classOf: map[int]int32{},
		termClass: map[int]int32{}, defBlock: map[int]int{}, pure: pure}
	e.build()
	return query.Result{Value: e.encode(0)}, nil
}

// saturation is the value of the Saturate query: the saturated e-graph
// and what saturating it did. nodes is the saturated graph's size; base
// reports that it was saturated on top of a base graph (egraph_merge.go).
type saturation struct {
	blob      []byte // read-only view of the decoded query value
	iters     int
	saturated bool
	refused   int
	nodes     int
	base      bool
}

func (s *saturation) encode(e *elaborator) []byte {
	// Write the varint immediately before the graph in the same buffer.
	// Unused prefix bytes stay outside the returned slice.
	const gap = binary.MaxVarintLen64
	blob := e.encode(gap)
	size := uint64(len(blob) - gap)
	start := gap - max(1, (bits.Len64(size)+6)/7)
	binary.PutUvarint(blob[start:gap], size)
	w := &blobWriter{b: blob[start:]}
	w.u(uint64(s.iters))
	w.u(boolBit(s.saturated))
	w.u(uint64(s.refused))
	w.u(uint64(s.nodes))
	w.u(boolBit(s.base))
	return w.b
}

func boolBit(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

func decodeSaturation(b []byte) (saturation, error) {
	r := &blobReader{b: b}
	s := saturation{blob: r.bytes(), iters: int(r.u()), saturated: r.u() == 1, refused: int(r.u()),
		nodes: int(r.u()), base: r.u() == 1}
	if r.err != nil {
		return saturation{}, r.err
	}
	if len(r.b) != 0 {
		return saturation{}, fmt.Errorf("backend: saturation blob: trailing bytes")
	}
	return s, nil
}

// computeSaturate saturates an e-graph; its inputs are the e-graph and the
// base, a saturation value or the zero hash. With a base, the e-graph is
// merged into the base's saturated graph first (mergeInto). Without one,
// when an earlier rule version saturated the same e-graph, it continues
// from that result with every rule: saturation only adds unions, so the
// earlier ones stay valid.
func computeSaturate(c *query.Context, k query.Key) (query.Result, error) {
	if len(k.Inputs) != 2 {
		return query.Result{}, fmt.Errorf("backend: query %s: want 2 inputs", k.Kind)
	}
	egHash, baseHash := k.Inputs[0], k.Inputs[1]
	b, err := readInput(c, k, 0)
	if err != nil {
		return query.Result{}, err
	}
	e, err := decodeElaborator(b)
	if err != nil {
		return query.Result{}, err
	}
	if baseHash != (hash.Hash{}) {
		bb, err := readInput(c, k, 1)
		if err != nil {
			return query.Result{}, err
		}
		bs, err := decodeSaturation(bb)
		if err != nil {
			return query.Result{}, err
		}
		base, err := cachedBase(baseHash, bs.blob)
		if err != nil {
			return query.Result{}, err
		}
		e.mergeInto(base.clone())
	} else {
		latest := hash.From([]any{"saturate-latest", egHash})
		if h, ok := c.Store().Ref(latest); ok {
			if pb, ok := c.Store().Get(h); ok {
				s, err := decodeSaturation(pb)
				if err != nil {
					return query.Result{}, err
				}
				if e, err = decodeElaborator(s.blob); err != nil {
					return query.Result{}, err
				}
				e.g.pending = e.g.pending[:0]
				for id := range e.g.nodes {
					if e.g.nodes[id].kind == egOp {
						e.g.pending = append(e.g.pending, int32(id))
					}
				}
			}
		}
	}
	e.g.witness = map[int32]int32{}
	iters, saturated := e.g.saturate(egMaxIters)
	s := saturation{iters: iters, saturated: saturated, refused: e.g.refused,
		nodes: len(e.g.nodes), base: baseHash != (hash.Hash{})}
	value := s.encode(e)
	if baseHash == (hash.Hash{}) {
		h, err := put(c.Store(), value)
		if err != nil {
			return query.Result{}, err
		}
		if err := c.Store().SetRef(hash.From([]any{"saturate-latest", egHash}), h); err != nil {
			return query.Result{}, fmt.Errorf("backend: query store: %w", err)
		}
	}
	return query.Result{Value: value}, nil
}

// computeExtract extracts the cheapest form of a saturated e-graph and
// elaborates it into a function. Its value is a flag (elaboration
// succeeded), the values reused and hoisted, the claims certifying the
// extraction (extractionClaims over proofClasses, or every class
// when elaboration fails), then the function text.
func computeExtract(c *query.Context, k query.Key) (query.Result, error) {
	b, err := readInput(c, k, 0)
	if err != nil {
		return query.Result{}, err
	}
	s, err := decodeSaturation(b)
	if err != nil {
		return query.Result{}, err
	}
	e, err := decodeEgraphBlob(s.blob, true)
	if err != nil {
		return query.Result{}, err
	}
	e.cfg = analyzeCFG(e.fn)
	e.best = e.g.extract(liveLeaves(e), e.rootClasses())
	w := &blobWriter{}
	if !e.elaborate() {
		w.u(0)
		w.u(0)
		w.u(0)
		w.claims(e.extractionClaims(nil))
		w.b = e.fn.appendText(w.b)
		return query.Result{Value: w.b}, nil
	}
	claims := e.extractionClaims(e.proofClasses())
	simplifyPhis(e.fn)
	w.u(1)
	w.u(uint64(e.reused))
	w.u(uint64(e.hoisted))
	w.claims(claims)
	w.b = e.fn.appendText(w.b)
	return query.Result{Value: w.b}, nil
}

// optimizeAegraph rebuilds fn's pure computations through the e-graph
// queries. It reports whether the function changed (up to renaming of
// registers).
func optimizeAegraph(fn *Function, m *Module, pure map[string]bool, rep *Report, engine *query.Engine) (bool, error) {
	if len(fn.Blocks) == 0 {
		return false, nil
	}
	removeUnreachableBlocks(fn)
	created := insertPreheaders(fn)
	rep.LoopsCreated += created
	s := engine.Store()
	text, err := putFunction(s, fn)
	if err != nil {
		return false, err
	}
	inputs := make([]hash.Hash, 1, 4)
	inputs[0] = text
	for _, b := range [][]byte{encodeLaws(m.Laws), targetBlob(m.Target, m.CPU), mergeableBlob(fn, pure, rep.calls)} {
		h, err := put(s, b)
		if err != nil {
			return false, err
		}
		inputs = append(inputs, h)
	}
	eg, err := engine.Run(query.Key{Kind: qEGraph, Inputs: inputs, Version: egBuildVersion})
	if err != nil {
		return false, err
	}
	// The base is the last saturated e-graph under the same laws and
	// target, shared by every function of every module (egraph_merge.go:
	// leaves are opaque and unions universal); it makes the result depend
	// on what the store saw before, which --repro rules out by compiling
	// without a persistent store.
	baseKey := hash.From([]any{"egraph-base", inputs[1], inputs[2]})
	baseHash, _ := s.Ref(baseKey)
	sat, err := engine.Run(query.Key{Kind: qSaturate, Inputs: []hash.Hash{eg.Evidence.Hash, baseHash}, Version: egRuleVersion})
	if err != nil {
		return false, err
	}
	st, err := decodeSaturation(sat.Value)
	if err != nil {
		return false, err
	}
	if st.base {
		rep.EGraphsReused++
	}
	next := sat.Evidence.Hash
	if st.nodes > egBaseBudget {
		// Compact the next base to the classes this function uses and
		// the newest of the rest. Compacting to half the budget gives
		// hysteresis: the base regrows for egBaseBudget/2 nodes before
		// the next compaction, instead of compacting every function.
		e, err := decodeElaborator(st.blob)
		if err != nil {
			return false, err
		}
		e.g = e.compact(egBaseBudget / 2)
		st.nodes = len(e.g.nodes)
		if next, err = put(s, st.encode(e)); err != nil {
			return false, err
		}
	}
	if err := s.SetRef(baseKey, next); err != nil {
		return false, fmt.Errorf("backend: query store: %w", err)
	}
	rep.SaturationIterations += st.iters
	if st.saturated {
		rep.SaturatedFunctions++
	}
	rep.RewritesRefused += st.refused
	costs, err := put(s, opCostTable())
	if err != nil {
		return false, err
	}
	ex, err := engine.Run(query.Key{Kind: qExtract, Inputs: []hash.Hash{sat.Evidence.Hash, costs}, Version: egExtractVersion})
	if err != nil {
		return false, err
	}
	r := &blobReader{b: ex.Value}
	ok, reused, hoisted := r.u() == 1, int(r.u()), int(r.u())
	rep.ruleClaims = append(rep.ruleClaims, r.claims()...)
	if r.err != nil {
		return false, r.err
	}
	if !ok {
		return created > 0, nil
	}
	out, err := ParseFunction(string(r.b))
	if err != nil {
		return false, err
	}
	if blocksEquivalent(fn.Blocks, out.Blocks) {
		// Keep the input rather than copying it for rollback. Normalize
		// empty slices as the previous snapshot did on this path.
		for i := range fn.Blocks {
			b := &fn.Blocks[i]
			if b.Insts == nil {
				b.Insts = []Inst{}
			}
			for j := range b.Insts {
				in := &b.Insts[j]
				if in.Phi != nil && len(in.Phi) == 0 {
					in.Phi = nil
				}
			}
		}
		return created > 0, nil
	}
	fn.Blocks = out.Blocks
	rep.ValuesNumbered += reused
	rep.LoopInvariantsHoisted += hoisted
	rep.Strategies = append(rep.Strategies, "aegraph")
	return true, nil
}

// stageResult is the value of the CFG and Optimize queries: the function
// text, return-copy renamings and report delta, validation records included.
// The delta's integer fields, Strategies and Validation are encoded; the
// passes these queries run touch no other field.
func encodeStageResult(fn *Function, delta *Report) []byte {
	w := &blobWriter{}
	// Reserve the validation payload and its minimum header sizes
	// up front; large proofs otherwise repeatedly grow the buffer.
	extra := 0
	for i := range delta.Validation {
		pv := &delta.Validation[i]
		extra += len(pv.Pass) + len(pv.Function) + 2*len(hash.Hash{}) + 3
		for j := range pv.Claims {
			extra += len(pv.Claims[j].Relation) + 4*len(hash.Hash{}) + 2
			if p := pv.Proofs[j]; p != nil {
				extra += len(p) + 1
			}
		}
	}
	w.function(fn, extra)
	w.u(uint64(len(fn.returnCopies)))
	var keys []int
	for _, c := range fn.returnCopies {
		w.u(uint64(c.first))
		w.u(uint64(len(c.subst)))
		keys = appendSortedKeys(keys, c.subst)
		for _, id := range keys {
			v := c.subst[id]
			w.u(uint64(id))
			w.u(uint64(v.Kind))
			w.u(uint64(v.ID))
			w.u(v.Imm)
		}
	}
	v := reflect.ValueOf(delta).Elem()
	for i := range v.NumField() {
		if f := v.Field(i); f.CanSet() && f.Kind() == reflect.Int {
			w.i(f.Int())
		}
	}
	w.u(uint64(len(delta.Strategies)))
	for _, s := range delta.Strategies {
		w.str(s)
	}
	w.u(uint64(len(delta.Validation)))
	for _, pv := range delta.Validation {
		w.str(pv.Pass)
		w.str(pv.Function)
		w.b = append(w.b, pv.Before[:]...)
		w.b = append(w.b, pv.After[:]...)
		w.u(uint64(len(pv.Claims)))
		for i, c := range pv.Claims {
			w.str(c.Relation)
			for _, h := range [...]hash.Hash{c.Before, c.After, c.Solver, c.Proof} {
				w.b = append(w.b, h[:]...)
			}
			if pv.Proofs[i] == nil {
				w.u(0)
			} else {
				w.u(1)
				w.bytes(pv.Proofs[i])
			}
		}
	}
	return w.b
}

func (r *blobReader) hash() hash.Hash {
	var h hash.Hash
	if r.err != nil || len(r.b) < len(h) {
		r.fail("truncated hash")
		return h
	}
	copy(h[:], r.b)
	r.b = r.b[len(h):]
	return h
}

func decodeStageResult(b []byte) (*Function, *Report, error) {
	r := &blobReader{b: b}
	text := r.str()
	var copies []returnCopy
	for range r.count() {
		first, n := int(r.u()), r.count()
		c := returnCopy{first: first, subst: make(substitution, n)}
		for range n {
			id := int(r.u())
			c.subst[id] = Value{Kind: ValueKind(r.u()), ID: int(r.u()), Imm: r.u()}
		}
		copies = append(copies, c)
	}
	delta := &Report{}
	v := reflect.ValueOf(delta).Elem()
	for i := range v.NumField() {
		if f := v.Field(i); f.CanSet() && f.Kind() == reflect.Int {
			f.SetInt(r.i())
		}
	}
	if n := r.count(); n != 0 {
		delta.Strategies = make([]string, n)
	}
	for i := range delta.Strategies {
		delta.Strategies[i] = r.str()
	}
	if n := r.count(); n != 0 {
		delta.Validation = make([]PassValidation, n)
	}
	for i := range delta.Validation {
		pv := &delta.Validation[i]
		*pv = PassValidation{Pass: r.str(), Function: r.str(), Before: r.hash(), After: r.hash()}
		if n := r.count(); n != 0 {
			pv.Claims = make([]cert.Claim, n)
			pv.Proofs = make([][]byte, n)
		}
		for j := range pv.Claims {
			relation := r.str()
			var hs [4]hash.Hash
			for k := range hs {
				hs[k] = r.hash()
			}
			var proof []byte
			if r.u() == 1 {
				proof = append([]byte{}, r.bytes()...)
			}
			pv.Claims[j] = claimOf(relation, hs)
			pv.Proofs[j] = proof
		}
	}
	if r.err != nil {
		return nil, nil, r.err
	}
	if len(r.b) != 0 {
		return nil, nil, fmt.Errorf("backend: stage result: trailing bytes")
	}
	fn, err := ParseFunction(text)
	if err != nil {
		return nil, nil, err
	}
	fn.returnCopies = copies
	return fn, delta, nil
}

// apply installs a query's function body in fn and merges its report.
func apply(fn, out *Function, delta *Report, rep *Report) {
	fn.Blocks, fn.Facts = out.Blocks, out.Facts
	checkBindings(fn)
	rep.Merge(*delta)
}

// classBlob lists the call class of every callee of fn.
func classBlob(fn *Function, classes map[string]callClass) []byte {
	seen := map[string]bool{}
	for bi := range fn.Blocks {
		for _, inst := range fn.Blocks[bi].Insts {
			if inst.Op == OpCall {
				seen[inst.Target] = true
			}
		}
	}
	var sb strings.Builder
	for _, name := range slices.Sorted(maps.Keys(seen)) {
		fmt.Fprintf(&sb, "%s=%d\n", name, classes[name])
	}
	return []byte(sb.String())
}

// computeCFG runs the CFG rewrites (simplifyCFG, if-conversion and
// tail-recursion elimination) to a fixpoint, each step recorded under
// stage cfg; optimizeFunction validates them with the rest of its pipeline.
func computeCFG(c *query.Context, k query.Key) (query.Result, error) {
	b, err := readInput(c, k, 0)
	if err != nil {
		return query.Result{}, err
	}
	fn, err := ParseFunction(string(b))
	if err != nil {
		return query.Result{}, err
	}
	delta := &Report{}
	stages := borrowStageRecorder()
	defer stages.release()
	seen := map[hash.Hash]bool{fn.Hash(): true}
	converged := false
	for range maxPipelineRounds {
		changed := false
		for _, pass := range []func() bool{
			func() bool { return simplifyCFG(fn, delta) },
			func() bool { return ifConvert(fn, delta) },
			func() bool { return eliminateTailRecursion(fn, delta) },
		} {
			changed = stages.record(stageCFG, fn, delta, pass) || changed
		}
		if !changed {
			converged = true
			break
		}
		h := fn.Hash()
		if seen[h] {
			delta.PipelineCycles++
			converged = true
			break
		}
		seen[h] = true
	}
	if !converged {
		delta.PipelineBudgetHits++
	}
	stages.record(stageCFG, fn, delta, func() bool { return saturateCFG(fn, delta) })
	return query.Result{Value: encodeStageResult(fn, delta)}, nil
}

// cfgEquality runs the CFG query on fn and reports whether it changed.
func cfgEquality(fn *Function, classes map[string]callClass, rep *Report, engine *query.Engine) (bool, error) {
	text, err := putFunction(engine.Store(), fn)
	if err != nil {
		return false, err
	}
	rows, err := put(engine.Store(), classBlob(fn, classes))
	if err != nil {
		return false, err
	}
	res, err := engine.Run(query.Key{Kind: qCFG, Inputs: []hash.Hash{text, rows}, Version: cfgVersion})
	if err != nil {
		return false, err
	}
	out, delta, err := decodeStageResult(res.Value)
	if err != nil {
		return false, err
	}
	fn.returnCopies = append(fn.returnCopies, out.returnCopies...)
	apply(fn, out, delta, rep)
	return fn.Hash() != text, nil
}

// optimizeEnv is the in-memory form of an Optimize query's context.
type optimizeEnv struct {
	m         *Module
	pure      map[string]bool
	sums      map[string]*modRef
	classes   map[string]callClass
	calls     callSummaries
	engine    *query.Engine
	positions positionMap
}

// optimizeKeys derives Optimize query keys for the current module. The
// target, level, laws, and summaries are fixed; callee bodies are not.
type optimizeKeys struct {
	byName  map[string]int
	digests []hash.Hash
	wire    []byte
	prefix  int
	leaf    hash.Hash
	seen    map[string]struct{}
	names   []string
	params  []int
}

func newOptimizeKeys(m *Module, byName map[string]int, opt int) optimizeKeys {
	wire := targetBlob(m.Target, m.CPU)
	wire = strconv.AppendInt(append(wire, "\nopt="...), int64(opt), 10)
	laws := hash.Bytes(encodeLaws(m.Laws))
	wire = hex.AppendEncode(append(wire, "\nlaws="...), laws[:])
	wire = append(wire, '\n')
	return optimizeKeys{byName: byName, digests: make([]hash.Hash, len(m.Functions)),
		wire: wire, prefix: len(wire), leaf: hash.Bytes(wire)}
}

// reindex follows function removal, which can move the retained bodies.
func (k *optimizeKeys) reindex(m *Module) {
	clear(k.byName)
	for i := range m.Functions {
		k.byName[m.Functions[i].Name] = i
	}
	k.digests = k.digests[:len(m.Functions)]
	clear(k.digests)
}

func (k *optimizeKeys) appendParams(wire []byte, set map[int]bool) []byte {
	k.params = k.params[:0]
	for p := range set {
		k.params = append(k.params, p)
	}
	slices.Sort(k.params)
	wire = append(wire, '[')
	for i, p := range k.params {
		if i != 0 {
			wire = append(wire, ' ')
		}
		wire = strconv.AppendInt(wire, int64(p), 10)
	}
	return append(wire, ']')
}

// contextDigest preserves the persistent key's text, including sorted
// callee names. It looks up each body directly rather than walking m.
func (k *optimizeKeys) contextDigest(fn *Function, env *optimizeEnv) hash.Hash {
	for bi := range fn.Blocks {
		for ii := range fn.Blocks[bi].Insts {
			in := &fn.Blocks[bi].Insts[ii]
			if in.Op == OpCall || in.Op == OpSpawn {
				if _, ok := k.seen[in.Target]; !ok {
					if k.seen == nil {
						k.seen = make(map[string]struct{})
					}
					k.seen[in.Target] = struct{}{}
					k.names = append(k.names, in.Target)
				}
			}
		}
	}
	if len(k.names) == 0 {
		return k.leaf
	}
	slices.Sort(k.names)
	wire := k.wire[:k.prefix]
	for _, name := range k.names {
		wire = strconv.AppendQuote(append(wire, "callee "...), name)
		wire = append(wire, ' ')
		if i, ok := k.byName[name]; ok {
			h := &k.digests[i]
			if *h == (hash.Hash{}) {
				*h = env.m.Functions[i].Hash()
			}
			wire = hex.AppendEncode(wire, h[:])
		} else {
			wire = append(wire, "missing"...)
		}
		wire = strconv.AppendBool(append(wire, " pure="...), env.pure[name])
		wire = strconv.AppendUint(append(wire, " class="...), uint64(env.classes[name]), 10)
		wire = append(wire, " mod="...)
		if s := env.sums[name]; s != nil {
			wire = k.appendParams(wire, s.modParams)
			wire = strconv.AppendBool(append(wire, ' '), s.modIndirect)
			wire = k.appendParams(append(wire, ' '), s.captures)
			wire = strconv.AppendBool(append(wire, ' '), s.reads)
			wire = strconv.AppendBool(append(wire, ' '), s.allocates)
		} else {
			wire = append(wire, "none"...)
		}
		if s, ok := env.calls[name]; ok {
			wire = append(wire, " calls="...)
			wire = append(wire, s.String()...)
		}
		wire = append(wire, '\n')
	}
	clear(k.seen)
	k.names = k.names[:0]
	k.wire = wire
	return hash.Bytes(wire)
}

func computeOptimize(c *query.Context, k query.Key) (query.Result, error) {
	env, ok := c.Env().(*optimizeEnv)
	if !ok {
		return query.Result{}, fmt.Errorf("backend: query %s needs its module", k.Kind)
	}
	b, err := readInput(c, k, 0)
	if err != nil {
		return query.Result{}, err
	}
	fn, err := ParseFunction(string(b))
	if err != nil {
		return query.Result{}, err
	}
	delta := &Report{calls: env.calls}
	if err := optimizeFunction(fn, env.m, env.pure, env.sums, env.classes, delta, env.engine); err != nil {
		return query.Result{}, err
	}
	return query.Result{Value: encodeStageResult(fn, delta)}, nil
}

// optimizeCached runs optimizeFunction on fn as the Optimize query.
func (k *optimizeKeys) optimizeCached(fi int, env *optimizeEnv, rep *Report) error {
	fn := &env.m.Functions[fi]
	text, err := putFunction(env.engine.Store(), fn)
	if err != nil {
		return err
	}
	// Capture the current body even if this is a recursive call or the
	// caller just inlined or superoptimized it. Once replaced, its digest
	// is recomputed lazily by the next query that needs it.
	k.digests[fi] = text
	ctx := k.contextDigest(fn, env)
	res, err := env.engine.RunEnv(query.Key{Kind: qOptimize, Inputs: []hash.Hash{text, ctx}, Version: optimizeVersion}, env)
	if err != nil {
		return err
	}
	out, delta, err := decodeStageResult(res.Value)
	if err != nil {
		return err
	}
	env.positions.copyReturns(fn, out.returnCopies)
	apply(fn, out, delta, rep)
	k.digests[fi] = hash.Hash{}
	return nil
}
