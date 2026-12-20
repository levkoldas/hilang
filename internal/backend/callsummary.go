package backend

import (
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"strings"

	"hilang/internal/hash"
)

// Call summaries: what a call does to its caller's state in the value-graph
// model (valuegraph.go), per callee. Effects are the mod/ref summary (A10):
// a call's row names every observable thing it may do but one, the
// in-place update of a unique linear parameter, which writes memory the
// caller passed in. So a call's world effect is summarized by the
// parameters whose blocks it may write, or by "anything"; a callee that
// returns normally and writes, allocates and performs nothing is a value
// of its arguments — and, when it reads memory, of the memory it reads;
// one that returns normally and performs nothing but may allocate (and
// write the blocks it allocates) is total: a call of it whose result
// nothing uses can be dropped (vg erase.go).
//
// The summaries are computed per module (computeCallSummaries) as a
// fixpoint over the call graph and are not trusted: checkCallSummaries
// re-derives every function's summary from its own body against its
// callees' declared ones (localSummary) and requires the declared summary
// to cover it, on the bodies they were computed from and on the final MIR,
// and the compiler records that check per function as a claim its
// certificate checker repeats (relCallSummary). The check is an inductive
// invariant over executions: a call of depth 0 does what its body does, a
// deeper one what its body does given that its callees do what their
// summaries say. Every stage in between is proved equivalent to its input
// under the same summaries, so the code that runs keeps them.

// callSummary is one function's summary as a callee.
type callSummary struct {
	// writes has bit j when a call may write the block parameter j points
	// into (j < maxSummaryParams); any when it may write any memory, or a
	// parameter's block beyond them.
	writes uint64
	any    bool
	// value: the call always returns, writes and allocates no memory and
	// performs no effect: its result is a function of its arguments and,
	// when reads, of the memory it reads.
	value bool
	reads bool
	// total: the call always returns and performs no effect; it may
	// allocate, and write and read the blocks it allocates and read
	// memory. Allocation's arena exhaustion is not an obligation (vg
	// erase.go), so a value is total.
	total bool
	// retains has bit j when the callee may keep parameter j's pointer
	// beyond the call (retainedParams): store it, return it, pass it to
	// a callee that retains it or to code it cannot see. Parameters from
	// maxSummaryParams on are always taken as retained.
	retains uint64
}

// maxSummaryParams bounds the parameters a summary names one by one: the
// value graph's call Imm keeps bit 63 for "summarized" and bit 62 for
// total (callImm).
const maxSummaryParams = 62

// covers reports whether summary s allows everything t does.
func (s callSummary) covers(t callSummary) bool {
	if !s.any && (t.any || t.writes&^s.writes != 0) {
		return false
	}
	if s.total && !t.total || t.retains&^s.retains != 0 {
		return false
	}
	return !s.value || t.value && (s.reads || !t.reads)
}

// normalized drops what a summary's other parts already say: a value
// writes nothing, any write subsumes the parameters, reads only qualifies
// a value.
func (s callSummary) normalized() callSummary {
	if s.any {
		s.writes = 0
	}
	if !s.value {
		s.reads = false
	}
	return s
}

func (s callSummary) String() string {
	if s.retains != 0 {
		r := s
		r.retains = 0
		return r.String() + " retains" + paramList(s.retains)
	}
	switch {
	case s.value && s.reads:
		return "value-reads"
	case s.value:
		return "value"
	}
	prefix := ""
	if s.total {
		prefix = "total-"
	}
	if s.any {
		return prefix + "writes-any"
	}
	return prefix + "writes" + paramList(s.writes)
}

// paramList formats the parameters of bit set w as [i j …].
func paramList(w uint64) string {
	var params []string
	for ; w != 0; w &= w - 1 {
		params = append(params, fmt.Sprint(bitIndex(w)))
	}
	return "[" + strings.Join(params, " ") + "]"
}

func bitIndex(w uint64) int {
	n := 0
	for w&1 == 0 {
		w >>= 1
		n++
	}
	return n
}

// callSummaries maps each function of a module to its summary.
type callSummaries map[string]callSummary

// computeCallSummaries summarizes every function of m: the least fixpoint
// of localSummary for writes, the greatest for value (a recursive call of
// a function with an empty row, which the frontend proved total, is a
// value when everything else it does is).
func computeCallSummaries(m *Module) callSummaries {
	cs := make(callSummaries, len(m.Functions))
	for i := range m.Functions {
		fn := &m.Functions[i]
		cs[fn.Name] = callSummary{value: fn.Facts.Pure, total: fn.Facts.Pure}
	}
	for changed := true; changed; {
		changed = false
		for i := range m.Functions {
			fn := &m.Functions[i]
			old := cs[fn.Name]
			s := localSummary(fn, cs)
			// Monotone: writes only grow, value only shrinks.
			s.writes |= old.writes
			s.any = s.any || old.any
			s.value = s.value && old.value
			s.total = s.total && old.total
			s.reads = s.reads || old.reads
			s.retains |= old.retains
			if s = s.normalized(); s != old {
				cs[fn.Name] = s
				changed = true
			}
		}
	}
	return cs
}

// localSummary derives fn's summary from its body, its callees doing what
// cs says (a callee cs does not name may do anything). A write's block is
// the origin of its address (originsOf): a parameter's, a block the
// function allocated, which its caller cannot see, or unknown — a pointer
// loaded from memory, returned by a call or computed otherwise — which may
// be any block. Releasing arena memory, synchronizing with other threads
// (atomics, spawn, join, fences), device access and indirect calls count
// as writing anything: after them other code may write any block.
//
// Writes are what the caller sees when the call returns, so a block no
// path from which returns (an exit path, such as the overflow exit that
// first flushes the output) writes nothing the caller sees; it still
// makes the function no value.
func localSummary(fn *Function, cs callSummaries) callSummary {
	s := callSummary{value: fn.Facts.Pure, total: fn.Facts.Pure}
	o := originsOf(fn, nil)
	returns := returningBlocks(fn)
	var bi int
	written := func(v Value) {
		if !returns[bi] {
			return
		}
		src := o.of(v)
		if src.has(originUnknown) {
			s.any = true
			return
		}
		for p, origin := range o.params {
			if src.has(origin) {
				if p >= maxSummaryParams {
					s.any = true
				} else {
					s.writes |= 1 << p
				}
			}
		}
	}
	for bi = range fn.Blocks {
		b := &fn.Blocks[bi]
		if b.Term.Kind == TermExit {
			s.value, s.total = false, false
		}
		for ii := range b.Insts {
			inst := &b.Insts[ii]
			switch inst.Op {
			case OpLoad, OpLoadByte:
				s.reads = true
			case OpStore, OpStoreByte:
				written(inst.A)
				s.value = false
			// Frame and block accesses exit when the index is outside
			// the block.
			case OpBlockStore:
				written(inst.B)
				s.value, s.total = false, false
			case OpFrameStore:
				// The activation's own frame, dead when the call returns.
				s.value, s.total = false, false
			case OpFrameLoad, OpBlockLoad:
				s.reads, s.value, s.total = true, false, false
			case OpVector:
				s.reads = true
				if vectorStores(inst) {
					written(inst.A)
					s.value = false
				}
			case OpSys:
				for _, buf := range sysWrites(inst) {
					written(buf)
				}
				s.value, s.total = false, false
			case OpAlloc, OpHeapMark, OpRegionEnter, OpProfileBase:
				// An allocation writes only the fresh block; the others
				// read the arena pointer or the profile.
				s.value = false
			case OpCall:
				c, ok := cs[inst.Target]
				if !ok {
					s.any = s.any || returns[bi]
					s.value, s.total = false, false
					continue
				}
				s.any = s.any || c.any && returns[bi]
				for j, arg := range inst.Args {
					if j < maxSummaryParams && c.writes&(1<<j) != 0 {
						written(arg)
					}
				}
				s.value = s.value && c.value
				s.total = s.total && c.total
				s.reads = s.reads || c.reads
			default:
				if vgEffect(inst) && !isPureOp(inst.Op) {
					// Atomics, spawn, join, fences, arena releases, device
					// access, indirect calls.
					s.any = s.any || returns[bi]
					s.value, s.total = false, false
				} else if vgEffect(inst) {
					// A checked operation or division that may trap.
					s.value, s.total = false, false
				}
			}
		}
	}
	s.retains = retainedParams(fn, cs)
	return s.normalized()
}

// retainedParams returns the parameters below maxSummaryParams whose
// pointers fn may keep beyond a call of it, its callees doing what cs
// says: a value computed from a parameter by any operation but a memory
// read carries it (a read yields what memory holds, which holds a
// pointer only once something stored it), and fn keeps what a value
// carries when it stores the value (into any block, its own frame's
// included), returns it, hands it to a spawned thread, a device, an
// atomic operand or an indirect call, or passes it to a callee that
// keeps that argument (any argument, of a callee cs does not name). A
// system call keeps none of its arguments past its return; its result
// carries them all. Exit paths count alike.
func retainedParams(fn *Function, cs callSummaries) uint64 {
	carry := map[int]uint64{}
	of := func(v Value) uint64 {
		if v.Kind == VReg {
			return carry[v.ID]
		}
		return 0
	}
	all := func(inst *Inst) uint64 {
		w := of(inst.A) | of(inst.B) | of(inst.C) | of(inst.D)
		for _, a := range inst.Args {
			w |= of(a)
		}
		for _, a := range inst.Phi {
			w |= of(a.Value)
		}
		return w
	}
	// keptArgs returns what the arguments of a call of inst keep: those
	// the callee retains, every one when it is unnamed.
	keptArgs := func(inst *Inst) uint64 {
		c, ok := cs[inst.Target]
		var w uint64
		for j, a := range inst.Args {
			if !ok || j >= maxSummaryParams || c.retains&(1<<j) != 0 {
				w |= of(a)
			}
		}
		return w
	}
	var kept uint64
	for changed := true; changed; {
		changed = false
		for bi := range fn.Blocks {
			b := &fn.Blocks[bi]
			for ii := range b.Insts {
				inst := &b.Insts[ii]
				var w uint64
				switch inst.Op {
				case OpLoadParam:
					if p := inst.B.Imm; p < maxSummaryParams {
						w = 1 << p
					}
				case OpLoad, OpLoadByte, OpFrameLoad, OpBlockLoad, OpMMIORead, OpAtomic:
				case OpStore, OpStoreByte, OpFrameStore, OpBlockStore:
					kept |= of(inst.C)
				case OpCall:
					w = keptArgs(inst)
					kept |= w
				case OpSpawn, OpCallIndirect, OpMMIOWrite:
					kept |= all(inst)
					w = all(inst)
				case OpVector:
					if inst.Target == "fill:" {
						kept |= of(inst.C)
					}
					w = all(inst)
				case OpSelect:
					// The result is C or D; the compared operands only
					// choose between them (as in originsOf), so
					// if-conversion keeps what the function retains.
					w = of(inst.C) | of(inst.D)
				default:
					w = all(inst)
				}
				if inst.Op == OpAtomic {
					for _, a := range inst.Args[min(2, len(inst.Args)):] {
						kept |= of(a)
					}
				}
				if inst.Dst.Kind == VReg && w&^carry[inst.Dst.ID] != 0 {
					carry[inst.Dst.ID] |= w
					changed = true
				}
			}
			if b.Term.Kind == TermReturn {
				kept |= of(b.Term.Value)
			}
		}
	}
	return kept
}

// returningBlocks marks the blocks of fn from which some path reaches a
// return.
func returningBlocks(fn *Function) []bool {
	idx := blockIndex(fn)
	preds := make([][]int, len(fn.Blocks))
	returns := make([]bool, len(fn.Blocks))
	var work []int
	for bi := range fn.Blocks {
		for _, l := range successorLabels(&fn.Blocks[bi].Term) {
			if si, ok := idx[l]; ok {
				preds[si] = append(preds[si], bi)
			}
		}
		if fn.Blocks[bi].Term.Kind == TermReturn {
			returns[bi] = true
			work = append(work, bi)
		}
	}
	for len(work) > 0 {
		bi := work[len(work)-1]
		work = work[:len(work)-1]
		for _, p := range preds[bi] {
			if !returns[p] {
				returns[p] = true
				work = append(work, p)
			}
		}
	}
	return returns
}

// checkCallSummaries checks that every function of m does no more than its
// summary in cs says, given that its callees do what theirs say.
func checkCallSummaries(m *Module, cs callSummaries) error {
	for i := range m.Functions {
		if err := checkCallSummary(&m.Functions[i], cs); err != nil {
			return err
		}
	}
	return nil
}

// checkCallSummary checks fn against its summary in cs. A function cs
// does not name (one made after the summaries) is modelled by none: a
// call to it may write anything.
func checkCallSummary(fn *Function, cs callSummaries) error {
	declared, ok := cs[fn.Name]
	if !ok {
		return nil
	}
	if actual := localSummary(fn, cs); !declared.covers(actual) {
		return fmt.Errorf("backend: %s does %s, beyond its call summary %s", fn.Name, actual, declared)
	}
	return nil
}

// callees lists the distinct direct callees of the functions, sorted.
func callees(fns ...*Function) []string {
	var out []string
	for _, fn := range fns {
		for bi := range fn.Blocks {
			for ii := range fn.Blocks[bi].Insts {
				if in := &fn.Blocks[bi].Insts[ii]; in.Op == OpCall {
					out = append(out, in.Target)
				}
			}
		}
	}
	slices.Sort(out)
	return slices.Compact(out)
}

// appendSummary encodes s: a flag byte (1 any, 2 value, 4 reads, 8 total),
// the written parameters and the retained ones.
func appendSummary(out []byte, s callSummary) []byte {
	var flags byte
	if s.any {
		flags |= 1
	}
	if s.value {
		flags |= 2
	}
	if s.reads {
		flags |= 4
	}
	if s.total {
		flags |= 8
	}
	out = binary.AppendUvarint(append(out, flags), s.writes)
	return binary.AppendUvarint(out, s.retains)
}

// appendSummaries encodes the summaries of names (absent ones as such).
func (cs callSummaries) appendSummaries(out []byte, names []string) []byte {
	out = binary.AppendUvarint(out, uint64(len(names)))
	for _, name := range names {
		out = binary.AppendUvarint(out, uint64(len(name)))
		out = append(out, name...)
		s, ok := cs[name]
		if !ok {
			out = append(out, 0xff)
			continue
		}
		out = appendSummary(out, s)
	}
	return out
}

// digest identifies the summaries a proof about fns may use: their
// callees'. Nil summaries (every call may write anything) digest to zero.
func (cs callSummaries) digest(fns ...*Function) hash.Hash {
	if cs == nil {
		return hash.Hash{}
	}
	return hash.Bytes(cs.appendSummaries(nil, callees(fns...)))
}

// callSummaryPayload is a relCallSummary claim's payload: fn's summary,
// its callees' (appendSummaries over fn and them) and fn's text.
func callSummaryPayload(fn *Function, cs callSummaries) []byte {
	names := append(callees(fn), fn.Name)
	slices.Sort(names)
	names = slices.Compact(names)
	out := cs.appendSummaries(nil, names)
	return fn.appendText(out)
}

var errSummaryPayload = errors.New("malformed call-summary payload")

// checkCallSummaryPayload re-checks a relCallSummary claim: the payload's
// function hashes to the claim's before and after and does no more than
// its summary, its callees doing what theirs say.
func checkCallSummaryPayload(beforeHash, afterHash hash.Hash, payload []byte) error {
	cs, rest, err := decodeSummaries(payload)
	if err != nil {
		return err
	}
	fn, err := ParseFunction(string(rest))
	if err != nil {
		return err
	}
	if h := fn.Hash(); h != beforeHash || h != afterHash {
		return errors.New("call-summary payload is not the claimed function")
	}
	return checkCallSummary(fn, cs)
}

// decodeSummaries decodes appendSummaries' encoding at the start of
// payload and returns the summaries and the bytes after them.
func decodeSummaries(payload []byte) (callSummaries, []byte, error) {
	n, w := binary.Uvarint(payload)
	if w <= 0 || n > uint64(len(payload)) {
		return nil, nil, errSummaryPayload
	}
	payload = payload[w:]
	cs := make(callSummaries, n)
	for range n {
		l, w := binary.Uvarint(payload)
		if w <= 0 || l >= uint64(len(payload)-w) {
			return nil, nil, errSummaryPayload
		}
		name := string(payload[w : w+int(l)])
		payload = payload[w+int(l):]
		flags := payload[0]
		payload = payload[1:]
		if flags == 0xff {
			continue
		}
		if flags > 15 {
			return nil, nil, errSummaryPayload
		}
		writes, w2 := binary.Uvarint(payload)
		if w2 <= 0 || writes >= 1<<maxSummaryParams {
			return nil, nil, errSummaryPayload
		}
		payload = payload[w2:]
		retains, w3 := binary.Uvarint(payload)
		if w3 <= 0 || retains >= 1<<maxSummaryParams {
			return nil, nil, errSummaryPayload
		}
		payload = payload[w3:]
		cs[name] = callSummary{writes: writes, retains: retains, any: flags&1 != 0, value: flags&2 != 0, reads: flags&4 != 0, total: flags&8 != 0}
	}
	return cs, payload, nil
}

// recordCallSummaries checks the summaries cs against every function of m
// and records the check per function.
func recordCallSummaries(m *Module, cs callSummaries, rep *Report) error {
	if err := checkCallSummaries(m, cs); err != nil {
		return err
	}
	for i := range m.Functions {
		fn := &m.Functions[i]
		if _, ok := cs[fn.Name]; !ok {
			continue
		}
		h := fn.Hash()
		v := PassValidation{Pass: stageCallSummary, Function: fn.Name, Before: h, After: h}
		v.claim(relCallSummary, callSummaryPayload(fn, cs))
		rep.Validation = append(rep.Validation, v)
	}
	return nil
}
